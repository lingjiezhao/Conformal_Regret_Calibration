"""SPO+ regret-set decomposition, fixed-piece oracles, and refinements.

This is the main optimization implementation accompanying the paper. A
calibrated SPO+ score radius ``eta`` defines a cost uncertainty set. The
*Polyhedral Decomposition* (``thm:decomposition``) expresses its worst-case
regret as the maximum of finitely many vertex-indexed pieces. *Exact
active-piece screening* (``thm:screening``) retains precisely the predicted
near-optimal vertices, and each retained piece is evaluated by the
*Constraint-based fixed-piece oracle* (``prop:fixed_piece_oracle``).

The resulting affine cuts are minimized over either strict vertices or the
entire fractional-knapsack polytope using the finite masters in
``fk_masters_gurobi``. Before constructing either master, the local predicted
margin is checked according to *Margin-certified regret refinement*
(``thm:margin_refinement``); when ``eta <= 2 * gamma`` within the documented
numerical tolerance, the nominal action is already certified and both master
solves are skipped. All solver outputs are independently recomputed, and the
final certificates must satisfy the theoretical continuous/pure/nominal/margin
hierarchy.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .fk_adjacency import (
    ActiveSearchResult,
    VertexKey,
    canonicalize_vertex,
    local_margin,
    search_active_vertices,
)
from .fk_masters_gurobi import (
    ContinuousMaster,
    MasterResult,
    PureVertexMaster,
    RegretCut,
    run_constraint_generation,
)
from .fractional_knapsack import SolverDiagnostics, solve_fk_lp
from .gurobi_common import (
    GurobiDiagnostics,
    configure_model,
    require_optimal,
    scale_aware_tolerance,
)


def _readonly_vector(value: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a nonempty finite vector")
    result = vector.copy()
    result.setflags(write=False)
    return result


def _canonical_key(vertex: np.ndarray) -> VertexKey:
    return tuple(np.round(np.asarray(vertex, dtype=float), 10))


def _validate_data(
    predicted_cost: np.ndarray,
    eta: float,
    prices: np.ndarray,
    budget: float,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    predicted = _readonly_vector(predicted_cost, "predicted_cost")
    price_vector = _readonly_vector(prices, "prices")
    if predicted.shape != price_vector.shape:
        raise ValueError("predicted_cost and prices must have matching dimensions")
    eta_value = float(eta)
    budget_value = float(budget)
    if not np.isfinite(eta_value) or eta_value < 0.0:
        raise ValueError("eta must be finite and nonnegative")
    if not np.isfinite(budget_value) or budget_value < 0.0 or np.any(price_vector <= 0.0):
        raise ValueError("prices must be positive and budget finite and nonnegative")
    maximum_predicted_cost = float(np.max(predicted))
    if maximum_predicted_cost > scale_aware_tolerance(maximum_predicted_cost, 0.0):
        raise ValueError("predicted_cost must satisfy the nonpositive cost convention")
    return predicted, eta_value, price_vector, budget_value


def _validate_candidate(candidate: np.ndarray, prices: np.ndarray, budget: float) -> np.ndarray:
    decision = _readonly_vector(candidate, "candidate")
    if decision.shape != prices.shape:
        raise ValueError("candidate must match prices")
    bound_tolerance = scale_aware_tolerance(1.0, 1.0)
    load = float(prices @ decision)
    budget_tolerance = scale_aware_tolerance(load, budget)
    if (
        float(np.min(decision)) < -bound_tolerance
        or float(np.max(decision)) > 1.0 + bound_tolerance
        or load > budget + budget_tolerance
    ):
        raise ValueError("candidate must satisfy fractional-knapsack feasibility")
    return decision


@dataclass(frozen=True)
class OracleResiduals:
    """Independent residual evidence for one fixed-piece LP.

    The fields audit, respectively, the normal-cone dual inequalities and value
    equality, the SPO+ threshold dual inequalities and value bound, nonnegative
    auxiliary variables, the known support ``C <= 0``, and the recomputed query
    objective. ``maximum`` is required to equal the largest preceding field so
    no constraint family can be omitted from solve acceptance.
    """

    normal_inequality: float
    normal_equality: float
    threshold_inequality: float
    threshold: float
    variable_nonnegativity: float
    cost_sign: float
    objective: float
    maximum: float

    def __post_init__(self) -> None:
        values = (
            self.normal_inequality,
            self.normal_equality,
            self.threshold_inequality,
            self.threshold,
            self.variable_nonnegativity,
            self.cost_sign,
            self.objective,
            self.maximum,
        )
        if not all(np.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("oracle residual evidence must be finite and nonnegative")
        if self.maximum != max(values[:-1]):
            raise ValueError("maximum oracle residual must summarize every residual family")


@dataclass(frozen=True)
class FixedPieceResult:
    """Immutable result of evaluating one active polyhedral piece.

    ``piece_value`` is ``adversarial_cost.T @ (candidate - vertex)``.
    ``cut`` stores the same adversarial cost and vertex as an affine epigraph
    cut. ``diagnostics`` and ``residuals`` belong only to this query, while
    ``model_identity`` permits tests to verify that repeated queries reuse one
    cached Gurobi model.
    """

    piece_value: float
    adversarial_cost: np.ndarray
    cut: RegretCut
    diagnostics: GurobiDiagnostics
    residuals: OracleResiduals
    model_identity: int

    def __post_init__(self) -> None:
        cost = _readonly_vector(self.adversarial_cost, "adversarial_cost")
        value = float(self.piece_value)
        if not np.isfinite(value):
            raise ValueError("piece value must be finite")
        if float(np.max(cost)) > 0.0:
            raise ValueError("adversarial_cost must satisfy C <= 0")
        if self.cut.cost.shape != cost.shape or not np.array_equal(self.cut.cost, cost):
            raise ValueError("piece cut must retain the accepted adversarial cost")
        object.__setattr__(self, "piece_value", value)
        object.__setattr__(self, "adversarial_cost", cost)

    @property
    def status(self) -> str:
        return self.diagnostics.status

    @property
    def gap(self) -> float:
        return self.diagnostics.gap

    @property
    def runtime(self) -> float:
        return self.diagnostics.runtime


class FixedPieceOracle:
    """Reusable LP for one active vertex's worst-case regret piece.

    For a fixed active vertex ``v``, the feasible variables encode a cost
    ``C <= 0`` that (i) has ``v`` as a hindsight minimizer through normal-cone
    constraints and (ii) belongs to the calibrated SPO+ score set through the
    threshold constraints. At candidate action ``x``, the LP maximizes
    ``C.T @ (x - v)``. This is the implementable formulation in
    *Constraint-based fixed-piece oracle* (``prop:fixed_piece_oracle``).

    The constraint matrix depends only on ``v``, ``predicted_cost``, ``eta``,
    prices, and budget. It is therefore built once; :meth:`evaluate` changes
    only the objective coefficients for each candidate. Inputs are validated
    under the nonpositive-cost convention, and ``vertex`` must satisfy the
    active threshold from ``thm:screening``.
    """

    def __init__(
        self,
        vertex: np.ndarray,
        predicted_cost: np.ndarray,
        eta: float,
        prices: np.ndarray,
        budget: float,
    ) -> None:
        predicted, eta_value, price_vector, budget_value = _validate_data(
            predicted_cost, eta, prices, budget
        )
        anchor = canonicalize_vertex(vertex, price_vector, budget_value)
        nominal, _ = solve_fk_lp(predicted, price_vector, budget_value, sense="min")
        nominal = canonicalize_vertex(nominal, price_vector, budget_value)
        self._initialize(anchor, predicted, eta_value, price_vector, budget_value, nominal)

    @classmethod
    def _from_prevalidated(
        cls,
        vertex: np.ndarray,
        predicted_cost: np.ndarray,
        eta: float,
        prices: np.ndarray,
        budget: float,
        nominal: np.ndarray,
    ) -> FixedPieceOracle:
        """Build from already validated context data and a canonical nominal.

        This internal constructor avoids repeating the nominal knapsack solve
        when all active-piece oracles for one context are created together.
        """
        instance = cls.__new__(cls)
        anchor = canonicalize_vertex(vertex, prices, budget)
        instance._initialize(anchor, predicted_cost, eta, prices, budget, nominal)
        return instance

    def _initialize(
        self,
        anchor: np.ndarray,
        predicted: np.ndarray,
        eta_value: float,
        price_vector: np.ndarray,
        budget_value: float,
        nominal: np.ndarray,
    ) -> None:
        gap = float(predicted @ (anchor - nominal))
        active_tolerance = 1e-9 * max(1.0, abs(eta_value), abs(gap))
        if gap < -active_tolerance:
            raise ValueError("vertex has a negative nominal gap")
        if gap > eta_value / 2.0 + active_tolerance:
            raise ValueError("vertex is inactive for the supplied SPO+ threshold")

        self.vertex = anchor
        self.predicted_cost = predicted
        self.eta = eta_value
        self.prices = price_vector
        self.budget = budget_value
        self._build_count = 0
        self._solve_count = 0
        self._build_model()

    def _build_model(self) -> None:
        """Build the candidate-independent fixed-piece LP once."""
        model = gp.Model("spop_fixed_piece")
        configure_model(model)
        dimension = self.prices.size
        cost = model.addMVar(dimension, lb=-GRB.INFINITY, ub=0.0, name="C")
        pi = model.addVar(lb=0.0, name="pi")
        normal_slack = model.addMVar(dimension, lb=0.0, name="r")
        threshold_dual = model.addVar(lb=0.0, name="lambda")
        threshold_slack = model.addMVar(dimension, lb=0.0, name="q")
        # Dual feasibility and value equality certify that the fixed vertex is
        # optimal for C over the fractional-knapsack action polytope.
        for index in range(dimension):
            model.addConstr(
                cost[index] + self.prices[index] * pi + normal_slack[index] >= 0.0,
                name=f"normal_dual_{index}",
            )
        model.addConstr(
            -self.budget * pi - normal_slack.sum() == cost @ self.vertex,
            name="normal_value",
        )
        # The second dual system upper-bounds the SPO+ score at this fixed
        # vertex by eta, giving a constraint-only representation of the
        # calibrated score set without embedding another optimization problem.
        for index in range(dimension):
            model.addConstr(
                self.prices[index] * threshold_dual + threshold_slack[index]
                >= cost[index] - 2.0 * self.predicted_cost[index],
                name=f"threshold_dual_{index}",
            )
        model.addConstr(
            self.budget * threshold_dual
            + threshold_slack.sum()
            - (cost - 2.0 * self.predicted_cost) @ self.vertex
            <= self.eta,
            name="threshold_value",
        )
        model.setObjective(0.0, GRB.MAXIMIZE)
        model.update()
        self._model = model
        self._cost = cost
        self._pi = pi
        self._normal_slack = normal_slack
        self._threshold_dual = threshold_dual
        self._threshold_slack = threshold_slack
        self._build_count += 1

    @property
    def build_count(self) -> int:
        return self._build_count

    @property
    def solve_count(self) -> int:
        return self._solve_count

    @property
    def model_identity(self) -> int:
        return id(self._model)

    def _residuals(
        self,
        candidate: np.ndarray,
        objective: float,
        cost: np.ndarray,
        pi: float,
        normal_slack: np.ndarray,
        threshold_dual: float,
        threshold_slack: np.ndarray,
    ) -> OracleResiduals:
        normal_lhs = cost + self.prices * pi + normal_slack
        normal_inequality = max(0.0, -float(np.min(normal_lhs)))
        normal_equality = abs(float(-self.budget * pi - normal_slack.sum() - cost @ self.vertex))
        threshold_lhs = self.prices * threshold_dual + threshold_slack - cost + 2.0 * self.predicted_cost
        threshold_inequality = max(0.0, -float(np.min(threshold_lhs)))
        threshold = max(
            0.0,
            float(
                self.budget * threshold_dual
                + threshold_slack.sum()
                - (cost - 2.0 * self.predicted_cost) @ self.vertex
                - self.eta
            ),
        )
        variable_nonnegativity = max(
            0.0,
            -pi,
            -threshold_dual,
            -float(np.min(normal_slack)),
            -float(np.min(threshold_slack)),
        )
        cost_sign = max(0.0, float(np.max(cost)))
        recomputed = float(cost @ (candidate - self.vertex))
        objective_residual = abs(objective - recomputed)
        individual = (
            normal_inequality,
            normal_equality,
            threshold_inequality,
            threshold,
            variable_nonnegativity,
            cost_sign,
            objective_residual,
        )
        return OracleResiduals(*individual, max(individual))

    def evaluate(self, candidate: np.ndarray) -> FixedPieceResult:
        """Maximize this piece at a feasible candidate action.

        Only the coefficient vector ``candidate - vertex`` changes between
        queries. The cached model is reset before optimization so a repeated
        objective selects the same deterministic LP solution regardless of
        intervening simplex bases. Returned primal/dual variables are checked
        for finiteness, the support is clipped only within solver feasibility
        tolerance, and all original constraint families plus the recomputed
        objective are audited before constructing the tight regret cut.
        """
        decision = _validate_candidate(candidate, self.prices, self.budget)
        objective_coefficients = np.asarray(decision - self.vertex, dtype=float)
        self._cost.Obj = objective_coefficients
        self._model.update()
        # Clear any inherited simplex basis so identical candidate objectives
        # select identical LP optima regardless of intervening oracle queries.
        self._model.reset()
        self._model.optimize()
        self._solve_count += 1

        preliminary = require_optimal(self._model)
        raw_cost = np.asarray(self._cost.X, dtype=float)
        pi = float(self._pi.X)
        normal_slack = np.asarray(self._normal_slack.X, dtype=float)
        threshold_dual = float(self._threshold_dual.X)
        threshold_slack = np.asarray(self._threshold_slack.X, dtype=float)
        if not all(
            np.all(np.isfinite(value))
            for value in (raw_cost, normal_slack, threshold_slack)
        ) or not all(np.isfinite(value) for value in (pi, threshold_dual)):
            raise RuntimeError("fixed-piece oracle returned nonfinite primal/dual values")
        cost_sign_violation = max(0.0, float(np.max(raw_cost)))
        if cost_sign_violation > float(self._model.Params.FeasibilityTol):
            raise RuntimeError("fixed-piece oracle violated C <= 0")
        cost = np.minimum(raw_cost, 0.0)
        recomputed = float(cost @ objective_coefficients)
        if not np.isfinite(recomputed):
            raise RuntimeError("fixed-piece oracle returned a nonfinite recomputed objective")
        residuals = self._residuals(
            decision,
            preliminary.objective,
            cost,
            pi,
            normal_slack,
            threshold_dual,
            threshold_slack,
        )
        if cost_sign_violation > residuals.cost_sign:
            components = (
                residuals.normal_inequality,
                residuals.normal_equality,
                residuals.threshold_inequality,
                residuals.threshold,
                residuals.variable_nonnegativity,
                cost_sign_violation,
                residuals.objective,
            )
            residuals = OracleResiduals(*components, max(components))
        physical_scale = max(
            1.0,
            abs(self.budget),
            abs(self.eta),
            float(np.max(np.abs(cost))),
            float(np.max(np.abs(self.predicted_cost))),
            abs(preliminary.objective),
            abs(recomputed),
        )
        tolerance = 1e-6 * physical_scale
        if residuals.maximum > tolerance:
            raise RuntimeError("fixed-piece oracle residual exceeds the acceptance tolerance")
        if abs(preliminary.objective - recomputed) > scale_aware_tolerance(
            preliminary.objective, recomputed
        ):
            raise RuntimeError("Gurobi objective disagrees with the recomputed piece value")
        diagnostics = require_optimal(
            self._model,
            certificate=recomputed,
            physical_residual=residuals.maximum,
            physical_scale=physical_scale,
        )
        cut = RegretCut(cost=cost, anchor=self.vertex)
        return FixedPieceResult(
            recomputed,
            cost,
            cut,
            diagnostics,
            residuals,
            self.model_identity,
        )


@dataclass(frozen=True)
class RefinementSolution:
    """One action and independently recomputed regret certificate.

    ``generated_cuts`` and ``outer_iterations`` document the constraint-
    generation evidence for a refined action; they are empty and zero for the
    nominal action or a margin-skipped master. ``diagnostics.runtime`` covers
    only the nominal solve or terminal master solves represented by this record.
    It excludes preceding separation-oracle calls and Python orchestration, so
    experiment runners wall-clock the complete paired-refinement call when
    reporting end-to-end method runtime.
    """

    decision: np.ndarray
    certificate: float
    diagnostics: GurobiDiagnostics
    feasibility_residual: float
    generated_cuts: tuple[RegretCut, ...]
    outer_iterations: int

    def __post_init__(self) -> None:
        decision = _readonly_vector(self.decision, "decision")
        certificate = float(self.certificate)
        residual = float(self.feasibility_residual)
        cuts = tuple(self.generated_cuts)
        if not np.isfinite(certificate) or certificate < 0.0:
            raise ValueError("certificate must be finite and nonnegative")
        if not np.isfinite(residual) or residual < 0.0:
            raise ValueError("feasibility residual must be finite and nonnegative")
        if not isinstance(self.outer_iterations, int) or self.outer_iterations < 0:
            raise ValueError("outer_iterations must be a nonnegative integer")
        if any(not isinstance(cut, RegretCut) for cut in cuts):
            raise ValueError("generated_cuts must contain RegretCut objects")
        object.__setattr__(self, "decision", decision)
        object.__setattr__(self, "certificate", certificate)
        object.__setattr__(self, "feasibility_residual", residual)
        object.__setattr__(self, "generated_cuts", cuts)

    @property
    def status(self) -> str:
        return self.diagnostics.status

    @property
    def relative_gap(self) -> float:
        return self.diagnostics.gap

    @property
    def runtime(self) -> float:
        return self.diagnostics.runtime


@dataclass(frozen=True)
class SPORefinementResult:
    """Complete nominal, pure, and continuous refinement evidence.

    ``active_vertices`` are ordered exactly as screened by the predicted-gap
    graph traversal, and ``active_keys`` provide their reproducible identities.
    ``gamma`` is the nominal local margin and ``margin_bound`` is
    ``max(eta - 2 * gamma, 0)`` from ``thm:margin_refinement``.
    ``master_skipped`` records the certified margin branch.

    ``num_search_vertices`` counts unique gap evaluations, not only active
    vertices. ``active_search_truncated`` records whether an explicit
    active-piece cap left a live search frontier; certificates then concern the
    retained pieces rather than an exact full active-set maximum.
    """

    nominal: RefinementSolution
    pure: RefinementSolution
    continuous: RefinementSolution
    active_vertices: tuple[np.ndarray, ...]
    active_keys: tuple[VertexKey, ...]
    gamma: float
    margin_bound: float
    master_skipped: bool
    num_search_vertices: int
    active_search_truncated: bool

    def __post_init__(self) -> None:
        vertices = tuple(_readonly_vector(vertex, "active vertex") for vertex in self.active_vertices)
        keys = tuple(self.active_keys)
        if not vertices or len(vertices) != len(keys):
            raise ValueError("active vertices and keys must be nonempty and aligned")
        if tuple(_canonical_key(vertex) for vertex in vertices) != keys:
            raise ValueError("active keys must match the ordered active vertices")
        if not np.isfinite(self.gamma) or self.gamma < 0.0:
            raise ValueError("gamma must be finite and nonnegative")
        if not np.isfinite(self.margin_bound) or self.margin_bound < 0.0:
            raise ValueError("margin_bound must be finite and nonnegative")
        if (
            isinstance(self.num_search_vertices, (bool, np.bool_))
            or not isinstance(self.num_search_vertices, Integral)
            or self.num_search_vertices < len(vertices)
        ):
            raise ValueError("num_search_vertices must cover every returned active vertex")
        if not isinstance(self.active_search_truncated, (bool, np.bool_)):
            raise ValueError("active_search_truncated must be boolean")
        object.__setattr__(self, "active_vertices", vertices)
        object.__setattr__(self, "active_keys", keys)

    @property
    def active_count(self) -> int:
        return len(self.active_vertices)

    @property
    def nominal_decision(self) -> np.ndarray:
        return self.nominal.decision

    @property
    def pure_decision(self) -> np.ndarray:
        return self.pure.decision

    @property
    def continuous_decision(self) -> np.ndarray:
        return self.continuous.decision

    @property
    def nominal_certificate(self) -> float:
        return self.nominal.certificate

    @property
    def pure_certificate(self) -> float:
        return self.pure.certificate

    @property
    def continuous_certificate(self) -> float:
        return self.continuous.certificate

    @property
    def pure_generated_cuts(self) -> tuple[RegretCut, ...]:
        return self.pure.generated_cuts

    @property
    def continuous_generated_cuts(self) -> tuple[RegretCut, ...]:
        return self.continuous.generated_cuts

    @property
    def pure_iterations(self) -> int:
        return self.pure.outer_iterations

    @property
    def continuous_iterations(self) -> int:
        return self.continuous.outer_iterations


def _as_gurobi_diagnostics(diagnostics: SolverDiagnostics) -> GurobiDiagnostics:
    return GurobiDiagnostics(
        diagnostics.status,
        diagnostics.objective,
        diagnostics.gap,
        diagnostics.runtime,
        diagnostics.feasibility_residual,
    )


def _solution_from_master(result: MasterResult, certificate: float) -> RefinementSolution:
    return RefinementSolution(
        result.decision,
        max(0.0, float(certificate)),
        result.diagnostics,
        result.feasibility_residual,
        result.generated_cuts,
        result.outer_iterations,
    )


def _independent_certificate(oracles: tuple[FixedPieceOracle, ...], decision: np.ndarray) -> float:
    """Reevaluate every retained piece and return their nonnegative maximum."""
    values = [oracle.evaluate(decision).piece_value for oracle in oracles]
    certificate = max(0.0, *values)
    if not np.isfinite(certificate):
        raise RuntimeError("independent SPO+ certificate is nonfinite")
    return float(certificate)


def _enforce_hierarchy(
    continuous: float,
    pure: float,
    nominal: float,
    margin_bound: float,
) -> None:
    """Check the continuous <= pure <= nominal <= margin certificate order."""
    values = (0.0, continuous, pure, nominal, margin_bound)
    for lower, upper in zip(values, values[1:]):
        if lower > upper + scale_aware_tolerance(lower, upper):
            raise RuntimeError("SPO+ certificate hierarchy is violated")


def _active_search_prefix(
    search: ActiveSearchResult,
    nominal_decision: np.ndarray,
    max_active_pieces: int | None,
) -> ActiveSearchResult:
    """Validate a full precomputed search and optionally retain its raw prefix.

    The first key must identify the current nominal action. If
    ``max_active_pieces`` is smaller than the full active count, the returned
    result is explicitly marked truncated. Tie-safe certified prefixes for the
    anytime analysis are created by :mod:`fk_anytime` before being passed into
    the appropriate downstream workflow.
    """
    if not isinstance(search, ActiveSearchResult):
        raise TypeError("precomputed_active_search must be an ActiveSearchResult")
    if search.truncated:
        raise ValueError("precomputed_active_search must be complete")
    if not search.vertices or search.canonical_keys[0] != _canonical_key(nominal_decision):
        raise ValueError("precomputed_active_search must start at the nominal vertex")
    if max_active_pieces is None or search.active_count <= max_active_pieces:
        return search
    limit = int(max_active_pieces)
    return ActiveSearchResult(
        vertices=search.vertices[:limit],
        canonical_keys=search.canonical_keys[:limit],
        evaluated_gaps=search.evaluated_gaps,
        truncated=True,
    )


def solve_spop_refinements(
    predicted_cost: np.ndarray,
    eta: float,
    prices: np.ndarray,
    budget: float,
    *,
    max_active_pieces: int | None = None,
    max_cuts_per_iteration: int | None = None,
    precomputed_active_search: ActiveSearchResult | None = None,
) -> SPORefinementResult:
    """Compute nominal, pure-action, and continuous-action SPO+ refinements.

    The procedure first solves the predicted-cost knapsack problem and computes
    its adjacent-vertex margin ``gamma``. If ``eta <= 2 * gamma`` within the
    common tolerance, *Margin-certified regret refinement*
    (``thm:margin_refinement``) certifies zero regret and both masters are
    skipped. Otherwise the routine screens active vertices, builds one cached
    fixed-piece oracle per retained vertex, and runs constraint generation for
    the strict-vertex and continuous masters. All three final certificates are
    reevaluated directly from the oracles and checked against the theoretical
    hierarchy.

    Parameters
    ----------
    predicted_cost:
        Finite nonpositive predicted cost vector.
    eta:
        Nonnegative calibrated SPO+ score radius.
    prices, budget:
        Positive item prices and nonnegative fractional-knapsack capacity.
    max_active_pieces:
        Optional positive raw cap on gap-priority active vertices. With a live
        truncated frontier, returned certificates cover only retained pieces.
    max_cuts_per_iteration:
        Optional positive cap on newly added cuts in each master iteration,
        ranked deterministically by violation and exact cut key.
    precomputed_active_search:
        Optional complete search for the same context. It must start with the
        canonical nominal vertex; any requested raw cap is applied locally.

    Returns
    -------
    SPORefinementResult
        Immutable decisions, independent certificates, active-set evidence,
        margin quantities, cuts, and solve-local diagnostics.

    Notes
    -----
    With no active-piece cap, screening implements ``thm:screening`` exactly and
    each oracle implements ``prop:fixed_piece_oracle``. End-to-end runtime must
    be measured around this complete call because nested solver runtimes omit
    graph traversal, repeated separation, and Python orchestration.
    """
    predicted, eta_value, price_vector, budget_value = _validate_data(
        predicted_cost, eta, prices, budget
    )
    if max_active_pieces is not None and (
        isinstance(max_active_pieces, (bool, np.bool_))
        or not isinstance(max_active_pieces, Integral)
        or max_active_pieces <= 0
    ):
        raise ValueError("max_active_pieces must be a positive integer or None")
    if max_cuts_per_iteration is not None and (
        isinstance(max_cuts_per_iteration, (bool, np.bool_))
        or not isinstance(max_cuts_per_iteration, Integral)
        or max_cuts_per_iteration <= 0
    ):
        raise ValueError("max_cuts_per_iteration must be a positive integer or None")
    nominal_decision, nominal_solver = solve_fk_lp(
        predicted, price_vector, budget_value, sense="min"
    )
    nominal_decision = canonicalize_vertex(nominal_decision, price_vector, budget_value)
    gamma = local_margin(nominal_decision, predicted, price_vector, budget_value)
    margin_threshold = 2.0 * gamma
    equality_tolerance = scale_aware_tolerance(eta_value, margin_threshold)
    margin_bound = max(eta_value - margin_threshold, 0.0)
    supplied_search = (
        None
        if precomputed_active_search is None
        else _active_search_prefix(
            precomputed_active_search,
            nominal_decision,
            max_active_pieces,
        )
    )

    if eta_value <= margin_threshold + equality_tolerance:
        if eta_value < margin_threshold - equality_tolerance:
            if supplied_search is not None and supplied_search.active_count != 1:
                raise ValueError("strict margin skip must have exactly one active piece")
            active_vertices = (_readonly_vector(nominal_decision, "nominal decision"),)
            active_keys = (_canonical_key(nominal_decision),)
            num_search_vertices = (
                1 if supplied_search is None else len(supplied_search.evaluated_gaps)
            )
            active_search_truncated = (
                False if supplied_search is None else supplied_search.truncated
            )
        else:
            search = (
                supplied_search
                if supplied_search is not None
                else search_active_vertices(
                    nominal_decision,
                    predicted,
                    eta_value,
                    price_vector,
                    budget_value,
                    max_active_pieces=max_active_pieces,
                )
            )
            active_vertices = search.vertices
            active_keys = search.canonical_keys
            num_search_vertices = len(search.evaluated_gaps)
            active_search_truncated = search.truncated
        residual = float(nominal_solver.feasibility_residual)
        nominal_solution = RefinementSolution(
            nominal_decision,
            0.0,
            _as_gurobi_diagnostics(nominal_solver),
            residual,
            (),
            0,
        )
        skip_diagnostics = GurobiDiagnostics("MARGIN_SKIP", 0.0, 0.0, 0.0, residual)
        skip_solution = RefinementSolution(
            nominal_decision,
            0.0,
            skip_diagnostics,
            residual,
            (),
            0,
        )
        return SPORefinementResult(
            nominal_solution,
            skip_solution,
            skip_solution,
            active_vertices,
            active_keys,
            gamma,
            margin_bound,
            True,
            num_search_vertices,
            active_search_truncated,
        )

    search = (
        supplied_search
        if supplied_search is not None
        else search_active_vertices(
            nominal_decision,
            predicted,
            eta_value,
            price_vector,
            budget_value,
            max_active_pieces=max_active_pieces,
        )
    )
    oracles = tuple(
        FixedPieceOracle._from_prevalidated(
            vertex,
            predicted,
            eta_value,
            price_vector,
            budget_value,
            nominal_decision,
        )
        for vertex in search.vertices
    )

    def separator(candidate: np.ndarray) -> tuple[RegretCut, ...]:
        return tuple(oracle.evaluate(candidate).cut for oracle in oracles)

    pure_master_result = run_constraint_generation(
        PureVertexMaster(price_vector, budget_value),
        separator,
        nominal_decision,
        max_cuts_per_iteration=max_cuts_per_iteration,
    )
    continuous_master_result = run_constraint_generation(
        ContinuousMaster(price_vector, budget_value),
        separator,
        nominal_decision,
        max_cuts_per_iteration=max_cuts_per_iteration,
    )

    nominal_certificate = _independent_certificate(oracles, nominal_decision)
    pure_certificate = _independent_certificate(oracles, pure_master_result.decision)
    continuous_certificate = _independent_certificate(oracles, continuous_master_result.decision)
    _enforce_hierarchy(
        continuous_certificate,
        pure_certificate,
        nominal_certificate,
        margin_bound,
    )

    nominal = RefinementSolution(
        nominal_decision,
        nominal_certificate,
        _as_gurobi_diagnostics(nominal_solver),
        nominal_solver.feasibility_residual,
        (),
        0,
    )
    pure = _solution_from_master(pure_master_result, pure_certificate)
    continuous = _solution_from_master(continuous_master_result, continuous_certificate)
    return SPORefinementResult(
        nominal,
        pure,
        continuous,
        search.vertices,
        search.canonical_keys,
        gamma,
        margin_bound,
        False,
        len(search.evaluated_gaps),
        search.truncated,
    )
