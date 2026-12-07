"""Finite regret masters and deterministic constraint generation.

For an adversarial pair ``(C, u)``, regret at candidate action ``x`` is the
affine function ``C.T @ (x - u)``. A collection of such functions therefore
defines an epigraph master

``min_{x in domain, t >= 0} t`` subject to
``t >= C_j.T @ (x - u_j)`` for every generated cut ``j``.

This module implements that master over both the full continuous
fractional-knapsack polytope and its strict vertices. The former is the finite
program in the paper's *Finite continuous master*
(``prop:continuous_master``); the latter is the pure-action comparator.
Constraint generation alternates a deterministic master solve with a supplied
separation oracle, and terminates only after an independent final separation
agrees with the master value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from typing import Callable, Iterable

import gurobipy as gp
import numpy as np
from gurobipy import GRB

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


@dataclass(frozen=True)
class RegretCut:
    """One immutable affine regret epigraph cut.

    ``cost`` is an adversarial cost vector and ``anchor`` its hindsight-optimal
    action. The represented function is
    ``cost.T @ (x - anchor) = cost.T @ x + intercept``. Products and the
    intercept are accumulated as Python scalars with ``math.fsum`` to make
    finite-value validation and deterministic cut keys explicit.
    """

    cost: np.ndarray
    anchor: np.ndarray
    intercept: float = field(init=False)

    def __post_init__(self) -> None:
        cost = _readonly_vector(self.cost, "cost")
        anchor = _readonly_vector(self.anchor, "anchor")
        if cost.shape != anchor.shape:
            raise ValueError("cost and anchor must have matching dimensions")
        try:
            products = [float(coefficient) * float(value) for coefficient, value in zip(cost, anchor)]
            if not all(np.isfinite(product) for product in products):
                raise ValueError
            intercept = -math.fsum(products)
        except (OverflowError, ValueError) as error:
            raise ValueError("cut affine intercept must be finite") from error
        if not np.isfinite(intercept):
            raise ValueError("cut affine intercept must be finite")
        object.__setattr__(self, "cost", cost)
        object.__setattr__(self, "anchor", anchor)
        object.__setattr__(self, "intercept", intercept)

    def evaluate(self, decision: np.ndarray) -> float:
        """Evaluate the affine regret function at a finite matching action."""
        x = np.asarray(decision, dtype=float)
        if x.ndim != 1 or x.shape != self.cost.shape or not np.all(np.isfinite(x)):
            raise ValueError("decision must be finite and match the cut dimension")
        try:
            products = [float(coefficient) * float(value) for coefficient, value in zip(self.cost, x)]
            if not all(np.isfinite(product) for product in products):
                raise ValueError
            value = math.fsum((*products, self.intercept))
        except (OverflowError, ValueError) as error:
            raise ValueError("cut evaluation must be finite") from error
        if not np.isfinite(value):
            raise ValueError("cut evaluation must be finite")
        return float(value)

    @property
    def key(self) -> tuple[tuple[float, ...], float]:
        """Exact canonical key used for deterministic cut deduplication."""
        return tuple(map(float, self.cost)), self.intercept


@dataclass(frozen=True)
class MasterResult:
    """Immutable evidence from a master or completed cut-generation run.

    ``master_value`` is the primary epigraph optimum and ``certificate`` is the
    maximum cut value independently recomputed at ``decision``.
    ``generated_cuts`` contains all unique cuts in canonical order.
    ``outer_iterations`` is zero for a direct master solve and positive for a
    completed constraint-generation run. Solver diagnostics cover only the
    master solves represented by this object, not Python separation time.
    """

    decision: np.ndarray
    master_value: float
    feasibility_residual: float
    diagnostics: GurobiDiagnostics
    generated_cuts: tuple[RegretCut, ...]
    outer_iterations: int
    certificate: float

    def __post_init__(self) -> None:
        decision = _readonly_vector(self.decision, "decision")
        scalars = (self.master_value, self.feasibility_residual, self.certificate)
        if not all(np.isfinite(value) for value in scalars):
            raise ValueError("master result scalars must be finite")
        if self.master_value < -scale_aware_tolerance(self.master_value, 0.0):
            raise ValueError("master value must be nonnegative")
        if self.feasibility_residual < 0.0 or self.certificate < 0.0:
            raise ValueError("residual and certificate must be nonnegative")
        if not isinstance(self.outer_iterations, int) or self.outer_iterations < 0:
            raise ValueError("outer_iterations must be a nonnegative integer")
        cuts = tuple(self.generated_cuts)
        if any(not isinstance(cut, RegretCut) for cut in cuts):
            raise ValueError("generated_cuts must contain only RegretCut objects")
        object.__setattr__(self, "decision", decision)
        object.__setattr__(self, "generated_cuts", cuts)


def _validate_problem(prices: np.ndarray, budget: float) -> tuple[np.ndarray, float]:
    price_vector = _readonly_vector(prices, "prices")
    budget_value = float(budget)
    if np.any(price_vector <= 0.0) or not np.isfinite(budget_value) or budget_value < 0.0:
        raise ValueError("prices must be positive and budget finite and nonnegative")
    return price_vector, budget_value


class _BaseMaster:
    """Shared cut store, validation, and deterministic two-stage master solve."""

    def __init__(self, prices: np.ndarray, budget: float) -> None:
        self.prices, self.budget = _validate_problem(prices, budget)
        self._cuts: dict[tuple[tuple[float, ...], float], RegretCut] = {}

    @property
    def cuts(self) -> tuple[RegretCut, ...]:
        """Return unique cuts in exact canonical-key order."""
        return tuple(self._cuts[key] for key in sorted(self._cuts))

    def add_cut(self, cut: RegretCut) -> bool:
        """Validate and add a cut, returning false for an exact duplicate."""
        if not isinstance(cut, RegretCut):
            raise ValueError("master cuts must be RegretCut objects")
        if cut.cost.shape != self.prices.shape:
            raise ValueError("cut dimension must match master dimension")
        if cut.key in self._cuts:
            return False
        self._cuts[cut.key] = cut
        return True

    def _base_residual(self, decision: np.ndarray) -> tuple[float, float, float]:
        bound_excess = max(
            0.0,
            float(np.max(-decision)),
            float(np.max(decision - 1.0)),
        )
        budget_excess = max(0.0, float(self.prices @ decision - self.budget))
        normalized_budget_excess = budget_excess / max(1.0, abs(self.budget))
        return max(bound_excess, normalized_budget_excess), bound_excess, normalized_budget_excess

    def _check_common_decision(self, decision: np.ndarray) -> tuple[np.ndarray, float]:
        x = np.asarray(decision, dtype=float)
        if x.ndim != 1 or x.shape != self.prices.shape or not np.all(np.isfinite(x)):
            raise ValueError("decision must be finite and match prices")
        residual, bound_excess, budget_excess = self._base_residual(x)
        if bound_excess > 1e-6:
            raise ValueError("decision violates bounds")
        if budget_excess > 1e-6:
            raise ValueError("decision violates budget")
        return x, residual

    def _add_common_model(self, model: gp.Model, x, t) -> None:
        model.addConstr(self.prices @ x <= self.budget, name="budget")
        for index, cut in enumerate(self.cuts):
            model.addConstr(t >= cut.cost @ x + cut.intercept, name=f"regret_cut_{index}")

    def _build_model(self) -> tuple[gp.Model, object, gp.Var]:
        raise NotImplementedError

    def validate_decision(self, decision: np.ndarray) -> float:
        raise NotImplementedError

    def solve(self) -> MasterResult:
        """Solve the epigraph master with deterministic optimal-face selection.

        The primary objective minimizes ``t``. The second solve fixes ``t`` to
        that optimum and minimizes an index-weighted linear function of ``x``;
        this selects a repeatable action without changing the certified primary
        value. Feasibility and every stored cut are then reevaluated outside the
        solver before the result is accepted.
        """
        model, x, t = self._build_model()
        model.setObjective(t, GRB.MINIMIZE)
        model.optimize()
        primary = require_optimal(model)
        primary_value = primary.objective

        model.addConstr(t == primary_value, name="primary_epigraph_face")
        weights = np.arange(1, self.prices.size + 1, dtype=float)
        model.setObjective(weights @ x, GRB.MINIMIZE)
        model.optimize()
        secondary_decision = np.asarray(x.X, dtype=float)
        residual = self.validate_decision(secondary_decision)
        cut_values = [cut.evaluate(secondary_decision) for cut in self.cuts]
        certificate = max([0.0, *cut_values])
        secondary = require_optimal(
            model,
            certificate=certificate,
            physical_residual=residual,
            physical_scale=1.0,
        )
        preservation_tolerance = scale_aware_tolerance(certificate, primary_value)
        # Fixing t preserves the primary epigraph face, but the secondary action
        # may make every existing cut slack. Only a recomputed certificate above
        # the fixed face demonstrates failure to preserve the primary optimum.
        if certificate - primary_value > preservation_tolerance:
            raise RuntimeError(
                "secondary solve did not preserve the primary master value: "
                f"primary={primary_value:.17g}, certificate={certificate:.17g}, "
                f"tolerance={preservation_tolerance:.17g}"
            )
        diagnostics = GurobiDiagnostics(
            "OPTIMAL",
            primary_value,
            max(primary.gap, secondary.gap),
            primary.runtime + secondary.runtime,
            residual,
        )
        return MasterResult(
            secondary_decision,
            primary_value,
            residual,
            diagnostics,
            self.cuts,
            0,
            certificate,
        )


class ContinuousMaster(_BaseMaster):
    """Finite continuous-action epigraph master.

    The action domain is the entire fractional-knapsack polytope
    ``0 <= x <= 1, prices.T @ x <= budget``. Together with one affine epigraph
    constraint per generated adversarial pair, this is the LP stated in
    *Finite continuous master* (``prop:continuous_master``).
    """

    def _build_model(self) -> tuple[gp.Model, gp.MVar, gp.Var]:
        model = gp.Model("continuous_regret_master")
        configure_model(model)
        x = model.addMVar(self.prices.size, lb=0.0, ub=1.0, name="x")
        t = model.addVar(lb=0.0, name="t")
        self._add_common_model(model, x, t)
        return model, x, t

    def validate_decision(self, decision: np.ndarray) -> float:
        return self._check_common_decision(decision)[1]


class PureVertexMaster(_BaseMaster):
    """Exact strict-vertex epigraph master for the pure-action comparator.

    Binary vectors ``z`` and ``y`` plus fractional remainder ``f`` encode either
    a budget-slack binary vertex or a budget-tight vertex with one fractional
    coordinate. The formulation searches all strict fractional-knapsack
    vertices without explicitly enumerating them.
    """

    def _build_model(self) -> tuple[gp.Model, gp.MVar, gp.Var]:
        model = gp.Model("pure_vertex_regret_master")
        configure_model(model)
        # Tight integrality tolerance aligns the MIP solution with the
        # independent endpoint/one-fractional-coordinate audit below.
        model.Params.IntFeasTol = 1e-9
        z = model.addMVar(self.prices.size, vtype=GRB.BINARY, name="z")
        y = model.addMVar(self.prices.size, vtype=GRB.BINARY, name="y")
        f = model.addMVar(self.prices.size, lb=0.0, ub=1.0, name="f")
        x = model.addMVar(self.prices.size, lb=0.0, ub=1.0, name="x")
        t = model.addVar(lb=0.0, name="t")
        model.addConstr(x == z + f, name="vertex_decomposition")
        model.addConstr(f <= y, name="fraction_selector")
        model.addConstr(z + y <= 1.0, name="exclusive_selector")
        model.addConstr(y.sum() <= 1.0, name="one_fractional_coordinate")
        self._add_common_model(model, x, t)
        model.addConstr(self.prices @ x >= self.budget * y.sum(), name="fractional_budget_tight")
        return model, x, t

    def validate_decision(self, decision: np.ndarray) -> float:
        x, residual = self._check_common_decision(decision)
        coordinate_tolerance = 1e-6
        endpoint_distances = np.minimum(np.abs(x), np.abs(1.0 - x))
        ordered_distances = np.sort(endpoint_distances)[::-1]
        largest_distance = float(ordered_distances[0])
        fractional_budget_residual = 0.0
        if largest_distance <= coordinate_tolerance:
            structural_residual = largest_distance
        else:
            structural_residual = float(ordered_distances[1]) if x.size > 1 else 0.0
            load = float(self.prices @ x)
            fractional_budget_residual = abs(load - self.budget) / max(1.0, abs(self.budget))
        if structural_residual > coordinate_tolerance:
            raise ValueError("pure decision has multiple fractional coordinates and violates endpoint structure")
        if fractional_budget_residual > coordinate_tolerance:
            raise ValueError("one-fractional pure decision must be budget-tight")
        return max(residual, structural_residual, fractional_budget_residual)


Separator = Callable[[np.ndarray], Iterable[RegretCut]]


def _separate(master: _BaseMaster, separator: Separator, decision: np.ndarray) -> tuple[RegretCut, ...]:
    """Call a separator on a read-only action and validate all returned cuts."""
    query = np.asarray(decision, dtype=float).copy()
    query.setflags(write=False)
    output = separator(query)
    if isinstance(output, RegretCut):
        cuts = (output,)
    else:
        try:
            cuts = tuple(output)
        except TypeError as error:
            raise ValueError("separator must return one or more RegretCut objects") from error
    if not cuts or any(not isinstance(cut, RegretCut) for cut in cuts):
        raise ValueError("separator must return one or more RegretCut objects")
    if any(cut.cost.shape != master.prices.shape for cut in cuts):
        raise ValueError("separator cut dimension must match the master")
    for cut in cuts:
        cut.evaluate(query)
    return cuts


def run_constraint_generation(
    master: _BaseMaster,
    separator: Separator,
    initial_x: np.ndarray,
    max_iterations: int = 200,
    max_cuts_per_iteration: int | None = None,
) -> MasterResult:
    """Minimize the maximum oracle regret by deterministic cut generation.

    The separator is first queried at ``initial_x`` to seed the epigraph. Each
    outer iteration solves the current master, evaluates all returned cuts at
    the selected action, and adds materially violated cuts. When
    ``max_cuts_per_iteration`` is set, cuts are ranked by decreasing violation
    and exact canonical key; otherwise every unique violated cut is added.
    Convergence is accepted only after a second, independent final separation
    produces a certificate matching the master value.

    Parameters
    ----------
    master:
        A fresh :class:`ContinuousMaster` or :class:`PureVertexMaster`.
    separator:
        Callable mapping a read-only candidate action to one or more
        :class:`RegretCut` objects.
    initial_x:
        Feasible action at which the first oracle evidence is generated.
    max_iterations:
        Positive cap on master/separation iterations.
    max_cuts_per_iteration:
        Optional positive cap on newly retained cuts, after deterministic
        violation ranking.

    Returns
    -------
    MasterResult
        Final action, epigraph value, independent certificate, all generated
        cuts, and solve-local diagnostics.

    Raises
    ------
    RuntimeError
        If a violated cut duplicates an existing cut, the iteration limit is
        reached, or the independent final certificate disagrees with the master.
    """
    if not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")
    if max_cuts_per_iteration is not None and (
        isinstance(max_cuts_per_iteration, (bool, np.bool_))
        or not isinstance(max_cuts_per_iteration, Integral)
        or max_cuts_per_iteration <= 0
    ):
        raise ValueError("max_cuts_per_iteration must be a positive integer or None")
    cut_batch = None if max_cuts_per_iteration is None else int(max_cuts_per_iteration)
    initial = np.asarray(initial_x, dtype=float)
    master.validate_decision(initial)
    initial_cuts = _separate(master, separator, initial)
    if cut_batch is not None:
        initial_cuts = tuple(sorted(
            initial_cuts,
            key=lambda cut: (-cut.evaluate(initial), cut.key),
        )[:cut_batch])
    for cut in initial_cuts:
        master.add_cut(cut)

    for iteration in range(1, max_iterations + 1):
        solution = master.solve()
        separated = _separate(master, separator, solution.decision)
        values = np.array([cut.evaluate(solution.decision) for cut in separated], dtype=float)
        maximum = float(values.max())
        tolerance = scale_aware_tolerance(solution.master_value, maximum)
        violated = [
            (cut, float(value))
            for cut, value in zip(separated, values)
            if value > solution.master_value + tolerance
        ]
        if violated:
            unique_violated: dict[
                tuple[tuple[float, ...], float], tuple[RegretCut, float]
            ] = {}
            for cut, value in violated:
                unique_violated.setdefault(cut.key, (cut, value))
            selected = sorted(
                unique_violated.values(),
                key=lambda item: (-item[1], item[0].key),
            )
            if cut_batch is not None:
                selected = selected[:cut_batch]
            for cut, _ in selected:
                if not master.add_cut(cut):
                    raise RuntimeError("violated separator cut is a duplicate of an existing cut")
            if iteration == max_iterations:
                raise RuntimeError("constraint generation reached the iteration cap")
            continue

        final_cuts = _separate(master, separator, solution.decision)
        final_values = [cut.evaluate(solution.decision) for cut in final_cuts]
        certificate = max(0.0, *final_values)
        if abs(certificate - solution.master_value) > scale_aware_tolerance(certificate, solution.master_value):
            raise RuntimeError("independent final certificate disagrees with the master value")
        return MasterResult(
            solution.decision,
            solution.master_value,
            solution.feasibility_residual,
            solution.diagnostics,
            master.cuts,
            iteration,
            certificate,
        )

    raise RuntimeError("constraint generation reached the iteration cap")
