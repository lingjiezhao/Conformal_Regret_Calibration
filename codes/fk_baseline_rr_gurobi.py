"""Regret-certificate oracles over conventional uncertainty sets.

This module implements the three conventional uncertainty sets reported in the
paper: a residual Euclidean ball, a contextual coordinate box, and a local KNN
Mahalanobis ellipsoid, each intersected with the known cost support
``C <= support_upper``. For a candidate ``x``, the certificate oracle solves

``max_{C in uncertainty set, u in argmin_{v in X} C.T @ v} C.T @ (x - u)``.

The hindsight action ``u`` is encoded as a strict fractional-knapsack vertex,
which is sufficient for a linear cost optimum. The resulting nonconvex
bilinear model is cached and only its candidate-dependent objective
coefficients change between calls. The oracle is used for post-hoc regret
certification of the cost-robust baseline decisions and is distinct from the
proposed SPO+ active-piece formulation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable
import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .fk_masters_gurobi import RegretCut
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


def _readonly_matrix(value: np.ndarray, name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{name} must be a nonempty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be finite")
    result = matrix.copy()
    result.setflags(write=False)
    return result


def _validate_radius(radius: float) -> float:
    value = float(radius)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("radius must be finite and nonnegative")
    return value


def _validate_support_upper(support_upper: float) -> float:
    value = float(support_upper)
    if not np.isfinite(value):
        raise ValueError("support_upper must be finite")
    return value


def _metric_projection_to_upper(
    center: np.ndarray, precision: np.ndarray, support_upper: float
) -> tuple[np.ndarray, float]:
    """Project a center onto ``C <= support_upper`` in a precision metric.

    A deterministic active-set method solves the strictly convex quadratic
    projection used only to verify that a KNN ellipsoid intersects the known
    support and to initialize its cached oracle. The returned scalar is the
    Mahalanobis distance from ``center`` to the projection.
    """
    bounds = np.full(center.size, support_upper) - center
    active = set(np.flatnonzero(bounds < 0.0).tolist())
    displacement = np.zeros(center.size)
    tolerance = 1e-11 * max(1.0, float(np.max(np.abs(bounds))))
    for _ in range(10 * center.size * center.size + 10):
        active_indices = np.asarray(sorted(active), dtype=int)
        free_indices = np.asarray(
            [index for index in range(center.size) if index not in active], dtype=int
        )
        displacement.fill(0.0)
        if active_indices.size:
            displacement[active_indices] = bounds[active_indices]
        if free_indices.size and active_indices.size:
            displacement[free_indices] = np.linalg.solve(
                precision[np.ix_(free_indices, free_indices)],
                -precision[np.ix_(free_indices, active_indices)]
                @ displacement[active_indices],
            )
        violations = free_indices[
            displacement[free_indices] > bounds[free_indices] + tolerance
        ]
        if violations.size:
            active.add(
                int(violations[np.argmax(displacement[violations] - bounds[violations])])
            )
            continue
        gradient = precision @ displacement
        invalid_multipliers = active_indices[gradient[active_indices] > tolerance]
        if invalid_multipliers.size:
            active.remove(int(invalid_multipliers[np.argmax(gradient[invalid_multipliers])]))
            continue
        point = center + displacement
        squared_score = max(0.0, float(displacement @ precision @ displacement))
        return point, float(np.sqrt(squared_score))
    raise RuntimeError("failed to validate the ellipsoid/support intersection")


def _membership_vector(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.shape != shape or not np.all(np.isfinite(vector)):
        raise ValueError("cost must be finite and match the uncertainty-set dimension")
    return vector


@dataclass(frozen=True)
class ResidualL2Set:
    """Euclidean residual ball intersected with the known cost support.

    The set is
    ``{C : ||C - center||_2 <= radius, C <= support_upper}``.
    Construction validates nonemptiness and stores an immutable center.
    """

    center: np.ndarray
    radius: float
    support_upper: float = 0.0

    def __post_init__(self) -> None:
        center = _readonly_vector(self.center, "center")
        radius = _validate_radius(self.radius)
        support_upper = _validate_support_upper(self.support_upper)
        distance = float(np.linalg.norm(np.maximum(center - support_upper, 0.0)))
        if distance > radius + 1e-10 * max(1.0, distance, radius):
            raise ValueError("residual L2 set has empty intersection with the support")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "support_upper", support_upper)

    @property
    def dimension(self) -> int:
        return self.center.size

    def score(self, cost: np.ndarray) -> float:
        """Return the Euclidean distance from ``cost`` to the set center."""
        vector = _membership_vector(cost, self.center.shape)
        return float(np.linalg.norm(vector - self.center))

    def membership_residual(self, cost: np.ndarray) -> float:
        """Return the largest raw radius or support violation."""
        vector = _membership_vector(cost, self.center.shape)
        return max(
            0.0,
            self.score(vector) - self.radius,
            float(np.max(vector - self.support_upper)),
        )

    def contains(self, cost: np.ndarray, tolerance: float = 0.0) -> bool:
        """Test set membership with a nonnegative absolute tolerance."""
        tolerance_value = float(tolerance)
        if not np.isfinite(tolerance_value) or tolerance_value < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        return self.membership_residual(cost) <= tolerance_value


@dataclass(frozen=True)
class ContextualBoxSet:
    """Scaled contextual box intersected with the known cost support.

    Before support intersection, coordinate ``i`` ranges over
    ``center_i +/- radius * scale_i``. ``lower`` and the support-clipped
    ``upper`` are computed once and retained as immutable arrays. Scale entries
    are bounded below by ``1e-6`` so the normalized membership score is defined.
    """

    center: np.ndarray
    scale: np.ndarray
    radius: float
    support_upper: float = 0.0
    lower: np.ndarray = field(init=False)
    upper: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        center = _readonly_vector(self.center, "center")
        scale = _readonly_vector(self.scale, "scale")
        if scale.shape != center.shape or np.any(scale < 1e-6):
            raise ValueError("scale must match center and be at least 1e-6 coordinatewise")
        radius = _validate_radius(self.radius)
        support_upper = _validate_support_upper(self.support_upper)
        lower = _readonly_vector(center - radius * scale, "lower")
        upper = _readonly_vector(
            np.minimum(center + radius * scale, support_upper), "upper"
        )
        if np.any(lower > upper):
            raise ValueError("contextual box has empty intersection with the support")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "support_upper", support_upper)
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @property
    def dimension(self) -> int:
        return self.center.size

    def score(self, cost: np.ndarray) -> float:
        """Return the maximum scale-normalized displacement from the center."""
        vector = _membership_vector(cost, self.center.shape)
        return float(np.max(np.abs(vector - self.center) / self.scale))

    def membership_residual(self, cost: np.ndarray) -> float:
        """Return the largest coordinatewise box or support violation."""
        vector = _membership_vector(cost, self.center.shape)
        return max(
            0.0,
            float(np.max(self.lower - vector)),
            float(np.max(vector - self.upper)),
            float(np.max(vector - self.support_upper)),
        )

    def contains(self, cost: np.ndarray, tolerance: float = 0.0) -> bool:
        """Test supported-box membership with an absolute tolerance."""
        tolerance_value = float(tolerance)
        if not np.isfinite(tolerance_value) or tolerance_value < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        return self.membership_residual(cost) <= tolerance_value


@dataclass(frozen=True)
class KNNEllipsoidSet:
    """KNN Mahalanobis ellipsoid with local-statistics metadata.

    The set is
    ``{C : (C-mean).T @ covariance^{-1} @ (C-mean) <= radius^2,
    C <= support_upper}``. Covariance must be strictly positive definite.
    ``k``, ``min_eigenvalue``, and ``jitter`` are optional immutable metadata
    documenting how the local covariance was estimated; they do not alter
    membership after construction. The support projection is retained privately
    as a feasible warm start for the cached regret oracle.
    """

    mean: np.ndarray
    covariance: np.ndarray
    radius: float
    k: int | None = None
    min_eigenvalue: float | None = None
    jitter: float | None = None
    support_upper: float = 0.0
    inverse_covariance: np.ndarray = field(init=False)
    _support_projection: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        mean = _readonly_vector(self.mean, "mean")
        covariance = _readonly_matrix(self.covariance, "covariance")
        if covariance.shape != (mean.size, mean.size):
            raise ValueError("covariance dimension must match mean")
        if not np.array_equal(covariance, covariance.T):
            raise ValueError("covariance must be symmetric")
        eigenvalues = np.linalg.eigvalsh(covariance)
        if float(eigenvalues[0]) <= 0.0:
            raise ValueError("covariance must be positive definite")
        try:
            inverse = np.linalg.inv(covariance)
        except np.linalg.LinAlgError as error:  # pragma: no cover - eigensolver guards this
            raise ValueError("covariance must be positive definite") from error
        inverse = _readonly_matrix((inverse + inverse.T) / 2.0, "inverse_covariance")
        radius = _validate_radius(self.radius)
        support_upper = _validate_support_upper(self.support_upper)
        projection, minimum_score = _metric_projection_to_upper(
            mean, inverse, support_upper
        )
        if minimum_score > radius + 1e-10 * max(1.0, minimum_score, radius):
            raise ValueError("KNN ellipsoid has empty intersection with the support")
        projection = _readonly_vector(projection, "support_projection")
        if self.k is not None and (not isinstance(self.k, int) or self.k <= 0):
            raise ValueError("k metadata must be a positive integer")
        minimum = self.min_eigenvalue
        if minimum is not None and not np.isfinite(float(minimum)):
            raise ValueError("min_eigenvalue metadata must be finite")
        jitter = self.jitter
        if jitter is not None and (not np.isfinite(float(jitter)) or float(jitter) < 0.0):
            raise ValueError("jitter metadata must be finite and nonnegative")
        object.__setattr__(self, "mean", mean)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "support_upper", support_upper)
        object.__setattr__(self, "min_eigenvalue", None if minimum is None else float(minimum))
        object.__setattr__(self, "jitter", None if jitter is None else float(jitter))
        object.__setattr__(self, "inverse_covariance", inverse)
        object.__setattr__(self, "_support_projection", projection)

    @property
    def center(self) -> np.ndarray:
        """Expose ``mean`` through the common uncertainty-set interface."""
        return self.mean

    @property
    def dimension(self) -> int:
        return self.mean.size

    def score(self, cost: np.ndarray) -> float:
        """Return the Mahalanobis distance from ``cost`` to ``mean``."""
        vector = _membership_vector(cost, self.mean.shape)
        displacement = vector - self.mean
        squared = float(displacement @ self.inverse_covariance @ displacement)
        numerical_tolerance = 1e-12 * max(1.0, float(np.linalg.norm(displacement)) ** 2)
        if squared < -numerical_tolerance:
            raise RuntimeError("Mahalanobis score is numerically negative")
        return float(np.sqrt(max(0.0, squared)))

    def membership_residual(self, cost: np.ndarray) -> float:
        """Return the largest raw radius or support violation."""
        vector = _membership_vector(cost, self.mean.shape)
        return max(
            0.0,
            self.score(vector) - self.radius,
            float(np.max(vector - self.support_upper)),
        )

    def contains(self, cost: np.ndarray, tolerance: float = 0.0) -> bool:
        """Test supported-ellipsoid membership with an absolute tolerance."""
        tolerance_value = float(tolerance)
        if not np.isfinite(tolerance_value) or tolerance_value < 0.0:
            raise ValueError("tolerance must be finite and nonnegative")
        return self.membership_residual(cost) <= tolerance_value


SetSpec = ResidualL2Set | ContextualBoxSet | KNNEllipsoidSet


def _validate_problem(set_spec: SetSpec, prices: np.ndarray, budget: float) -> tuple[np.ndarray, float]:
    if not isinstance(set_spec, (ResidualL2Set, ContextualBoxSet, KNNEllipsoidSet)):
        raise ValueError("set_spec must be a supported baseline uncertainty set")
    price_vector = _readonly_vector(prices, "prices")
    budget_value = float(budget)
    if price_vector.shape != (set_spec.dimension,):
        raise ValueError("prices must match the uncertainty-set dimension")
    if np.any(price_vector <= 0.0) or not np.isfinite(budget_value) or budget_value < 0.0:
        raise ValueError("prices must be positive and budget finite and nonnegative")
    return price_vector, budget_value


def _validate_candidate(candidate: np.ndarray, prices: np.ndarray, budget: float) -> np.ndarray:
    decision = _readonly_vector(candidate, "candidate")
    if decision.shape != prices.shape:
        raise ValueError("candidate must match prices")
    coordinate_tolerance = 1e-6
    budget_tolerance = 1e-6 * max(1.0, abs(budget))
    if (
        float(np.min(decision)) < -coordinate_tolerance
        or float(np.max(decision)) > 1.0 + coordinate_tolerance
        or float(prices @ decision) > budget + budget_tolerance
    ):
        raise ValueError("candidate must satisfy the full fractional-knapsack domain")
    return decision


@dataclass(frozen=True)
class OracleResiduals:
    """Normalized independent residuals for a baseline separation solve.

    The fields cover uncertainty-set membership, supported cost sign, hindsight
    vertex/bound structure, hindsight budget use, and objective recomputation.
    ``maximum`` must summarize every preceding family.
    """

    uncertainty_set: float
    cost_sign: float
    hindsight_bounds: float
    hindsight_budget: float
    objective: float
    maximum: float

    def __post_init__(self) -> None:
        values = (
            self.uncertainty_set,
            self.cost_sign,
            self.hindsight_bounds,
            self.hindsight_budget,
            self.objective,
            self.maximum,
        )
        if not all(np.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("oracle residuals must be finite and nonnegative")
        if self.maximum != max(values[:-1]):
            raise ValueError("maximum must summarize every oracle residual")


@dataclass(frozen=True)
class BaselineOracleResult:
    """Immutable adversarial pair and tight cut from one oracle query.

    ``C_star`` and ``u_star`` are the accepted worst-case cost and its
    hindsight-optimal vertex. Their regret at the queried candidate is ``value``
    and is represented by ``cut``. Model identity and build/solve counters
    expose cache reuse for reproducibility tests.
    """

    value: float
    C_star: np.ndarray
    u_star: np.ndarray
    cut: RegretCut
    diagnostics: GurobiDiagnostics
    residuals: OracleResiduals
    model_identity: int
    build_count: int
    solve_count: int

    def __post_init__(self) -> None:
        cost = _readonly_vector(self.C_star, "C_star")
        anchor = _readonly_vector(self.u_star, "u_star")
        value = float(self.value)
        if cost.shape != anchor.shape or not np.isfinite(value):
            raise ValueError("oracle result vectors must match and value must be finite")
        if self.residuals.cost_sign > 1e-6:
            raise ValueError("C_star exceeds the accepted support numerical tolerance")
        if not np.array_equal(self.cut.cost, cost) or not np.array_equal(self.cut.anchor, anchor):
            raise ValueError("oracle cut must retain the accepted adversarial pair")
        if self.build_count != 1 or self.solve_count <= 0:
            raise ValueError("oracle cache counters are invalid")
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "C_star", cost)
        object.__setattr__(self, "u_star", anchor)

    @property
    def status(self) -> str:
        return self.diagnostics.status

    @property
    def gap(self) -> float:
        return self.diagnostics.gap

    @property
    def runtime(self) -> float:
        return self.diagnostics.runtime


class BaselineRegretOracle:
    """Cached nonconvex separator for one baseline uncertainty set.

    The model jointly chooses a supported cost ``C`` and a strict
    fractional-knapsack hindsight vertex ``u`` to maximize
    ``C.T @ (candidate - u)``. Binary/continuous vertex variables and exact
    McCormick constraints represent ``C_i * z_i``; the remaining
    ``C_i * f_i`` term is handled by Gurobi's spatial nonconvex solver.

    Geometry, bounds, and uncertainty-set constraints are built once.
    :meth:`evaluate` updates only the linear coefficient of ``C`` contributed by
    the candidate, supplies the last accepted solution as a warm start, and
    independently audits the uncertainty set, vertex structure, budget,
    bilinear products, and objective before returning a regret cut.
    """

    def __init__(
        self, set_spec: SetSpec, prices: np.ndarray, budget: float,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.set_spec = set_spec
        self.prices, self.budget = _validate_problem(set_spec, prices, budget)
        self._progress_callback = progress_callback
        self._build_count = 0
        self._solve_count = 0
        if isinstance(set_spec, ContextualBoxSet):
            self._last_cost = np.clip(set_spec.center, set_spec.lower, set_spec.upper)
        elif isinstance(set_spec, KNNEllipsoidSet):
            self._last_cost = np.asarray(set_spec._support_projection, dtype=float).copy()
        else:
            self._last_cost = np.minimum(set_spec.center, set_spec.support_upper)
        self._hindsight_load = min(self.budget, float(np.sum(self.prices)))
        self._hindsight_upper = np.minimum(1.0, self.budget / self.prices)
        self._last_hindsight = np.zeros(set_spec.dimension, dtype=float)
        remaining = self._hindsight_load
        for item in range(set_spec.dimension):
            amount = min(
                float(self._hindsight_upper[item]), max(0.0, remaining / self.prices[item])
            )
            self._last_hindsight[item] = amount
            remaining -= amount * self.prices[item]
        if isinstance(set_spec, ResidualL2Set):
            spread = np.full(set_spec.dimension, set_spec.radius)
            self._cost_lower = np.nextafter(set_spec.center - spread, -np.inf)
            self._cost_upper = np.minimum(
                np.nextafter(set_spec.center + spread, np.inf), set_spec.support_upper
            )
        elif isinstance(set_spec, ContextualBoxSet):
            spread = set_spec.radius * set_spec.scale
            self._cost_lower = np.asarray(set_spec.lower, dtype=float).copy()
            self._cost_upper = np.asarray(set_spec.upper, dtype=float).copy()
        else:
            spread = set_spec.radius * np.sqrt(np.diag(set_spec.covariance))
            self._cost_lower = np.nextafter(set_spec.center - spread, -np.inf)
            self._cost_upper = np.minimum(
                np.nextafter(set_spec.center + spread, np.inf), set_spec.support_upper
            )
        self._cost_scale = max(
            1.0,
            float(np.max(np.abs(set_spec.center))),
            float(np.max(spread)),
            abs(set_spec.support_upper),
        )
        self._last_z = np.isclose(self._last_hindsight, 1.0, rtol=0.0, atol=1e-10).astype(float)
        self._last_f = self._last_hindsight - self._last_z
        self._last_y = (self._last_f > 1e-10).astype(float)
        self._last_cost_times_z = self._last_cost * self._last_z
        self._last_shape = np.zeros(set_spec.dimension, dtype=float)
        if not isinstance(set_spec, ContextualBoxSet) and set_spec.radius > 0.0:
            displacement = self._last_cost - set_spec.center
            if isinstance(set_spec, ResidualL2Set):
                self._last_shape = displacement / set_spec.radius
            else:
                factor = np.linalg.cholesky(set_spec.covariance)
                self._last_shape = np.linalg.solve(factor, displacement) / set_spec.radius
        self._build_model()

    def _build_model(self) -> None:
        """Build the candidate-independent nonconvex separation model once."""
        model = gp.Model("baseline_regret_oracle")
        configure_model(model, nonconvex=True)
        model.Params.FeasibilityTol = 1e-9
        model.Params.IntFeasTol = 1e-7
        dimension = self.prices.size
        cost = model.addMVar(
            dimension, lb=self._cost_lower, ub=self._cost_upper, name="C"
        )
        z = model.addMVar(dimension, vtype=GRB.BINARY, name="z")
        y = model.addMVar(dimension, vtype=GRB.BINARY, name="y")
        f = model.addMVar(dimension, lb=0.0, ub=1.0, name="f")
        hindsight = model.addMVar(
            dimension, lb=0.0, ub=self._hindsight_upper, name="u"
        )
        cost_times_z = model.addMVar(
            dimension, lb=self._cost_lower, ub=np.maximum(self._cost_upper, 0.0),
            name="C_times_z",
        )
        model.addConstr(hindsight == z + f, name="hindsight_vertex_decomposition")
        model.addConstr(f <= y, name="hindsight_fraction_selector")
        model.addConstr(z + y <= 1.0, name="hindsight_exclusive_selector")
        model.addConstr(y.sum() <= 1.0, name="hindsight_one_fractional_coordinate")
        model.addConstr(
            self.prices @ hindsight == self._hindsight_load, name="hindsight_budget"
        )
        model.addConstr(
            self.prices @ hindsight >= self.budget * y.sum(),
            name="hindsight_fractional_budget_tight",
        )
        model.addConstr(
            cost_times_z >= self._cost_lower * z, name="mccormick_lower_binary"
        )
        model.addConstr(
            cost_times_z <= self._cost_upper * z, name="mccormick_upper_binary"
        )
        model.addConstr(
            cost_times_z >= cost - self._cost_upper * (1.0 - z),
            name="mccormick_lower_cost",
        )
        model.addConstr(
            cost_times_z <= cost - self._cost_lower * (1.0 - z),
            name="mccormick_upper_cost",
        )
        if isinstance(self.set_spec, ResidualL2Set):
            if self.set_spec.radius == 0.0:
                shape = None
                model.addConstr(cost == self.set_spec.center, name="fixed_residual_l2")
            else:
                shape = model.addMVar(dimension, lb=-1.0, ub=1.0, name="set_shape")
                model.addConstr(
                    cost == self.set_spec.center + self.set_spec.radius * shape,
                    name="residual_l2_parameterization",
                )
                model.addConstr(shape @ shape <= 1.0, name="residual_l2")
        elif isinstance(self.set_spec, ContextualBoxSet):
            shape = None
        else:
            if self.set_spec.radius == 0.0:
                shape = None
                model.addConstr(cost == self.set_spec.mean, name="fixed_knn_ellipsoid")
            else:
                shape = model.addMVar(dimension, lb=-1.0, ub=1.0, name="set_shape")
                factor = np.linalg.cholesky(self.set_spec.covariance)
                model.addConstr(
                    cost == self.set_spec.mean + self.set_spec.radius * (factor @ shape),
                    name="knn_ellipsoid_parameterization",
                )
                model.addConstr(shape @ shape <= 1.0, name="knn_ellipsoid")
        model.setObjective(-(cost_times_z.sum() + cost @ f), GRB.MAXIMIZE)
        model.update()
        self._model = model
        self._cost = cost
        self._z = z
        self._y = y
        self._f = f
        self._u = hindsight
        self._cost_times_z = cost_times_z
        self._shape = shape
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
        hindsight: np.ndarray,
        structural_residual: float = 0.0,
    ) -> OracleResiduals:
        if isinstance(self.set_spec, ResidualL2Set):
            geometric_excess = max(0.0, self.set_spec.score(cost) - self.set_spec.radius)
            set_residual = geometric_excess / max(1.0, self.set_spec.radius)
        elif isinstance(self.set_spec, ContextualBoxSet):
            lower_excess = np.maximum(self.set_spec.lower - cost, 0.0)
            upper_excess = np.maximum(cost - self.set_spec.upper, 0.0)
            coordinate_scale = np.maximum(1.0, self.set_spec.radius * self.set_spec.scale)
            set_residual = float(
                np.max(np.maximum(lower_excess, upper_excess) / coordinate_scale)
            )
        else:
            geometric_excess = max(0.0, self.set_spec.score(cost) - self.set_spec.radius)
            set_residual = geometric_excess / max(1.0, self.set_spec.radius)
        sign_residual = max(
            0.0, float(np.max(cost - self.set_spec.support_upper))
        ) / self._cost_scale
        bounds_residual = max(
            0.0, -float(np.min(hindsight)),
            float(np.max(hindsight - self._hindsight_upper)),
            float(structural_residual),
        )
        budget_residual = abs(float(self.prices @ hindsight - self._hindsight_load)) / max(
            1.0, abs(self._hindsight_load)
        )
        recomputed = float(cost @ (candidate - hindsight))
        objective_residual = abs(float(objective) - recomputed) / max(
            1.0, abs(float(objective)), abs(recomputed)
        )
        values = (
            set_residual,
            sign_residual,
            bounds_residual,
            budget_residual,
            objective_residual,
        )
        return OracleResiduals(*values, max(values))

    def _optimize_once(self) -> GurobiDiagnostics:
        """Run and validate one solve using the shared MIP/nonconvex gap policy."""
        self._model.optimize()
        return require_optimal(self._model)

    def _snapshot(
        self, candidate: np.ndarray, diagnostics: GurobiDiagnostics
    ) -> tuple[np.ndarray, np.ndarray, float, OracleResiduals]:
        """Read the solution and recompute every feasibility evidence family."""
        cost = np.asarray(self._cost.X, dtype=float)
        z = np.asarray(self._z.X, dtype=float)
        y = np.asarray(self._y.X, dtype=float)
        f = np.asarray(self._f.X, dtype=float)
        hindsight = np.asarray(self._u.X, dtype=float)
        cost_times_z = np.asarray(self._cost_times_z.X, dtype=float)
        if not all(
            np.all(np.isfinite(values))
            for values in (cost, z, y, f, hindsight, cost_times_z)
        ):
            raise RuntimeError("baseline oracle returned nonfinite variables")
        recomputed = float(cost @ (candidate - hindsight))
        if not np.isfinite(recomputed):
            raise RuntimeError("baseline oracle returned a nonfinite objective")
        integrality = max(
            float(np.max(np.minimum(np.abs(z), np.abs(z - 1.0)))),
            float(np.max(np.minimum(np.abs(y), np.abs(y - 1.0)))),
        )
        structural_residual = max(
            integrality,
            float(np.max(np.abs(hindsight - z - f))),
            max(0.0, -float(np.min(f))),
            max(0.0, float(np.max(f - y))),
            max(0.0, float(np.max(z + y - 1.0))),
            max(0.0, float(np.sum(y) - 1.0)),
            max(0.0, float(self.budget * np.sum(y) - self.prices @ hindsight))
            / max(1.0, abs(self.budget)),
            float(np.max(np.abs(cost_times_z - cost * z))) / self._cost_scale,
        )
        if self._shape is not None:
            shape = np.asarray(self._shape.X, dtype=float)
            if not np.all(np.isfinite(shape)):
                raise RuntimeError("baseline oracle returned a nonfinite uncertainty shape")
            if isinstance(self.set_spec, ResidualL2Set):
                reconstructed = self.set_spec.center + self.set_spec.radius * shape
            else:
                factor = np.linalg.cholesky(self.set_spec.covariance)
                reconstructed = self.set_spec.mean + self.set_spec.radius * (factor @ shape)
            shape_residual = max(
                float(np.max(np.abs(cost - reconstructed))) / self._cost_scale,
                max(0.0, float(np.linalg.norm(shape)) - 1.0),
            )
            structural_residual = max(structural_residual, shape_residual)
        residuals = self._residuals(
            candidate, diagnostics.objective, cost, hindsight, structural_residual
        )
        return cost, hindsight, recomputed, residuals

    def _reject_residuals(self, residuals: OracleResiduals) -> None:
        if residuals.uncertainty_set > 1e-6:
            raise RuntimeError("baseline oracle uncertainty-set residual exceeds 1e-6")
        if residuals.cost_sign > 1e-6:
            raise RuntimeError(
                f"baseline oracle violated C <= {self.set_spec.support_upper:g}"
            )
        if residuals.hindsight_bounds > 1e-6 or residuals.hindsight_budget > 1e-6:
            raise RuntimeError("baseline oracle returned infeasible hindsight")
        if residuals.objective > 1e-6:
            raise RuntimeError("Gurobi objective disagrees with the recomputed regret objective")
        if residuals.maximum > 1e-6:
            raise RuntimeError("baseline oracle normalized residual exceeds 1e-6")

    def evaluate(self, candidate: np.ndarray) -> BaselineOracleResult:
        """Separate one feasible pure-master candidate.

        The cached model is warm-started from the last accepted adversarial pair.
        A second solve with increased ``NumericFocus`` is attempted only if the
        first spatial optimum fails an independent residual audit. The accepted
        result must have relative gap and every normalized residual at most
        ``1e-6``; its returned affine cut is checked to be tight at ``candidate``.
        Optional progress messages report wall time and evidence without
        changing the optimization result.
        """
        decision = _validate_candidate(candidate, self.prices, self.budget)
        self._model.Params.NumericFocus = 0
        self._cost.Obj = decision
        self._cost.Start = self._last_cost
        self._z.Start = self._last_z
        self._y.Start = self._last_y
        self._f.Start = self._last_f
        self._u.Start = self._last_hindsight
        self._cost_times_z.Start = self._last_cost_times_z
        if self._shape is not None:
            self._shape.Start = self._last_shape
        self._model.update()
        self._solve_count += 1
        candidate_key = tuple(float(value) for value in np.round(decision, 10))
        wall_started = perf_counter()
        if self._progress_callback is not None:
            self._progress_callback(
                f"oracle evaluate start solve_count={self._solve_count} candidate_key={candidate_key}"
            )
        preliminary = self._optimize_once()
        accepted_runtime = preliminary.runtime
        cost, hindsight, recomputed, residuals = self._snapshot(decision, preliminary)
        # A spatial solve can occasionally report OPTIMAL at a QCP boundary
        # point just outside the independent residual threshold. Retry the same
        # cached model with stronger numerical focus only when that evidence
        # requires it; ordinary bilinear instances retain the faster path.
        if residuals.maximum > 1e-6:
            self._model.Params.NumericFocus = 2
            try:
                preliminary = self._optimize_once()
            finally:
                self._model.Params.NumericFocus = 0
            accepted_runtime += preliminary.runtime
            cost, hindsight, recomputed, residuals = self._snapshot(
                decision, preliminary
            )
        self._reject_residuals(residuals)
        self._last_cost = cost.copy()
        self._last_hindsight = hindsight.copy()
        self._last_z = np.asarray(self._z.X, dtype=float).copy()
        self._last_y = np.asarray(self._y.X, dtype=float).copy()
        self._last_f = np.asarray(self._f.X, dtype=float).copy()
        self._last_cost_times_z = np.asarray(self._cost_times_z.X, dtype=float).copy()
        if self._shape is not None:
            self._last_shape = np.asarray(self._shape.X, dtype=float).copy()
        diagnostics = require_optimal(
            self._model,
            certificate=recomputed,
            physical_residual=residuals.maximum,
            physical_scale=1.0,
        )
        diagnostics = GurobiDiagnostics(
            diagnostics.status,
            diagnostics.objective,
            preliminary.gap,
            accepted_runtime,
            diagnostics.physical_residual,
        )
        cut = RegretCut(cost, hindsight)
        if abs(cut.evaluate(decision) - recomputed) > scale_aware_tolerance(cut.evaluate(decision), recomputed):
            raise RuntimeError("baseline oracle cut is not tight at the candidate")
        result = BaselineOracleResult(
            recomputed,
            cost,
            hindsight,
            cut,
            diagnostics,
            residuals,
            self.model_identity,
            self.build_count,
            self.solve_count,
        )
        if self._progress_callback is not None:
            self._progress_callback(
                f"oracle evaluate end solve_count={self._solve_count} candidate_key={candidate_key} "
                f"runtime={perf_counter() - wall_started:.6f} gap={result.gap:.9g} "
                f"residual={result.residuals.maximum:.9g}"
            )
        return result
