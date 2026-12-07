"""Direct Cost-RO comparators for the fractional-knapsack experiments.

These routines minimize worst-case *cost*, rather than worst-case regret, over
the same fractional-knapsack action set used by the proposed method. They cover
the residual L2 ball, contextual coordinate box, and local KNN ellipsoid used as
experimental uncertainty-set baselines. The known cost support is enforced as
``C <= -STRICT_SUPPORT_EPSILON``. Each robust counterpart is solved directly
with Gurobi and its returned action is independently checked for coordinate and
budget feasibility.

The formulations in this module are baselines; they do not implement the
paper's polyhedral SPO+ decomposition or its fixed-piece regret oracle.
"""

from __future__ import annotations

from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .gurobi_common import configure_model, require_optimal


STRICT_SUPPORT_EPSILON = 1e-6
PSD_EIGENVALUE_TOLERANCE = 1e-10


def _readonly_vector(value: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a nonempty finite vector")
    result = vector.copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class CostROResult:
    """Immutable action and diagnostics from one direct Cost-RO solve.

    ``robust_worst_case_cost`` is the optimized support-function value for the
    selected uncertainty set. ``feasibility_residual`` is the maximum normalized
    violation of action bounds or budget, and ``budget_utilization`` is
    ``prices.T @ decision / budget`` (defined as zero when the budget is zero).
    The decision is copied and made read-only.
    """

    decision: np.ndarray
    robust_worst_case_cost: float
    status: str
    gap: float
    runtime: float
    feasibility_residual: float
    budget_utilization: float

    def __post_init__(self) -> None:
        decision = _readonly_vector(self.decision, "decision")
        scalars = (
            self.robust_worst_case_cost,
            self.gap,
            self.runtime,
            self.feasibility_residual,
            self.budget_utilization,
        )
        if not all(np.isfinite(value) for value in scalars):
            raise ValueError("Cost-RO diagnostics must be finite")
        if self.status != "OPTIMAL" or self.gap < 0.0 or self.runtime < 0.0:
            raise ValueError("Cost-RO status and diagnostics are invalid")
        object.__setattr__(self, "decision", decision)


def _validate_problem(
    center: np.ndarray, prices: np.ndarray, budget: float
) -> tuple[np.ndarray, np.ndarray, float]:
    center_vector = _readonly_vector(center, "center")
    price_vector = _readonly_vector(prices, "prices")
    budget_value = float(budget)
    if center_vector.shape != price_vector.shape:
        raise ValueError("center and prices must have matching shapes")
    if np.any(price_vector <= 0.0) or not np.isfinite(budget_value) or budget_value < 0.0:
        raise ValueError("prices must be positive and budget must be finite and nonnegative")
    return center_vector, price_vector, budget_value


def _validate_radius(radius: float) -> float:
    radius_value = float(radius)
    if not np.isfinite(radius_value) or radius_value < 0.0:
        raise ValueError("radius must be finite and nonnegative")
    return radius_value


def _result(model: gp.Model, decision: gp.MVar, prices: np.ndarray, budget: float) -> CostROResult:
    if int(model.Status) != GRB.OPTIMAL:
        raise RuntimeError(f"Cost-RO solve has non-optimal status {model.Status}")
    vector = np.asarray(decision.X, dtype=float)
    budget_residual = max(0.0, float(prices @ vector - budget)) / max(
        1.0, abs(float(budget))
    )
    residual = max(
        0.0,
        -float(np.min(vector)),
        float(np.max(vector - 1.0)),
        budget_residual,
    )
    diagnostics = require_optimal(
        model, physical_residual=residual, physical_scale=1.0
    )
    if diagnostics.gap > 1e-6 or residual > 1e-6:
        raise RuntimeError("Cost-RO solve does not meet the required tolerance")
    utilization = float(prices @ vector / budget) if budget > 0.0 else 0.0
    return CostROResult(
        vector,
        float(model.ObjVal),
        diagnostics.status,
        diagnostics.gap,
        diagnostics.runtime,
        residual,
        utilization,
    )


def _add_knapsack(model: gp.Model, prices: np.ndarray, budget: float) -> gp.MVar:
    decision = model.addMVar(prices.size, lb=0.0, ub=1.0, name="x")
    model.addConstr(prices @ decision <= budget, name="budget")
    return decision


def _require_l2_support_intersection(center: np.ndarray, radius: float) -> None:
    support_distance = float(
        np.linalg.norm(np.maximum(center + STRICT_SUPPORT_EPSILON, 0.0))
    )
    if support_distance > radius:
        raise ValueError("L2 uncertainty/support intersection is empty")


def solve_residual_l2_cost_ro(
    center: np.ndarray, radius: float, prices: np.ndarray, budget: float
) -> CostROResult:
    """Solve the residual-L2 robust cost comparator.

    The uncertainty set is the intersection

    ``{C : ||C - center||_2 <= radius, C <= -STRICT_SUPPORT_EPSILON}``.

    The implemented SOCP is the support-function dual of
    ``min_{x in X} max_C C.T @ x``. ``center`` and ``prices`` must be matching
    finite vectors, ``radius`` and ``budget`` must be nonnegative, and the
    uncertainty/support intersection must be nonempty.

    Returns
    -------
    CostROResult
        Robust action, worst-case objective, solver evidence, and an independent
        knapsack-feasibility residual.
    """
    center_vector, price_vector, budget_value = _validate_problem(center, prices, budget)
    radius_value = _validate_radius(radius)
    _require_l2_support_intersection(center_vector, radius_value)
    model = gp.Model("residual_l2_cost_ro")
    configure_model(model)
    decision = _add_knapsack(model, price_vector, budget_value)
    multiplier = model.addMVar(center_vector.size, lb=0.0, name="lambda")
    difference = model.addMVar(center_vector.size, lb=-GRB.INFINITY, name="difference")
    norm_bound = model.addVar(lb=0.0, name="t")
    model.addConstr(difference == decision - multiplier, name="decision_difference")
    model.addGenConstrNorm(norm_bound, difference, 2.0, name="difference_norm")
    model.setObjective(
        center_vector @ (decision - multiplier)
        + radius_value * norm_bound
        - STRICT_SUPPORT_EPSILON * multiplier.sum(),
        GRB.MINIMIZE,
    )
    model.optimize()
    return _result(model, decision, price_vector, budget_value)


def solve_contextual_box_cost_ro(
    center: np.ndarray,
    scale: np.ndarray,
    radius: float,
    prices: np.ndarray,
    budget: float,
) -> CostROResult:
    """Solve the contextual-box robust cost comparator.

    The raw box has coordinate bounds ``center +/- radius * scale`` and is
    intersected with ``C <= -STRICT_SUPPORT_EPSILON``. Because every feasible
    action coordinate is nonnegative, the worst-case cost is attained at the
    supported upper endpoint coordinatewise, reducing the robust counterpart to
    one LP. ``scale`` must be nonnegative and dimensionally aligned with
    ``center``.
    """
    center_vector, price_vector, budget_value = _validate_problem(center, prices, budget)
    scale_vector = _readonly_vector(scale, "scale")
    radius_value = _validate_radius(radius)
    if scale_vector.shape != center_vector.shape or np.any(scale_vector < 0.0):
        raise ValueError("scale must be nonnegative and match center")
    lower = center_vector - radius_value * scale_vector
    if np.any(lower > -STRICT_SUPPORT_EPSILON):
        raise ValueError("box uncertainty/support intersection is empty")
    upper = np.minimum(
        center_vector + radius_value * scale_vector, -STRICT_SUPPORT_EPSILON
    )
    model = gp.Model("contextual_box_cost_ro")
    configure_model(model)
    decision = _add_knapsack(model, price_vector, budget_value)
    model.setObjective(upper @ decision, GRB.MINIMIZE)
    model.optimize()
    return _result(model, decision, price_vector, budget_value)


def solve_knn_ellipsoid_cost_ro(
    mean: np.ndarray,
    covariance: np.ndarray,
    radius: float,
    prices: np.ndarray,
    budget: float,
) -> CostROResult:
    """Solve the local-KNN ellipsoidal robust cost comparator.

    ``covariance`` defines the ellipsoidal shape around ``mean`` and may be
    positive semidefinite. The SOCP evaluates its support function after
    intersection with ``C <= -STRICT_SUPPORT_EPSILON``; zero eigenvalues are
    retained by the symmetric eigendecomposition rather than artificially
    jittered here.

    Parameters
    ----------
    mean, covariance:
        Finite ellipsoid center and matching symmetric positive-semidefinite
        covariance matrix.
    radius:
        Nonnegative Mahalanobis radius.
    prices, budget:
        Fractional-knapsack data.

    Raises
    ------
    ValueError
        If inputs are invalid or the primary solve identifies an empty
        uncertainty/support intersection through a nonoptimal status.
    """
    mean_vector, price_vector, budget_value = _validate_problem(mean, prices, budget)
    covariance_matrix = np.asarray(covariance, dtype=float)
    radius_value = _validate_radius(radius)
    if (
        covariance_matrix.shape != (mean_vector.size, mean_vector.size)
        or not np.all(np.isfinite(covariance_matrix))
        or not np.allclose(covariance_matrix, covariance_matrix.T, atol=1e-10, rtol=0.0)
    ):
        raise ValueError("covariance must be a finite symmetric matrix matching mean")
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    eigenvalue_scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    if float(np.min(eigenvalues)) < -PSD_EIGENVALUE_TOLERANCE * eigenvalue_scale:
        raise ValueError("covariance must be positive semidefinite")
    factor = eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))
    model = gp.Model("knn_ellipsoid_cost_ro")
    configure_model(model)
    decision = _add_knapsack(model, price_vector, budget_value)
    multiplier = model.addMVar(mean_vector.size, lb=0.0, name="lambda")
    difference = model.addMVar(mean_vector.size, lb=-GRB.INFINITY, name="difference")
    transformed = model.addMVar(mean_vector.size, lb=-GRB.INFINITY, name="transformed")
    norm_bound = model.addVar(lb=0.0, name="t")
    model.addConstr(difference == decision - multiplier, name="decision_difference")
    model.addConstr(transformed == factor.T @ difference, name="ellipsoid_transform")
    model.addGenConstrNorm(norm_bound, transformed, 2.0, name="ellipsoid_norm")
    model.setObjective(
        mean_vector @ (decision - multiplier)
        + radius_value * norm_bound
        - STRICT_SUPPORT_EPSILON * multiplier.sum(),
        GRB.MINIMIZE,
    )
    model.optimize()
    if int(model.Status) != GRB.OPTIMAL:
        raise ValueError(
            "KNN ellipsoid uncertainty/support intersection is empty "
            f"(Gurobi status {model.Status})"
        )
    return _result(model, decision, price_vector, budget_value)
