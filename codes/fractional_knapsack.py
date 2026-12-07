"""Reproducible fractional-knapsack data and optimization primitives.

The feasible action set used throughout the paper is

``X = {x in [0, 1]^d : prices.T @ x <= budget}``.

This module provides the synthetic contextual data generator, an independently
validated Gurobi reference solver, exhaustive vertex enumeration for small
instances, and the realized-regret/SPO+ quantities reported in the experiments.
All pseudo-random streams are derived from a global seed and a stable stream
name, so changing one split size or adding an unrelated random draw does not
silently reuse another component's stream.  Optimization ties are resolved by
a deterministic secondary objective; this is important because the
polyhedral-decomposition routines require a reproducible nominal vertex.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import blake2b
from itertools import product
from typing import Literal

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from .config import (
    GLOBAL_SEED,
    GUROBI_FEASIBILITY_TOL,
    GUROBI_MIP_GAP,
    GUROBI_OPTIMALITY_TOL,
    VERTEX_TOL,
    ExperimentConfig,
)


def _readonly(array: np.ndarray) -> np.ndarray:
    result = np.asarray(array).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class FractionalKnapsackSplit:
    """One immutable contextual fractional-knapsack data split.

    Each row is one problem instance. ``Z`` contains its context, ``values`` the
    sampled nonnegative item values, and ``costs = -values`` the minimization
    convention used by the robust-optimization code. ``conditional_means`` are
    the noise-free conditional values. ``prices`` and ``budgets`` define the
    instance-specific feasible action set, while ``budget_loads`` stores the
    dimensionless ratio ``budget / sum(prices)``. Arrays are copied and made
    read-only during construction so downstream experiments cannot mutate a
    shared split in place.
    """

    sample_ids: np.ndarray
    Z: np.ndarray
    values: np.ndarray
    costs: np.ndarray
    conditional_means: np.ndarray
    prices: np.ndarray
    budgets: np.ndarray
    budget_loads: np.ndarray

    def __post_init__(self) -> None:
        fields = ("sample_ids", "Z", "values", "costs", "conditional_means", "prices", "budgets", "budget_loads")
        for field in fields:
            object.__setattr__(self, field, _readonly(getattr(self, field)))
        n = self.sample_ids.shape[0]
        if self.Z.ndim != 2 or self.values.ndim != 2 or self.prices.ndim != 2:
            raise ValueError("contexts, values, and prices must be matrices")
        if self.Z.shape[0] != n or self.values.shape[0] != n or self.prices.shape[0] != n:
            raise ValueError("split fields must share a sample count")
        if self.values.shape != self.costs.shape or self.values.shape != self.conditional_means.shape:
            raise ValueError("value, cost, and conditional-mean shapes must match")
        if self.prices.shape != self.values.shape:
            raise ValueError("prices and values must have matching item dimensions")
        if self.budgets.shape != (n,) or self.budget_loads.shape != (n,):
            raise ValueError("budgets and loads must be one-dimensional per sample")


@dataclass(frozen=True)
class SolverDiagnostics:
    """Numerical evidence retained from one reference knapsack solve.

    ``objective`` is the primary cost/value objective before deterministic
    tie-breaking. ``feasibility_residual`` is the largest unnormalized violation
    of the coordinate bounds or budget constraint.
    """

    status: str
    objective: float
    gap: float
    runtime: float
    feasibility_residual: float


def _seed_for(name: str, seed: int = GLOBAL_SEED) -> int:
    digest = blake2b(name.encode("utf-8"), digest_size=8, person=b"spocro42").digest()
    return int(np.random.SeedSequence([seed, int.from_bytes(digest, "little")]).generate_state(1)[0])


def _named_rng(name: str, seed: int = GLOBAL_SEED) -> np.random.Generator:
    return np.random.default_rng(_seed_for(name, seed))


def generate_theta(config: ExperimentConfig, seed: int = GLOBAL_SEED) -> np.ndarray:
    """Generate the shared nonnegative context-to-value signal matrix.

    The first ``n_features - 2`` columns have independently sampled sparse
    coefficients; the final two columns are exactly zero. The named random
    stream depends only on the requested dimensions and ``seed``.

    Parameters
    ----------
    config:
        Experiment dimensions, including the item and context counts.
    seed:
        Root seed from which the matrix-specific stream is derived.

    Returns
    -------
    numpy.ndarray
        A ``(n_items, n_features)`` matrix used by every generated split.
    """
    rng = _named_rng(f"theta:{config.n_items}:{config.n_features}", seed)
    theta = np.zeros((config.n_items, config.n_features), dtype=float)
    active = rng.binomial(1, 0.5, size=(config.n_items, config.n_features - 2))
    theta[:, :-2] = active * rng.uniform(0.8, 1.2, size=active.shape)
    return theta


def _generate_observations(config: ExperimentConfig, theta: np.ndarray, rng: np.random.Generator, size: int) -> FractionalKnapsackSplit:
    Z = rng.uniform(0.0, 4.0, size=(size, config.n_features))
    means = (Z @ theta.T) ** 2
    values = means * rng.uniform(0.8, 1.2, size=means.shape)
    prices = rng.integers(100, 1001, size=(size, config.n_items), endpoint=False)
    loads = prices.sum(axis=1).astype(float)
    maximums = prices.max(axis=1).astype(float)
    u1 = rng.uniform(0.0, 1.0, size=size)
    u2 = rng.uniform(0.0, 1.0, size=size)
    upper = np.minimum(loads - 1e-9, np.maximum(maximums + 1e-9, loads - u1 * maximums))
    budgets = maximums + u2 * (upper - maximums)
    return FractionalKnapsackSplit(
        sample_ids=np.arange(size, dtype=int),
        Z=Z,
        values=values,
        costs=-values,
        conditional_means=means,
        prices=prices,
        budgets=budgets,
        budget_loads=budgets / loads,
    )


def _slice_split(split: FractionalKnapsackSplit, start: int, stop: int) -> FractionalKnapsackSplit:
    return FractionalKnapsackSplit(
        sample_ids=split.sample_ids[start:stop], Z=split.Z[start:stop], values=split.values[start:stop],
        costs=split.costs[start:stop], conditional_means=split.conditional_means[start:stop],
        prices=split.prices[start:stop], budgets=split.budgets[start:stop], budget_loads=split.budget_loads[start:stop],
    )


def generate_splits(config: ExperimentConfig, seed: int = GLOBAL_SEED) -> tuple[FractionalKnapsackSplit, FractionalKnapsackSplit, FractionalKnapsackSplit]:
    """Generate deterministic train, calibration, and test observations.

    A single ``theta`` and one named observation stream generate the concatenated
    sample, which is then sliced without reshuffling. Consequently the three
    splits share the same data-generating mechanism and remain reproducible for
    fixed ``config`` and ``seed``.

    Returns
    -------
    tuple[FractionalKnapsackSplit, FractionalKnapsackSplit, FractionalKnapsackSplit]
        The train, calibration, and test splits, in that order.
    """
    theta = generate_theta(config, seed)
    total = config.n_train + config.n_calibration + config.n_test
    stream = f"observations:{config.n_items}:{config.n_features}:{config.n_train}:{config.n_calibration}:{config.n_test}"
    full = _generate_observations(config, theta, _named_rng(stream, seed), total)
    train = _slice_split(full, 0, config.n_train)
    calibration = _slice_split(full, config.n_train, config.n_train + config.n_calibration)
    test = _slice_split(full, config.n_train + config.n_calibration, total)
    return train, calibration, test


def _validate_problem(cost: np.ndarray, prices: np.ndarray, budget: float) -> tuple[np.ndarray, np.ndarray, float]:
    cost = np.asarray(cost, dtype=float)
    prices = np.asarray(prices, dtype=float)
    if cost.ndim != 1 or prices.ndim != 1 or cost.shape != prices.shape:
        raise ValueError("cost and prices must be matching vectors")
    if not np.all(np.isfinite(cost)) or not np.all(np.isfinite(prices)) or not np.isfinite(budget):
        raise ValueError("problem data must be finite")
    if np.any(prices <= 0.0) or budget < 0.0:
        raise ValueError("prices must be positive and budget nonnegative")
    return cost, prices, float(budget)


def decision_feasibility_residual(
    decision: np.ndarray, prices: np.ndarray, budget: float
) -> float:
    """Return the largest bound or normalized budget violation.

    This independent reporting diagnostic evaluates the coordinate bounds
    ``0 <= decision <= 1`` and normalizes only the budget violation by
    ``max(1, abs(budget))``.  It does not apply a feasibility tolerance, so
    callers can retain the raw residual in experimental evidence.
    """
    vector = np.asarray(decision, dtype=float)
    weights = np.asarray(prices, dtype=float)
    capacity = float(budget)
    if (
        vector.ndim != 1
        or weights.ndim != 1
        or vector.shape != weights.shape
        or vector.size == 0
    ):
        raise ValueError("decision and prices must be matching nonempty vectors")
    if (
        not np.all(np.isfinite(vector))
        or not np.all(np.isfinite(weights))
        or not np.isfinite(capacity)
    ):
        raise ValueError("decision, prices, and budget must be finite")
    bound_residual = max(
        0.0,
        float(np.max(-vector)),
        float(np.max(vector - 1.0)),
    )
    budget_residual = max(
        0.0, float(weights @ vector - capacity)
    ) / max(1.0, abs(capacity))
    return max(bound_residual, budget_residual)


def _configure_lp(model: gp.Model) -> None:
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.Seed = GLOBAL_SEED
    model.Params.MIPGap = GUROBI_MIP_GAP
    model.Params.FeasibilityTol = GUROBI_FEASIBILITY_TOL
    model.Params.OptimalityTol = GUROBI_OPTIMALITY_TOL
    model.Params.Method = 1


def solve_fk_lp(cost: np.ndarray, prices: np.ndarray, budget: float, sense: Literal["min", "max"] = "min") -> tuple[np.ndarray, SolverDiagnostics]:
    """Solve a fractional-knapsack LP and return a deterministic strict vertex.

    The primary problem optimizes ``cost.T @ x`` over ``X`` using one Gurobi
    thread and dual simplex. A second linear objective is optimized on the
    primary optimal face to select a repeatable vertex when the primary optimum
    is not unique. The returned diagnostics retain the primary objective and
    aggregate both solve runtimes.

    Parameters
    ----------
    cost, prices:
        Matching finite vectors. Prices must be strictly positive.
    budget:
        Nonnegative knapsack capacity.
    sense:
        ``"min"`` for the cost convention or ``"max"`` for the value
        convention.

    Returns
    -------
    tuple[numpy.ndarray, SolverDiagnostics]
        The selected feasible vertex and independently checked solve evidence.

    Raises
    ------
    ValueError
        If the data or optimization sense is invalid.
    RuntimeError
        If either solve is nonoptimal, the primary value is not preserved, or
        the selected point fails the strict-vertex check.
    """
    cost, prices, budget = _validate_problem(cost, prices, budget)
    if sense not in {"min", "max"}:
        raise ValueError("sense must be 'min' or 'max'")
    model = gp.Model("fractional_knapsack")
    _configure_lp(model)
    x = model.addMVar(cost.size, lb=0.0, ub=1.0, name="x")
    model.addConstr(prices @ x <= budget, name="budget")
    model.setObjective(cost @ x, GRB.MINIMIZE if sense == "min" else GRB.MAXIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"fractional-knapsack solve failed with status {model.Status}")
    primary_objective = float(model.ObjVal)
    primary_runtime = float(model.Runtime)
    primary_tolerance = 1e-7 * max(1.0, abs(primary_objective))
    model.addConstr(cost @ x == primary_objective, name="primary_value")
    secondary = prices * np.arange(cost.size, 0, -1, dtype=float)
    model.setObjective(secondary @ x, GRB.MINIMIZE)
    model.optimize()
    if model.Status != GRB.OPTIMAL:
        raise RuntimeError(f"fractional-knapsack tie-break failed with status {model.Status}")
    solution = np.asarray(x.X, dtype=float)
    residual = max(float(np.max(-solution)), float(np.max(solution - 1.0)), float(prices @ solution - budget), 0.0)
    primary_residual = abs(float(cost @ solution) - primary_objective)
    if not np.all(np.isfinite(solution)) or residual > 1e-6 * max(1.0, abs(budget)) or primary_residual > primary_tolerance:
        raise RuntimeError("fractional-knapsack solver returned an infeasible solution")
    fractional = (solution > VERTEX_TOL) & (solution < 1.0 - VERTEX_TOL)
    is_vertex = (not fractional.any()) or (
        fractional.sum() == 1 and abs(float(prices @ solution - budget)) <= 1e-7 * max(1.0, abs(budget))
    )
    if not is_vertex:
        raise RuntimeError("fractional-knapsack tie-break did not return a strict polytope vertex")
    return solution, SolverDiagnostics("OPTIMAL", primary_objective, float(getattr(model, "MIPGap", 0.0)), primary_runtime + float(model.Runtime), residual)


def greedy_fk(cost: np.ndarray, prices: np.ndarray, budget: float, sense: Literal["min", "max"] = "min") -> np.ndarray:
    """Return the ratio-sorted greedy solution used for cross-validation.

    Stable mergesort resolves equal cost-to-price ratios by item index. This
    implementation is intentionally independent of Gurobi and is used to check
    the reference LP on small instances; formal experiment outputs use
    :func:`solve_fk_lp`.
    """
    cost, prices, budget = _validate_problem(cost, prices, budget)
    if sense not in {"min", "max"}:
        raise ValueError("sense must be 'min' or 'max'")
    ratios = cost / prices
    order = np.argsort(ratios if sense == "min" else -ratios, kind="mergesort")
    solution = np.zeros(cost.size, dtype=float)
    remaining = budget
    for index in order:
        useful = ratios[index] < 0.0 if sense == "min" else ratios[index] > 0.0
        if not useful or remaining <= 0.0:
            break
        amount = min(1.0, remaining / prices[index])
        solution[index] = amount
        remaining -= amount * prices[index]
    return solution


def enumerate_vertices(prices: np.ndarray, budget: float) -> list[np.ndarray]:
    """Enumerate every strict vertex of a small fractional-knapsack polytope.

    Strict vertices are either budget-slack binary points or budget-tight points
    with exactly one fractional coordinate. Canonical 10-decimal keys remove
    duplicate constructions and make the return order deterministic. A
    budget-tight binary point is rejected because that degeneracy violates the
    strict vertex representation assumed by the adjacency routines supporting
    the paper's *Polyhedral Decomposition* (``thm:decomposition``).
    """
    _, prices, budget = _validate_problem(np.zeros(len(prices)), prices, budget)
    n_items = prices.size
    vertices: dict[tuple[float, ...], np.ndarray] = {}
    for bits in product((0.0, 1.0), repeat=n_items):
        x = np.asarray(bits, dtype=float)
        load = float(prices @ x)
        if abs(load - budget) <= VERTEX_TOL:
            raise ValueError("budget-tight binary degeneracy prevents strict vertex enumeration")
        if load < budget - VERTEX_TOL:
            vertices[tuple(np.round(x, 10))] = x
    for fractional_index in range(n_items):
        other_indices = [index for index in range(n_items) if index != fractional_index]
        for bits in product((0.0, 1.0), repeat=n_items - 1):
            x = np.zeros(n_items, dtype=float)
            x[other_indices] = bits
            x[fractional_index] = (budget - prices @ x) / prices[fractional_index]
            if VERTEX_TOL < x[fractional_index] < 1.0 - VERTEX_TOL:
                vertices[tuple(np.round(x, 10))] = x
    return [vertices[key] for key in sorted(vertices)]


def _validate_decision(x: np.ndarray, prices: np.ndarray, budget: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.shape != prices.shape or not np.all(np.isfinite(x)):
        raise ValueError("decision must be a finite vector matching prices")
    tolerance = 1e-7 * max(1.0, abs(budget))
    if np.any(x < -tolerance) or np.any(x > 1.0 + tolerance) or prices @ x > budget + tolerance:
        raise ValueError("decision must satisfy fractional-knapsack feasibility")
    return x


def cost_regret(x: np.ndarray, cost: np.ndarray, prices: np.ndarray, budget: float) -> float:
    """Compute cost regret ``cost.T @ x - min_{u in X} cost.T @ u``.

    The hindsight optimum is obtained from the deterministic Gurobi reference
    LP, after independently validating that ``x`` belongs to ``X``.
    """
    cost, prices, budget = _validate_problem(cost, prices, budget)
    x = _validate_decision(x, prices, budget)
    _, diagnostics = solve_fk_lp(cost, prices, budget, sense="min")
    return float(np.asarray(cost, dtype=float) @ x - diagnostics.objective)


def value_regret(x: np.ndarray, values: np.ndarray, prices: np.ndarray, budget: float) -> float:
    """Compute value regret ``max_{u in X} values.T @ u - values.T @ x``.

    This is the nonnegative value-space quantity used in experimental tables;
    it is equivalent to cost regret under ``cost = -values``.
    """
    values, prices, budget = _validate_problem(values, prices, budget)
    x = _validate_decision(x, prices, budget)
    _, diagnostics = solve_fk_lp(values, prices, budget, sense="max")
    return float(diagnostics.objective - values @ x)


def spop_score(cost: np.ndarray, predicted_cost: np.ndarray, prices: np.ndarray, budget: float) -> float:
    """Evaluate the SPO+ loss for one realized/predicted cost pair.

    With ``u_cost`` denoting a hindsight minimizer and
    ``direction = cost - 2 * predicted_cost``, the returned value is
    ``max_{u in X} direction.T @ u - direction.T @ u_cost``. Both optimizations
    use :func:`solve_fk_lp`, preserving the same deterministic vertex convention
    as the refinement implementation. This score is the calibration quantity
    entering the paper's *Finite-sample regret validity* result
    (``thm:spo-plus-validity``).
    """
    cost, prices, budget = _validate_problem(cost, prices, budget)
    predicted_cost = np.asarray(predicted_cost, dtype=float)
    if predicted_cost.shape != cost.shape or not np.all(np.isfinite(predicted_cost)):
        raise ValueError("predicted_cost must be finite and match cost")
    hindsight, _ = solve_fk_lp(cost, prices, budget, sense="min")
    direction = cost - 2.0 * predicted_cost
    _, diagnostics = solve_fk_lp(direction, prices, budget, sense="max")
    return float(diagnostics.objective - direction @ hindsight)
