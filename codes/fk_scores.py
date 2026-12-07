"""Shared score computations for the fractional-knapsack experiments."""

from __future__ import annotations

import gurobipy as gp
import numpy as np
from gurobipy import GRB

from codes.gurobi_common import configure_model, require_optimal


def batched_spop_scores(
    costs: np.ndarray,
    predictions: np.ndarray,
    prices: np.ndarray,
    budgets: np.ndarray,
    *,
    progress: bool = False,
) -> np.ndarray:
    """Evaluate exact SPO+ scores with one reusable LP model.

    Every observation first obtains a deterministically tie-broken hindsight
    optimizer, which is independently checked for box, budget, and primary
    objective feasibility. The same model is then reoptimized for the SPO+
    direction. Reusing model structure improves throughput without sharing
    solutions or score information across observations.
    """
    costs = np.asarray(costs, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    prices = np.asarray(prices, dtype=float)
    budgets = np.asarray(budgets, dtype=float)
    if (
        costs.ndim != 2
        or costs.shape != predictions.shape
        or costs.shape != prices.shape
        or budgets.shape != (costs.shape[0],)
        or costs.shape[0] == 0
        or not all(
            np.all(np.isfinite(value))
            for value in (costs, predictions, prices, budgets)
        )
        or np.any(prices <= 0.0)
        or np.any(budgets < 0.0)
    ):
        raise ValueError("batched SPO+ inputs must be finite aligned arrays")

    n_observations, n_items = costs.shape
    model = gp.Model("batched_spop_scores")
    configure_model(model)
    model.Params.Method = 1
    x = model.addMVar(n_items, lb=0.0, ub=1.0, name="x")
    budget_constraint = model.addConstr(
        prices[0] @ x <= float(budgets[0]),
        name="budget",
    )
    tie_weights = np.arange(n_items, 0, -1, dtype=float)
    scores = np.empty(n_observations, dtype=float)

    for index in range(n_observations):
        if index:
            for item in range(n_items):
                model.chgCoeff(
                    budget_constraint,
                    x[item],
                    float(prices[index, item]),
                )
            budget_constraint.RHS = float(budgets[index])

        cost = costs[index]
        model.setObjective(cost @ x, GRB.MINIMIZE)
        model.optimize()
        primary = require_optimal(model).objective
        primary_constraint = model.addConstr(
            cost @ x == primary,
            name=f"primary_{index}",
        )
        model.setObjective((prices[index] * tie_weights) @ x, GRB.MINIMIZE)
        model.optimize()
        require_optimal(model)
        hindsight = np.asarray(x.X, dtype=float)
        bound_residual = max(
            0.0,
            float(np.max(-hindsight)),
            float(np.max(hindsight - 1.0)),
            max(
                0.0,
                float(prices[index] @ hindsight - budgets[index]),
            )
            / max(1.0, abs(float(budgets[index]))),
        )
        primary_residual = abs(float(cost @ hindsight) - primary)
        if (
            bound_residual > 1e-6
            or primary_residual > 1e-7 * max(1.0, abs(primary))
        ):
            raise RuntimeError(
                "batched SPO+ hindsight solve failed independent validation"
            )

        model.remove(primary_constraint)
        model.update()
        direction = cost - 2.0 * predictions[index]
        model.setObjective(direction @ x, GRB.MAXIMIZE)
        model.optimize()
        maximum = require_optimal(model).objective
        score = maximum - float(direction @ hindsight)
        if score < -1e-8:
            raise RuntimeError(
                f"SPO+ calibration score is materially negative: {score}"
            )
        scores[index] = max(0.0, score)

        if progress and (
            (index + 1) % 100 == 0 or index + 1 == n_observations
        ):
            print(
                f"completed {index + 1}/{n_observations} SPO+ calibration scores",
                flush=True,
            )

    return scores
