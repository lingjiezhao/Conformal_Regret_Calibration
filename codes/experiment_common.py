"""Shared statistical definitions used by all reported experiment runners.

Keeping split-conformal quantiles, tail-risk summaries, and decision-change
tests in one module prevents subtly different conventions across tables.  The
functions validate dimensionality and finiteness before computing evidence, so
saved summaries cannot be produced from empty or non-finite arrays.
"""

from __future__ import annotations

import math

import numpy as np


def conformal_threshold(scores: np.ndarray, alpha: float) -> float:
    """Compute the finite-sample split-conformal threshold.

    For ``m`` calibration scores, this returns the order statistic at rank
    ``ceil((m + 1) * (1 - alpha))``.  The ``m + 1`` correction is the
    finite-sample convention used by every uncertainty set and SPO+ score
    calibration in the reproduction pipeline.  When the requested rank is
    ``m + 1``, the mathematically correct threshold is positive infinity.

    The score vector must be one-dimensional, nonempty, and finite, and
    ``alpha`` must be strictly between zero and one.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or scores.size == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("scores must be a nonempty finite vector")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between zero and one")
    rank = math.ceil((scores.size + 1) * (1.0 - alpha))
    if rank == scores.size + 1:
        return float("inf")
    if rank > scores.size + 1:
        raise ValueError("conformal rank is invalid")
    return float(np.sort(scores)[rank - 1])


def empirical_cvar(values: np.ndarray, level: float = 0.95) -> float:
    """Compute empirical upper-tail CVaR with fractional boundary weighting.

    Values are sorted and the largest ``(1 - level)`` fraction is averaged.
    If the desired tail mass is not an integer number of observations, the
    boundary observation contributes only the required fractional weight.
    This definition is used for the reported high-regret tail metric and avoids
    an implementation-dependent quantile interpolation convention.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("values must be a nonempty finite vector")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie strictly between zero and one")
    tail_mass = (1.0 - level) * values.size
    nearest_integer = round(tail_mass)
    if nearest_integer >= 1 and math.isclose(
        tail_mass, nearest_integer, rel_tol=0.0, abs_tol=1e-12
    ):
        tail_mass = float(nearest_integer)
    whole_observations = int(math.floor(tail_mass))
    fractional_observation = tail_mass - whole_observations
    ordered = np.sort(values)
    tail_sum = (
        float(np.sum(ordered[-whole_observations:]))
        if whole_observations
        else 0.0
    )
    if fractional_observation > 0.0:
        tail_sum += fractional_observation * float(ordered[-whole_observations - 1])
    return tail_sum / tail_mass


def quantile_grid() -> np.ndarray:
    """Return the 100-point grid used for empirical regret-quantile figures.

    The endpoints are the median and the 0.99 quantile, inclusive.  Centralizing
    the grid keeps independently rebuilt figure artifacts directly comparable.
    """
    return np.linspace(0.50, 0.99, 100)


def summary_metrics(regrets: np.ndarray) -> dict[str, float]:
    """Summarize a complete regret population at full numerical precision.

    The returned mapping contains the arithmetic mean, NumPy's empirical 0.95
    quantile, and the exactly weighted empirical CVaR at level 0.95.  Formatting
    and rounding are deliberately left to artifact builders so validation runs
    retain auditable numeric evidence.
    """
    regrets = np.asarray(regrets, dtype=float)
    if regrets.ndim != 1 or regrets.size == 0 or not np.all(np.isfinite(regrets)):
        raise ValueError("regrets must be a nonempty finite vector")
    return {"Mean": float(np.mean(regrets)), "Q95": float(np.quantile(regrets, 0.95)), "CVaR95": empirical_cvar(regrets, 0.95)}


def decision_changed(decision: np.ndarray, nominal: np.ndarray, tolerance: float = 1e-6) -> bool:
    """Report whether a robust decision differs materially from nominal PTO.

    Decisions are compared in the infinity norm.  A change is recorded only
    when at least one coordinate differs by more than ``tolerance``; matching
    shapes are required so broadcasting cannot create a spurious comparison.
    """
    decision = np.asarray(decision, dtype=float)
    nominal = np.asarray(nominal, dtype=float)
    if decision.shape != nominal.shape:
        raise ValueError("decisions must have matching shapes")
    return bool(np.max(np.abs(decision - nominal), initial=0.0) > tolerance)
