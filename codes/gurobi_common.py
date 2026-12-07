"""Shared Gurobi configuration and independent numerical acceptance checks.

Every optimization model in the submission artifact uses the same single-thread
solver policy and reports the same evidence fields. A solve is accepted only
after checking optimal status, a finite objective/certificate, an appropriate
relative-gap witness, and an independently recomputed physical feasibility
residual. Centralizing these conventions prevents nominal, refinement, and
baseline models from silently using different numerical standards.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gurobipy import GRB


# Public name retained for compatibility; the value is the artifact-wide
# relative tolerance for optimality evidence and normalized physical residuals.
ACCEPTANCE_TOLERANCE_FACTOR = 1e-6


@dataclass(frozen=True)
class GurobiDiagnostics:
    """Immutable evidence retained from one accepted Gurobi solve.

    ``objective`` is the solver objective for the accepted optimization stage,
    ``gap`` is zero for LP/SOCP models or the independently interpreted
    MIP/nonconvex relative gap, and ``physical_residual`` is supplied by the
    calling formulation after recomputing its original constraints.
    """

    status: str
    objective: float
    gap: float
    runtime: float
    physical_residual: float


def scale_aware_tolerance(lhs: float, rhs: float) -> float:
    """Return the common tolerance for comparing two finite scalars.

    The tolerance is ``1e-6 * max(1, abs(lhs), abs(rhs))``. Both inputs are
    required to be finite so a failed numerical computation cannot be hidden by
    a comparison involving ``NaN`` or infinity.
    """
    lhs_value = float(lhs)
    rhs_value = float(rhs)
    if not np.isfinite(lhs_value) or not np.isfinite(rhs_value):
        raise ValueError("scale-aware comparison inputs must be finite")
    return ACCEPTANCE_TOLERANCE_FACTOR * max(1.0, abs(lhs_value), abs(rhs_value))


def configure_model(model, nonconvex: bool = False) -> None:
    """Apply the deterministic solver policy used by all submitted experiments.

    Logging is disabled, one thread and seed 42 are fixed, and feasibility,
    optimality, and MIP-gap targets are made explicit. ``nonconvex=True`` also
    enables Gurobi's spatial solver for the bilinear baseline regret oracle.
    Formulation-specific parameters may be tightened after this call when an
    independent structural audit requires it.
    """
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.Seed = 42
    model.Params.MIPGap = 1e-6
    model.Params.FeasibilityTol = 1e-7
    model.Params.OptimalityTol = 1e-7
    if nonconvex:
        model.Params.NonConvex = 2


def require_optimal(
    model,
    *,
    certificate: float | None = None,
    physical_residual: float | None = None,
    physical_scale: float = 1.0,
) -> GurobiDiagnostics:
    """Validate a solver result and return normalized diagnostic evidence.

    Parameters
    ----------
    model:
        An already optimized Gurobi model.
    certificate:
        Optional independently recomputed objective/certificate. It is checked
        for finiteness while ``model.ObjVal`` remains the reported objective.
    physical_residual:
        Optional nonnegative violation recomputed in the original mathematical
        units by the caller.
    physical_scale:
        Finite scale used to normalize ``physical_residual`` against the common
        ``1e-6`` acceptance threshold.

    Notes
    -----
    MIPs use ``MIPGap``. Nonconvex continuous models instead reconstruct a
    relative gap from ``ObjVal`` and ``ObjBound``. Convex continuous models have
    gap zero after an optimal status. Any missing/nonfinite evidence or residual
    above tolerance raises ``RuntimeError`` rather than being reported as a
    successful experimental solve.
    """
    status = int(model.Status)
    if status != GRB.OPTIMAL:
        raise RuntimeError(f"Gurobi solve has non-optimal status {status}")

    objective = float(model.ObjVal)
    if not np.isfinite(objective):
        raise RuntimeError("Gurobi returned a nonfinite objective")
    certificate_value = objective if certificate is None else float(certificate)
    if not np.isfinite(certificate_value):
        raise RuntimeError("Gurobi solve has a nonfinite certificate")

    nonconvex = int(getattr(getattr(model, "Params", object()), "NonConvex", 0)) == 2
    is_mip = bool(getattr(model, "IsMIP", False))
    if is_mip:
        if not hasattr(model, "MIPGap"):
            raise RuntimeError("Gurobi MIP gap evidence is missing")
        try:
            gap = float(model.MIPGap)
        except (TypeError, ValueError) as error:
            raise RuntimeError("Gurobi MIP gap evidence must be finite") from error
    elif nonconvex:
        if not hasattr(model, "ObjBound"):
            raise RuntimeError("Gurobi nonconvex objective bound evidence is missing")
        try:
            bound = float(model.ObjBound)
        except (TypeError, ValueError) as error:
            raise RuntimeError("Gurobi nonconvex objective bound must be finite") from error
        if not np.isfinite(bound):
            raise RuntimeError("Gurobi nonconvex objective bound must be finite")
        if objective == 0.0:
            gap = 0.0 if bound == 0.0 else np.inf
        else:
            gap = abs(objective - bound) / abs(objective)
    else:
        gap = 0.0
    if not np.isfinite(gap) or gap < 0.0 or gap > ACCEPTANCE_TOLERANCE_FACTOR:
        raise RuntimeError(f"Gurobi relative gap {gap} exceeds 1e-6")

    scale = float(physical_scale)
    if not np.isfinite(scale):
        raise RuntimeError("physical feasibility scale must be finite")
    residual = 0.0 if physical_residual is None else float(physical_residual)
    if not np.isfinite(residual) or residual < 0.0:
        raise RuntimeError("physical feasibility residual must be finite and nonnegative")
    if residual > ACCEPTANCE_TOLERANCE_FACTOR * max(1.0, abs(scale)):
        raise RuntimeError("physical feasibility residual exceeds the acceptance tolerance")

    runtime = float(model.Runtime)
    if not np.isfinite(runtime) or runtime < 0.0:
        raise RuntimeError("Gurobi returned a nonfinite runtime")
    return GurobiDiagnostics("OPTIMAL", objective, gap, runtime, residual)
