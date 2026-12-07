"""Run the main held-out decision-performance comparison.

The fixed ``n_items=20`` configuration and ``GLOBAL_SEED`` generate disjoint
training, calibration, and test populations.  Polynomial kernel ridge predicts
item values; four independent nonconformity-score families produce
split-conformal thresholds: SPO+, Residual-L2, contextual Box, and local
KNN-Ellipsoid.  Each held-out context then compares nominal predict-then-optimize
against pure and continuous SPO+ regret refinement and three Cost-RO baselines.

Raw rows retain realized regret, SPO+ certificates and active-piece screening
evidence, robust Cost-RO objectives, decision changes, runtimes, solver gaps,
and independent feasibility residuals.  Active-piece search is capped at 100
for the main run and records whether truncation occurred; a separate cap-audit
runner verifies the affected contexts against their full active sets.

The formal run requires the separately prepared polynomial-KRR selection record
and content-signed three-split prediction cache.  Progress may also be mirrored
to a checkpoint log, but the formal result CSV is published only after the
complete six-method population passes strict cross-row validation and an atomic
file replacement.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from codes.config import (
    GLOBAL_SEED,
    MAIN_CONFIG,
    METHOD_NAMES,
    PERFORMANCE_OUTPUT_ROOT,
    ExperimentConfig,
)
from codes.experiment_common import conformal_threshold, decision_changed
from codes.fk_cost_ro_gurobi import (
    CostROResult,
    solve_contextual_box_cost_ro,
    solve_knn_ellipsoid_cost_ro,
    solve_residual_l2_cost_ro,
)
from codes.fk_predictors import (
    BoxScaleModel,
    FittedKNNStatistics,
    KNNStatistics,
    Predictor,
    fit_box_scale_model,
    fit_predictor,
    knn_mahalanobis_score,
)
from codes.fk_scores import batched_spop_scores
from codes.fk_spop_gurobi import SPORefinementResult, solve_spop_refinements
from codes.fractional_knapsack import (
    FractionalKnapsackSplit,
    decision_feasibility_residual,
    generate_splits,
    solve_fk_lp,
)
from codes.main_prediction_evidence import load_formal_prediction_evidence


FORMAL_CONFIG = MAIN_CONFIG
FORMAL_OUTPUT = PERFORMANCE_OUTPUT_ROOT / "raw" / "performance.csv"
ACTIVE_PIECE_CAP = 100
MASTER_CUT_BATCH = None
RAW_COLUMNS = (
    "section", "seed", "alpha", "test_index", "sample_id", "n_items", "predictor", "method",
    "eta", "nominal_regret", "realized_regret", "certificate", "gamma", "margin_bound",
    "margin_skip", "active_piece_count", "active_piece_cap", "active_search_truncated",
    "num_search_vertices", "num_master_iterations",
    "num_cuts", "solver_status", "solver_gap", "max_feasibility_residual", "decision_change",
    "nominal_certificate", "pure_or_continuous", "certificate_scope",
    "decision_feasibility_residual", "decision_distance", "method_runtime", "knn_k",
    "covariance_min_eigenvalue", "covariance_jitter", "robust_worst_case_cost",
)
TEXT_COLUMNS = {
    "section", "predictor", "method", "solver_status", "pure_or_continuous", "certificate_scope",
}
BOOLEAN_COLUMNS = {"margin_skip", "decision_change", "active_search_truncated"}
CONDITIONAL_COLUMNS = {
    "eta", "certificate", "nominal_certificate", "gamma", "margin_bound", "knn_k",
    "covariance_min_eigenvalue", "covariance_jitter", "robust_worst_case_cost",
}


@dataclass(frozen=True)
class PreparedPerformance:
    """Fitted training state and calibrated evidence for the main comparison.

    The bundle holds the fixed data splits, cached or newly fitted predictions,
    training-fitted Box and KNN uncertainty models, four calibration-score
    arrays and thresholds, plus stage-level calibration runtimes.  Test
    decisions consume this state without refitting or recalibrating.
    """

    train: FractionalKnapsackSplit
    calibration: FractionalKnapsackSplit
    test: FractionalKnapsackSplit
    predictor: Predictor | None
    box_scale_model: BoxScaleModel
    knn_cache: FittedKNNStatistics
    calibration_predictions: np.ndarray
    calibration_box_scales: np.ndarray
    test_predictions: np.ndarray
    scores: dict[str, np.ndarray]
    thresholds: dict[str, float]
    calibration_runtime: float
    stage_runtimes: dict[str, float]


def _failure_context(method: str, index: int, sample_id: int, error: Exception) -> RuntimeError:
    """Attach method and held-out population identifiers to a solver failure."""
    return RuntimeError(
        "section=performance, "
        f"method={method}, alpha=0.10, test_index={index}, sample_id={sample_id}: {error}"
    )


def calibrate_performance(
    config: ExperimentConfig = FORMAL_CONFIG, *, progress: bool = False,
    event_callback: Callable[[str], None] | None = None,
) -> PreparedPerformance:
    """Fit or load training state and calibrate four uncertainty constructions.

    The formal polynomial-KRR predictions must match the validated training-only
    selection record and signed cache; this runner never repeats model
    selection.  Non-formal configurations fit their requested predictor
    directly.  Absolute training residuals fit the contextual Box scale, and
    training contexts and costs fit the 100-neighbor covariance cache.  The
    disjoint calibration split then yields SPO+, Residual-L2, standardized Box,
    and KNN Mahalanobis scores.  Each family receives its own exact
    split-conformal threshold at ``alpha=0.10``.

    Stage runtimes and optional progress callbacks expose cache use and
    calibration cost without modifying the statistical procedure.
    """
    if config.alphas != (0.10,):
        raise ValueError("the performance experiment requires alpha=0.10 exactly")
    def emit(message: str) -> None:
        """Forward calibration progress to the console and optional callback."""
        if progress:
            print(message, flush=True)
        if event_callback is not None:
            event_callback(message)

    started = perf_counter()
    stages: dict[str, float] = {}
    emit("calibration stage=data_predictor start")
    stage_started = perf_counter()
    train, calibration, test = generate_splits(config, seed=GLOBAL_SEED)
    if config == FORMAL_CONFIG:
        predictor = None
        evidence = load_formal_prediction_evidence(config, train)
        train_predictions = evidence.train_predictions
        calibration_predictions = evidence.calibration_predictions
        test_predictions = evidence.test_predictions
        emit("calibration stage=data_predictor cache=validated")
    else:
        predictor = fit_predictor(config.predictor, train.Z, train.values)
        train_predictions = -predictor.predict(train.Z)
        calibration_predictions = -predictor.predict(calibration.Z)
        test_predictions = -predictor.predict(test.Z)
        emit("calibration stage=data_predictor cache=miss")
    stages["data_predictor"] = perf_counter() - stage_started
    emit(f"calibration stage=data_predictor end runtime={stages['data_predictor']:.6f}")

    emit("calibration stage=box_scale start")
    stage_started = perf_counter()
    box_scale_model = fit_box_scale_model(train.Z, np.abs(train.costs - train_predictions))
    calibration_box_scales = box_scale_model.predict(calibration.Z)
    stages["box_scale"] = perf_counter() - stage_started
    emit(f"calibration stage=box_scale end runtime={stages['box_scale']:.6f}")
    emit("calibration stage=knn_statistics start")
    stage_started = perf_counter()
    knn_cache = FittedKNNStatistics.fit(train.Z, train.costs, k=100)
    knn_statistics = knn_cache.query_many(calibration.Z)
    stages["knn_statistics"] = perf_counter() - stage_started
    emit(f"calibration stage=knn_statistics end runtime={stages['knn_statistics']:.6f}")

    emit("calibration stage=spop_scores start")
    stage_started = perf_counter()
    try:
        spop_score_values = batched_spop_scores(
            calibration.costs, calibration_predictions, calibration.prices,
            calibration.budgets, progress=progress,
        )
    except (RuntimeError, ValueError) as error:
        raise _failure_context("SPO+ calibration", -1, -1, error) from error
    stages["spop_scores"] = perf_counter() - stage_started
    emit(f"calibration stage=spop_scores end runtime={stages['spop_scores']:.6f}")

    emit("calibration stage=thresholds start")
    stage_started = perf_counter()
    residual_scores = np.linalg.norm(calibration.costs - calibration_predictions, axis=1)
    box_scores = np.max(
        np.abs(calibration.costs - calibration_predictions) / calibration_box_scales,
        axis=1,
    )
    knn_scores = np.array([
        knn_mahalanobis_score(calibration.costs[index], statistics)
        for index, statistics in enumerate(knn_statistics)
    ])
    scores = {
        "SPO+": np.asarray(spop_score_values, dtype=float),
        "Residual-L2": np.asarray(residual_scores, dtype=float),
        "Box": np.asarray(box_scores, dtype=float),
        "KNN-Ellipsoid": np.asarray(knn_scores, dtype=float),
    }
    if any(values.shape != (config.n_calibration,) for values in scores.values()):
        raise RuntimeError("calibration score arrays have inconsistent sizes")
    if any(not np.all(np.isfinite(values)) or np.any(values < 0.0) for values in scores.values()):
        raise RuntimeError("all calibration scores must be finite and nonnegative")
    thresholds = {
        name: conformal_threshold(values, config.alphas[0]) for name, values in scores.items()
    }
    if any(not np.isfinite(value) or value < 0.0 for value in thresholds.values()):
        raise RuntimeError("all performance thresholds must be finite and nonnegative")
    stages["thresholds"] = perf_counter() - stage_started
    emit(f"calibration stage=thresholds end runtime={stages['thresholds']:.6f}")
    return PreparedPerformance(
        train, calibration, test, predictor, box_scale_model, knn_cache,
        calibration_predictions, calibration_box_scales, test_predictions,
        scores, thresholds, perf_counter() - started, stages,
    )


def _within(lhs: float, rhs: float) -> bool:
    """Compare scalar evidence using the reporting tolerance."""
    return bool(lhs <= rhs + 1e-6 * max(1.0, abs(rhs)))


def _distance(decision: np.ndarray, nominal: np.ndarray) -> float:
    """Return the infinity-norm distance from the nominal PTO decision."""
    return float(np.max(np.abs(np.asarray(decision) - np.asarray(nominal)), initial=0.0))


def _common_row(
    *, index: int, sample_id: int, n_items: int, predictor: str,
    nominal_regret: float,
) -> dict[str, object]:
    """Create fields shared by all six methods for one held-out context."""
    return {
        "section": "performance", "seed": GLOBAL_SEED, "alpha": 0.10,
        "test_index": index, "sample_id": sample_id, "n_items": n_items,
        "predictor": predictor, "nominal_regret": nominal_regret,
    }


def _non_spop_fields() -> dict[str, object]:
    """Return the explicit not-applicable geometry fields for non-SPO+ rows."""
    return {
        "gamma": np.nan, "margin_bound": np.nan, "margin_skip": False,
        "active_piece_count": 0, "active_piece_cap": 0,
        "active_search_truncated": False, "num_search_vertices": 0,
    }


def _non_knn_fields() -> dict[str, object]:
    """Return the explicit not-applicable covariance fields for non-KNN rows."""
    return {
        "knn_k": np.nan, "covariance_min_eigenvalue": np.nan,
        "covariance_jitter": np.nan,
    }


def _nominal_row(
    common: dict[str, object], decision: np.ndarray, regret: float,
    diagnostics: object, prices: np.ndarray, budget: float, runtime: float,
) -> dict[str, object]:
    """Build the nominal PTO row with independent feasibility evidence."""
    residual = decision_feasibility_residual(decision, prices, budget)
    return {
        **common, "method": "Nominal PTO", "eta": np.nan,
        "realized_regret": regret, "certificate": np.nan,
        **_non_spop_fields(), "num_master_iterations": 0, "num_cuts": 0,
        "solver_status": diagnostics.status, "solver_gap": diagnostics.gap,
        "max_feasibility_residual": max(float(diagnostics.feasibility_residual), residual),
        "decision_change": False, "nominal_certificate": np.nan,
        "pure_or_continuous": "nominal", "certificate_scope": "none",
        "decision_feasibility_residual": residual, "decision_distance": 0.0,
        "method_runtime": runtime, **_non_knn_fields(),
        "robust_worst_case_cost": np.nan,
    }


def _spop_rows(
    common: dict[str, object], result: SPORefinementResult, eta: float,
    true_cost: np.ndarray, hindsight_objective: float, prices: np.ndarray,
    budget: float, runtime: float, search_count: int,
) -> list[dict[str, object]]:
    """Build paired pure and continuous SPO+ refinement rows.

    Both rows share the threshold, screened active set, local margin, search
    count, and paired runtime.  Domain-specific decisions retain their own
    realized regret, certificate, master iterations, cuts, gap, residual, and
    distance from nominal.  The certificate scope records any active-set cap.
    """
    rows = []
    for method, solution, kind in (
        ("SPO+ Pure RR", result.pure, "pure"),
        ("SPO+ Continuous RR", result.continuous, "continuous"),
    ):
        residual = decision_feasibility_residual(
            solution.decision, prices, budget
        )
        distance = _distance(solution.decision, result.nominal_decision)
        rows.append({
            **common, "method": method, "eta": eta,
            "realized_regret": max(0.0, float(true_cost @ solution.decision - hindsight_objective)),
            "certificate": solution.certificate, "gamma": result.gamma,
            "margin_bound": result.margin_bound, "margin_skip": result.master_skipped,
            "active_piece_count": result.active_count, "active_piece_cap": ACTIVE_PIECE_CAP,
            "active_search_truncated": result.active_search_truncated,
            "num_search_vertices": search_count,
            "num_master_iterations": solution.outer_iterations,
            "num_cuts": len(solution.generated_cuts), "solver_status": solution.status,
            "solver_gap": solution.relative_gap,
            "max_feasibility_residual": max(solution.feasibility_residual, residual),
            "decision_change": decision_changed(solution.decision, result.nominal_decision),
            "nominal_certificate": result.nominal_certificate,
            "pure_or_continuous": kind,
            "certificate_scope": (
                "SPO+ capped active set" if result.active_search_truncated else "SPO+"
            ),
            "decision_feasibility_residual": residual, "decision_distance": distance,
            "method_runtime": runtime, **_non_knn_fields(),
            "robust_worst_case_cost": np.nan,
        })
    return rows


def _cost_ro_row(
    common: dict[str, object], *, method: str, eta: float,
    result: CostROResult, true_cost: np.ndarray, hindsight_objective: float,
    nominal: np.ndarray, prices: np.ndarray, budget: float, runtime: float,
    knn_statistics: KNNStatistics | None = None,
) -> dict[str, object]:
    """Build one Cost-RO baseline row from its robust optimization result.

    Cost-RO methods report the robust worst-case cost rather than an SPO+
    regret certificate.  Realized regret and feasibility are still recomputed
    against the held-out cost and fractional-knapsack constraints, and KNN
    covariance diagnostics are included only for the ellipsoidal baseline.
    """
    residual = decision_feasibility_residual(
        result.decision, prices, budget
    )
    distance = _distance(result.decision, nominal)
    knn_fields = _non_knn_fields() if knn_statistics is None else {
        "knn_k": knn_statistics.k,
        "covariance_min_eigenvalue": knn_statistics.min_eigenvalue,
        "covariance_jitter": knn_statistics.jitter,
    }
    return {
        **common, "method": method, "eta": eta,
        "realized_regret": max(0.0, float(true_cost @ result.decision - hindsight_objective)),
        "certificate": np.nan, **_non_spop_fields(),
        "num_master_iterations": 0,
        "num_cuts": 0, "solver_status": result.status,
        "solver_gap": result.gap,
        "max_feasibility_residual": max(result.feasibility_residual, residual),
        "decision_change": decision_changed(result.decision, nominal),
        "nominal_certificate": np.nan,
        "pure_or_continuous": "continuous", "certificate_scope": "none",
        "decision_feasibility_residual": residual, "decision_distance": distance,
        "method_runtime": runtime, **knn_fields,
        "robust_worst_case_cost": result.robust_worst_case_cost,
    }


def validate_performance_frame(
    frame: pd.DataFrame, *, expected_n_test: int, expected_n_items: int,
    expected_sample_ids: tuple[int, ...] | None = None,
    expected_predictor: str | None = None,
) -> pd.DataFrame:
    """Validate the complete six-method held-out performance population.

    Required checks cover schema, unique test-method keys, expected seed and
    sample IDs, conditional missingness by method, numeric finiteness, solver
    gaps and residuals, decision-change consistency, SPO+ active-piece cap
    evidence, the pure/continuous certificate hierarchy and margin-skip rule,
    Cost-RO status, and KNN covariance regularization.

    Within every test context, all six methods must share the same underlying
    population identifiers and nominal regret.  Only a canonically ordered copy
    is returned for artifact generation.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("performance results must be a pandas DataFrame")
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"performance results are missing columns: {missing}")
    result = frame.loc[:, RAW_COLUMNS].copy()
    if result.duplicated(["test_index", "method"]).any():
        raise ValueError("performance result keys must be unique")
    expected_rows = expected_n_test * len(METHOD_NAMES)
    if len(result) != expected_rows:
        raise ValueError("performance population row count is incomplete")
    if set(result["method"]) != set(METHOD_NAMES):
        raise ValueError("performance methods do not match the prescribed names")
    if set(result["test_index"].astype(int)) != set(range(expected_n_test)):
        raise ValueError("performance test-index coverage is incomplete")
    if set(result["section"]) != {"performance"} or result["predictor"].nunique() != 1:
        raise ValueError("performance section or predictor tag is inconsistent")
    if expected_predictor is not None and set(result["predictor"]) != {expected_predictor}:
        raise ValueError("performance predictor does not match the expected configuration")
    if set(result["seed"].astype(int)) != {GLOBAL_SEED} or set(result["n_items"].astype(int)) != {expected_n_items}:
        raise ValueError("performance seed or item dimension is inconsistent")
    if not np.allclose(result["alpha"].to_numpy(dtype=float), 0.10, rtol=0.0, atol=1e-12):
        raise ValueError("performance alpha must equal 0.10")
    for column in BOOLEAN_COLUMNS:
        if not is_bool_dtype(result[column]):
            raise ValueError(f"{column} must contain stable boolean values")

    nominal_mask = result["method"] == "Nominal PTO"
    spop_mask = result["method"].str.startswith("SPO+")
    cost_ro_mask = result["method"].str.endswith("Cost-RO")
    knn_mask = result["method"] == "KNN-Ellipsoid Cost-RO"
    if result.loc[nominal_mask, ["eta", "certificate", "nominal_certificate"]].notna().any().any():
        raise ValueError("nominal conditional missingness mask is violated")
    if result.loc[~nominal_mask, "eta"].isna().any():
        raise ValueError("robust conditional missingness mask is violated")
    if result.loc[spop_mask, ["certificate", "nominal_certificate"]].isna().any().any() or result.loc[~spop_mask, ["certificate", "nominal_certificate"]].notna().any().any():
        raise ValueError("certificate conditional missingness mask is violated")
    if result.loc[cost_ro_mask, "robust_worst_case_cost"].isna().any() or result.loc[~cost_ro_mask, "robust_worst_case_cost"].notna().any():
        raise ValueError("Cost-RO objective missingness mask is violated")
    if result.loc[spop_mask, ["gamma", "margin_bound"]].isna().any().any() or result.loc[~spop_mask, ["gamma", "margin_bound"]].notna().any().any():
        raise ValueError("SPO+ conditional missingness mask is violated")
    knn_columns = ["knn_k", "covariance_min_eigenvalue", "covariance_jitter"]
    if result.loc[knn_mask, knn_columns].isna().any().any() or result.loc[~knn_mask, knn_columns].notna().any().any():
        raise ValueError("KNN conditional missingness mask is violated")
    required_numeric = [
        column for column in RAW_COLUMNS
        if column not in TEXT_COLUMNS | BOOLEAN_COLUMNS | CONDITIONAL_COLUMNS
    ]
    numeric = result.loc[:, required_numeric].apply(pd.to_numeric, errors="coerce")
    robust_conditional = result.loc[~nominal_mask, ["eta"]].apply(pd.to_numeric, errors="coerce")
    certificate_conditional = result.loc[spop_mask, ["certificate", "nominal_certificate"]].apply(pd.to_numeric, errors="coerce")
    cost_ro_conditional = result.loc[cost_ro_mask, ["robust_worst_case_cost"]].apply(pd.to_numeric, errors="coerce")
    spop_conditional = result.loc[spop_mask, ["gamma", "margin_bound"]].apply(pd.to_numeric, errors="coerce")
    knn_conditional = result.loc[knn_mask, knn_columns].apply(pd.to_numeric, errors="coerce")
    if not all(np.isfinite(values.to_numpy(dtype=float)).all() for values in (numeric, robust_conditional, certificate_conditional, cost_ro_conditional, spop_conditional, knn_conditional)):
        raise ValueError("all applicable performance numeric evidence must be finite")
    nonnegative = [
        "nominal_regret", "realized_regret", "active_piece_count", "num_search_vertices",
        "num_master_iterations", "num_cuts", "solver_gap", "max_feasibility_residual",
        "decision_feasibility_residual", "decision_distance", "method_runtime",
    ]
    if (numeric[nonnegative] < 0.0).any().any():
        raise ValueError("performance numeric evidence must be nonnegative")
    if (robust_conditional < 0.0).any().any() or (certificate_conditional < 0.0).any().any() or (spop_conditional < 0.0).any().any():
        raise ValueError("performance thresholds and certificates must be nonnegative")
    for column in (
        "seed", "test_index", "sample_id", "n_items", "active_piece_count",
        "active_piece_cap", "num_search_vertices", "num_master_iterations", "num_cuts",
    ):
        if not np.equal(numeric[column], np.round(numeric[column])).all():
            raise ValueError(f"{column} must contain integer evidence")
    if not result["solver_status"].isin(("OPTIMAL", "MARGIN_SKIP")).all():
        raise ValueError("performance contains an unaccepted solver status")
    if (result["solver_gap"] > 1e-6).any():
        raise ValueError("performance contains a solver gap above tolerance")
    if (result[["max_feasibility_residual", "decision_feasibility_residual"]] > 1e-6).any().any():
        raise ValueError("performance contains a residual above tolerance")
    changed = result["decision_distance"].to_numpy(dtype=float) > 1e-6
    if not np.array_equal(changed, result["decision_change"].to_numpy(dtype=bool)):
        raise ValueError("decision_change disagrees with decision_distance")

    if (
        result.loc[~spop_mask, ["margin_skip", "active_search_truncated"]].any().any()
        or (
            result.loc[
                ~spop_mask,
                ["active_piece_count", "active_piece_cap", "num_search_vertices"],
            ]
            != 0
        ).any().any()
    ):
        raise ValueError("non-SPO rows contain SPO geometry evidence")
    nominal_zero = [
        "decision_distance", "num_master_iterations", "num_cuts",
        "active_piece_count", "active_piece_cap", "num_search_vertices",
    ]
    if (result.loc[nominal_mask, nominal_zero] != 0).any().any() or result.loc[nominal_mask, "decision_change"].any():
        raise ValueError("nominal rows contain nonzero solve or decision evidence")
    if (result.loc[cost_ro_mask, ["num_master_iterations", "num_cuts"]] != 0).any().any():
        raise ValueError("Cost-RO rows must record a direct primary solve")
    if not (result.loc[cost_ro_mask, "solver_status"] == "OPTIMAL").all():
        raise ValueError("Cost-RO rows require OPTIMAL status")
    expected_kind = result["method"].map({
        "Nominal PTO": "nominal", "SPO+ Pure RR": "pure",
        "SPO+ Continuous RR": "continuous",
        "Conformal Residual-L2 Cost-RO": "continuous",
        "Conformal Box Cost-RO": "continuous",
        "KNN-Ellipsoid Cost-RO": "continuous",
    })
    expected_scope = result["method"].map({
        "Nominal PTO": "none", "SPO+ Pure RR": "SPO+",
        "SPO+ Continuous RR": "SPO+",
        "Conformal Residual-L2 Cost-RO": "none",
        "Conformal Box Cost-RO": "none",
        "KNN-Ellipsoid Cost-RO": "none",
    })
    expected_scope.loc[
        spop_mask & result["active_search_truncated"]
    ] = "SPO+ capped active set"
    if not (result["pure_or_continuous"] == expected_kind).all() or not (result["certificate_scope"] == expected_scope).all():
        raise ValueError("method domain or certificate scope is inconsistent")

    for _, group in result.groupby("test_index", sort=False):
        if len(group) != len(METHOD_NAMES) or set(group["method"]) != set(METHOD_NAMES):
            raise ValueError("every context must contain exactly all six methods")
        for column in ("sample_id", "seed", "alpha", "n_items", "predictor", "nominal_regret"):
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"context rows disagree on {column}")
        pair = group[group["method"].str.startswith("SPO+")]
        for column in (
            "eta", "gamma", "margin_bound", "margin_skip", "active_piece_count",
            "active_piece_cap", "active_search_truncated", "num_search_vertices",
            "nominal_certificate", "method_runtime",
        ):
            if pair[column].nunique(dropna=False) != 1:
                raise ValueError(f"paired SPO+ rows disagree on {column}")
        pure = pair[pair["method"] == "SPO+ Pure RR"].iloc[0]
        continuous = pair[pair["method"] == "SPO+ Continuous RR"].iloc[0]
        cap = int(pure["active_piece_cap"])
        active_count = int(pure["active_piece_count"])
        truncated = bool(pure["active_search_truncated"])
        if cap != ACTIVE_PIECE_CAP or active_count > cap:
            raise ValueError("SPO+ active-piece cap evidence is inconsistent")
        if truncated and active_count != cap:
            raise ValueError("SPO+ active-search truncation evidence is inconsistent")
        chain = (
            (float(continuous["certificate"]), float(pure["certificate"])),
            (float(pure["certificate"]), float(pure["nominal_certificate"])),
            (float(pure["nominal_certificate"]), float(pure["margin_bound"])),
        )
        if any(not _within(lower, upper) for lower, upper in chain):
            raise ValueError("SPO+ certificate hierarchy is violated")
        skip_expected = _within(float(pure["eta"]), 2.0 * float(pure["gamma"]))
        if bool(pure["margin_skip"]) != skip_expected:
            raise ValueError("SPO+ margin-skip evidence is inconsistent")
        if skip_expected:
            if not (pair["solver_status"] == "MARGIN_SKIP").all():
                raise ValueError("margin-skipped SPO+ rows require MARGIN_SKIP status")
            zero = ["certificate", "nominal_certificate", "num_master_iterations", "num_cuts", "decision_distance"]
            if (pair[zero].abs() > 1e-10).any().any() or pair["decision_change"].any():
                raise ValueError("margin-skipped SPO+ rows must retain the nominal decision")
        elif not (pair["solver_status"] == "OPTIMAL").all():
            raise ValueError("non-skipped SPO+ rows require OPTIMAL status")
    knn = result.loc[knn_mask].copy()
    if not np.allclose(knn["knn_k"].to_numpy(dtype=float), 100.0):
        raise ValueError("KNN rows must use k=100")
    pre = knn["covariance_min_eigenvalue"].to_numpy(dtype=float)
    jitter = knn["covariance_jitter"].to_numpy(dtype=float)
    if np.any(pre + jitter <= 0.0):
        raise ValueError("KNN covariance remains nonpositive after jitter")
    if np.any((pre >= 1e-10) & (jitter != 0.0)) or np.any((pre < 1e-10) & (jitter <= 0.0)):
        raise ValueError("KNN covariance jitter branch is inconsistent")

    sample_map = result.drop_duplicates("test_index").sort_values("test_index")["sample_id"].astype(int)
    if sample_map.nunique() != expected_n_test:
        raise ValueError("sample IDs must uniquely identify test contexts")
    if expected_sample_ids is not None and tuple(sample_map) != tuple(expected_sample_ids):
        raise ValueError("sample IDs do not match the expected test split")
    order = {method: position for position, method in enumerate(METHOD_NAMES)}
    result["_method_order"] = result["method"].map(order)
    return result.sort_values(["test_index", "_method_order"], kind="mergesort").drop(columns="_method_order").reset_index(drop=True)


def write_performance_frame(
    frame: pd.DataFrame, output_path: Path, *, expected_n_test: int,
    expected_n_items: int, expected_sample_ids: tuple[int, ...] | None = None,
    expected_predictor: str | None = None,
) -> pd.DataFrame:
    """Validate a complete performance frame and atomically publish its CSV."""
    validated = validate_performance_frame(
        frame, expected_n_test=expected_n_test, expected_n_items=expected_n_items,
        expected_sample_ids=expected_sample_ids, expected_predictor=expected_predictor,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    validated.to_csv(temporary, index=False)
    os.replace(temporary, output)
    return validated


def run_performance(
    *, output_path: Path = FORMAL_OUTPUT, config: ExperimentConfig = FORMAL_CONFIG,
    limit: int | None = None, progress: bool = False,
    checkpoint_log: Path | None = None,
) -> pd.DataFrame:
    """Execute the deterministic six-method comparison on the held-out split.

    After shared training and calibration, each test context obtains a nominal
    PTO decision and a true-cost hindsight optimum.  The runner then solves the
    paired pure/continuous SPO+ refinements with active-piece screening, followed
    by Residual-L2, contextual Box, and KNN-Ellipsoid Cost-RO decisions.  Every
    row records method-specific runtime and independent numerical evidence.

    ``limit`` is restricted to non-formal output paths for smoke tests.  The
    optional checkpoint log is an append-only progress trace, not a source for
    result resumption.  The output CSV is written only after all requested
    contexts pass :func:`validate_performance_frame`.
    """
    output = Path(output_path)
    formal_target = FORMAL_OUTPUT.resolve()
    if limit is not None and output.resolve() == formal_target:
        raise ValueError("a limited run requires a non-formal output path")
    if config != FORMAL_CONFIG and output.resolve() == formal_target:
        raise ValueError("a non-formal configuration requires a non-formal output path")
    if limit is not None and (not isinstance(limit, int) or limit <= 0 or limit > config.n_test):
        raise ValueError("limit must be a positive test-prefix length")
    checkpoint = None if checkpoint_log is None else Path(checkpoint_log)
    if checkpoint is not None:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text("", encoding="utf-8")

    def append_checkpoint(message: str) -> None:
        """Append and flush one progress record when checkpoint logging is enabled."""
        if checkpoint is not None:
            with checkpoint.open("a", encoding="utf-8") as stream:
                stream.write(message + "\n")
                stream.flush()

    def emit(message: str) -> None:
        """Mirror context progress to the console and checkpoint trace."""
        if progress:
            print(message, flush=True)
        append_checkpoint(message)

    n_test = config.n_test if limit is None else limit
    prepared = calibrate_performance(
        config, progress=progress,
        event_callback=(None if checkpoint is None else append_checkpoint),
    )
    test = prepared.test
    rows: list[dict[str, object]] = []
    overheads: list[dict[str, float | int | bool]] = []

    for index in range(n_test):
        context_started = perf_counter()
        sample_id = int(test.sample_ids[index])
        true_cost = test.costs[index]
        predicted = prepared.test_predictions[index]
        prices = test.prices[index]
        budget = float(test.budgets[index])
        try:
            emit(f"test_index={index} stage=Nominal PTO start")
            nominal_started = perf_counter()
            nominal, nominal_diagnostics = solve_fk_lp(predicted, prices, budget, sense="min")
            nominal_runtime = perf_counter() - nominal_started
            emit(
                f"test_index={index} stage=Nominal PTO end runtime={nominal_runtime:.6f} "
                f"iterations=0 cuts=0 gap={nominal_diagnostics.gap:.3g} "
                f"residual={nominal_diagnostics.feasibility_residual:.3g}"
            )
        except (RuntimeError, ValueError) as error:
            raise _failure_context("Nominal PTO", index, sample_id, error) from error
        try:
            emit(f"test_index={index} stage=Hindsight audit start")
            hindsight_started = perf_counter()
            _, hindsight_diagnostics = solve_fk_lp(true_cost, prices, budget, sense="min")
            hindsight_runtime = perf_counter() - hindsight_started
            emit(
                f"test_index={index} stage=Hindsight audit end runtime={hindsight_runtime:.6f} "
                f"iterations=0 cuts=0 gap={hindsight_diagnostics.gap:.3g} "
                f"residual={hindsight_diagnostics.feasibility_residual:.3g}"
            )
        except (RuntimeError, ValueError) as error:
            raise _failure_context("Hindsight audit", index, sample_id, error) from error
        hindsight_objective = float(hindsight_diagnostics.objective)
        nominal_regret = max(0.0, float(true_cost @ nominal - hindsight_objective))
        common = _common_row(
            index=index, sample_id=sample_id, n_items=config.n_items,
            predictor=config.predictor,
            nominal_regret=nominal_regret,
        )
        rows.append(_nominal_row(
            common, nominal, nominal_regret, nominal_diagnostics, prices, budget, nominal_runtime
        ))

        eta_spop = prepared.thresholds["SPO+"]
        try:
            emit(f"test_index={index} stage=SPO+ paired start")
            spop_started = perf_counter()
            spop_result = solve_spop_refinements(
                predicted,
                eta_spop,
                prices,
                budget,
                max_active_pieces=ACTIVE_PIECE_CAP,
                max_cuts_per_iteration=MASTER_CUT_BATCH,
            )
            spop_runtime = perf_counter() - spop_started
            emit(
                f"test_index={index} stage=SPO+ paired end runtime={spop_runtime:.6f} "
                f"iterations={spop_result.pure_iterations}/{spop_result.continuous_iterations} "
                f"cuts={len(spop_result.pure_generated_cuts)}/{len(spop_result.continuous_generated_cuts)} "
                f"gap={max(spop_result.pure.relative_gap, spop_result.continuous.relative_gap):.3g} "
                f"residual={max(spop_result.pure.feasibility_residual, spop_result.continuous.feasibility_residual):.3g}"
            )
            if not (
                _within(spop_result.continuous_certificate, spop_result.pure_certificate)
                and _within(spop_result.pure_certificate, spop_result.nominal_certificate)
            ):
                raise RuntimeError("SPO+ certificate hierarchy failed")
        except (RuntimeError, ValueError) as error:
            raise _failure_context("SPO+ paired refinement", index, sample_id, error) from error
        rows.extend(_spop_rows(
            common, spop_result, eta_spop, true_cost, hindsight_objective, prices,
            budget, spop_runtime, spop_result.num_search_vertices,
        ))

        cost_ro_runtimes: dict[str, float] = {}
        eta_l2 = prepared.thresholds["Residual-L2"]
        try:
            emit(f"test_index={index} stage=Conformal Residual-L2 Cost-RO start")
            started = perf_counter()
            l2_result = solve_residual_l2_cost_ro(
                predicted, eta_l2, prices, budget,
            )
            cost_ro_runtimes["Conformal Residual-L2 Cost-RO"] = perf_counter() - started
            emit(
                f"test_index={index} stage=Conformal Residual-L2 Cost-RO end "
                f"runtime={cost_ro_runtimes['Conformal Residual-L2 Cost-RO']:.6f} "
                f"gap={l2_result.gap:.3g} residual={l2_result.feasibility_residual:.3g}"
            )
        except (RuntimeError, ValueError) as error:
            raise _failure_context("Conformal Residual-L2 Cost-RO", index, sample_id, error) from error
        rows.append(_cost_ro_row(
            common, method="Conformal Residual-L2 Cost-RO", eta=eta_l2,
            result=l2_result, true_cost=true_cost, hindsight_objective=hindsight_objective,
            nominal=nominal, prices=prices, budget=budget,
            runtime=cost_ro_runtimes["Conformal Residual-L2 Cost-RO"],
        ))

        eta_box = prepared.thresholds["Box"]
        try:
            emit(f"test_index={index} stage=Conformal Box Cost-RO start")
            started = perf_counter()
            box_scale = prepared.box_scale_model.predict(test.Z[index : index + 1])[0]
            box_result = solve_contextual_box_cost_ro(
                predicted, box_scale, eta_box, prices, budget,
            )
            cost_ro_runtimes["Conformal Box Cost-RO"] = perf_counter() - started
            emit(
                f"test_index={index} stage=Conformal Box Cost-RO end "
                f"runtime={cost_ro_runtimes['Conformal Box Cost-RO']:.6f} "
                f"gap={box_result.gap:.3g} residual={box_result.feasibility_residual:.3g}"
            )
        except (RuntimeError, ValueError) as error:
            raise _failure_context("Conformal Box Cost-RO", index, sample_id, error) from error
        rows.append(_cost_ro_row(
            common, method="Conformal Box Cost-RO", eta=eta_box,
            result=box_result, true_cost=true_cost, hindsight_objective=hindsight_objective,
            nominal=nominal, prices=prices, budget=budget,
            runtime=cost_ro_runtimes["Conformal Box Cost-RO"],
        ))

        eta_knn = prepared.thresholds["KNN-Ellipsoid"]
        try:
            emit(f"test_index={index} stage=KNN-Ellipsoid Cost-RO start")
            started = perf_counter()
            knn_statistics = prepared.knn_cache.query(test.Z[index])
            knn_result = solve_knn_ellipsoid_cost_ro(
                knn_statistics.mean, knn_statistics.covariance, eta_knn,
                prices, budget,
            )
            cost_ro_runtimes["KNN-Ellipsoid Cost-RO"] = perf_counter() - started
            emit(
                f"test_index={index} stage=KNN-Ellipsoid Cost-RO end "
                f"runtime={cost_ro_runtimes['KNN-Ellipsoid Cost-RO']:.6f} "
                f"gap={knn_result.gap:.3g} residual={knn_result.feasibility_residual:.3g}"
            )
        except (RuntimeError, ValueError) as error:
            raise _failure_context("KNN-Ellipsoid Cost-RO", index, sample_id, error) from error
        rows.append(_cost_ro_row(
            common, method="KNN-Ellipsoid Cost-RO", eta=eta_knn,
            result=knn_result, true_cost=true_cost, hindsight_objective=hindsight_objective,
            nominal=nominal, prices=prices, budget=budget,
            runtime=cost_ro_runtimes["KNN-Ellipsoid Cost-RO"], knn_statistics=knn_statistics,
        ))
        context_runtime = perf_counter() - context_started
        overheads.append({
            "test_index": index, "hindsight_runtime": hindsight_runtime,
            "audit_runtime": 0.0, "nominal_runtime": nominal_runtime,
            "spop_paired_runtime": spop_runtime,
            "l2_runtime": cost_ro_runtimes["Conformal Residual-L2 Cost-RO"],
            "box_runtime": cost_ro_runtimes["Conformal Box Cost-RO"],
            "knn_runtime": cost_ro_runtimes["KNN-Ellipsoid Cost-RO"],
            "context_runtime": context_runtime, "margin_skip": spop_result.master_skipped,
        })
        if (progress or checkpoint is not None) and ((index + 1) % 10 == 0 or index + 1 == n_test):
            emit(f"completed {index + 1}/{n_test} performance contexts")

    expected_ids = tuple(int(value) for value in test.sample_ids[:n_test])
    validated = write_performance_frame(
        pd.DataFrame(rows), output, expected_n_test=n_test,
        expected_n_items=config.n_items, expected_sample_ids=expected_ids,
        expected_predictor=config.predictor,
    )
    validated.attrs["calibration_runtime"] = prepared.calibration_runtime
    validated.attrs["thresholds"] = prepared.thresholds
    validated.attrs["calibration_stage_runtimes"] = prepared.stage_runtimes
    validated.attrs["context_overheads"] = overheads
    emit(f"run complete rows={len(validated)}")
    return validated


def _parser() -> argparse.ArgumentParser:
    """Build CLI controls for output, smoke-test limits, and progress logging."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FORMAL_OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--checkpoint-log", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the formal configuration and print calibration and timing evidence."""
    arguments = _parser().parse_args(argv)
    frame = run_performance(
        output_path=arguments.output, config=FORMAL_CONFIG,
        limit=arguments.limit, progress=True,
        checkpoint_log=arguments.checkpoint_log,
    )
    print(f"calibration_runtime={frame.attrs['calibration_runtime']:.6f}")
    for name, value in frame.attrs["thresholds"].items():
        print(f"threshold[{name}]={value:.15g}")
    if arguments.limit == 1:
        timing = frame.attrs["context_overheads"][0]
        for name, value in timing.items():
            print(f"context0[{name}]={value}")
        projected = frame.attrs["calibration_runtime"] + FORMAL_CONFIG.n_test * float(timing["context_runtime"])
        print(f"projected_500_context_seconds={projected:.6f}")
    print(f"saved {len(frame)} validated rows to {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
