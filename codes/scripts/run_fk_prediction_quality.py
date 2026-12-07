"""Measure how predictor quality propagates to SPO+ regret refinement.

Five value predictors share the same deterministic ``n_items=20``
train/calibration/test split.  Hyperparameters are selected exclusively through
training-fold cross-validation; each predictor's calibration predictions define
an independent SPO+ split-conformal threshold; and the held-out test split
records prediction RMSE, nominal regret, pure and continuous refined regret,
certificates, active-piece counts, and numerical solver evidence.

Each predictor is checkpointed independently and each newly completed test
context is written atomically, allowing interrupted expensive runs to resume at
the context boundary.  Active-piece screening is evaluated completely for
evidence but refinement uses at most 150 pieces and records any truncation.  The
Polynomial KRR path reuses compatible decision-performance results and reruns
only contexts whose earlier 100-piece cap must be expanded.

Aggregation requires a validated test-by-method grid for all five predictors,
writes the merged long-format CSV, and builds the predictor-quality manuscript
table.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from codes.config import (
    GLOBAL_SEED,
    MAIN_CONFIG,
    PERFORMANCE_OUTPUT_ROOT,
    PREDICTION_QUALITY_OUTPUT_ROOT,
)
from codes.experiment_common import (
    conformal_threshold,
    decision_changed,
)
from codes.fk_adjacency import search_active_vertices
from codes.fk_spop_gurobi import (
    SPORefinementResult,
    solve_spop_refinements,
)
from codes.fractional_knapsack import (
    FractionalKnapsackSplit,
    decision_feasibility_residual,
    generate_splits,
    solve_fk_lp,
)
from codes.prediction_quality_predictors import (
    PREDICTOR_NAMES,
    PredictionBundle,
    fit_or_load_predictions,
)
from codes.prediction_quality_reporting import (
    METHOD_ORDER,
    build_prediction_quality_table,
)
from codes.fk_scores import batched_spop_scores


REFINEMENT_CAP = 150
OUTPUT_ROOT = PREDICTION_QUALITY_OUTPUT_ROOT
RAW_ROOT = OUTPUT_ROOT / "raw"
BY_PREDICTOR_ROOT = RAW_ROOT / "by_predictor"
FORMAL_RAW = RAW_ROOT / "prediction_quality_instances.csv"
RAW_COLUMNS = (
    "section",
    "seed",
    "alpha",
    "test_index",
    "sample_id",
    "n_items",
    "predictor",
    "method",
    "test_rmse",
    "selected_cv_mse",
    "eta",
    "nominal_regret",
    "realized_regret",
    "certificate",
    "gamma",
    "margin_bound",
    "margin_skip",
    "active_piece_count_complete",
    "active_piece_count_used",
    "refinement_cap",
    "refinement_truncated",
    "num_search_vertices",
    "num_master_iterations",
    "num_cuts",
    "solver_status",
    "solver_gap",
    "max_feasibility_residual",
    "decision_change",
    "certificate_scope",
    "method_runtime",
    "reused_existing_result",
)


def _slug(name: str) -> str:
    """Convert a predictor display name into its stable checkpoint stem."""
    return name.lower().replace(" ", "_")


def _atomic_write(frame: pd.DataFrame, path: Path) -> None:
    """Publish a CSV through a same-directory temporary file and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _dataset_signature(split: FractionalKnapsackSplit) -> str:
    """Hash the held-out costs, constraints, and identifiers used by hindsight."""
    digest = hashlib.sha256()
    for array in (
        split.costs,
        split.prices,
        split.budgets,
        split.sample_ids,
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(str((contiguous.shape, contiguous.dtype.str)).encode("utf-8"))
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def _hindsight_objectives(test: FractionalKnapsackSplit) -> np.ndarray:
    """Load or compute true-cost hindsight objectives for the fixed test split.

    Cache reuse requires a byte-level signature of test costs, prices, budgets,
    and sample IDs plus a finite vector of the exact expected shape.  A miss
    solves every held-out fractional-knapsack problem and atomically stores the
    resulting objectives.
    """
    path = OUTPUT_ROOT / "cache" / "hindsight_objectives.npz"
    signature = _dataset_signature(test)
    try:
        with np.load(path, allow_pickle=False) as payload:
            if str(payload["signature"].item()) == signature:
                values = np.asarray(payload["objectives"], dtype=float)
                if values.shape == (test.costs.shape[0],) and np.all(
                    np.isfinite(values)
                ):
                    return values
    except (FileNotFoundError, KeyError, OSError, ValueError):
        pass
    objectives = np.empty(test.costs.shape[0], dtype=float)
    for index in range(test.costs.shape[0]):
        _, diagnostics = solve_fk_lp(
            test.costs[index],
            test.prices[index],
            float(test.budgets[index]),
            sense="min",
        )
        objectives[index] = diagnostics.objective
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        signature=np.asarray(signature),
        objectives=objectives,
    )
    os.replace(temporary, path)
    return objectives


def _calibration_signature(
    bundle: PredictionBundle,
    calibration: FractionalKnapsackSplit,
) -> str:
    """Hash one predictor's calibration inputs for SPO+ threshold caching."""
    digest = hashlib.sha256()
    digest.update(bundle.name.encode("utf-8"))
    for array in (
        bundle.calibration_values,
        calibration.costs,
        calibration.prices,
        calibration.budgets,
    ):
        contiguous = np.ascontiguousarray(array)
        digest.update(str((contiguous.shape, contiguous.dtype.str)).encode("utf-8"))
        digest.update(contiguous.view(np.uint8))
    return digest.hexdigest()


def _spop_threshold(
    bundle: PredictionBundle,
    calibration: FractionalKnapsackSplit,
    *,
    progress: bool,
) -> float:
    """Load or compute one predictor-specific split-conformal SPO+ threshold.

    A valid cache must match the calibration signature and contain finite scores
    of the full calibration-population length plus a nonnegative threshold.
    Otherwise exact SPO+ scores are recomputed and both scores and threshold are
    atomically persisted.
    """
    path = OUTPUT_ROOT / "cache" / f"calibration_{_slug(bundle.name)}.npz"
    signature = _calibration_signature(bundle, calibration)
    try:
        with np.load(path, allow_pickle=False) as payload:
            if str(payload["signature"].item()) == signature:
                eta = float(payload["eta"].item())
                scores = np.asarray(payload["scores"], dtype=float)
                if (
                    scores.shape == (calibration.costs.shape[0],)
                    and np.all(np.isfinite(scores))
                    and np.isfinite(eta)
                    and eta >= 0.0
                ):
                    return eta
    except (FileNotFoundError, KeyError, OSError, ValueError):
        pass
    scores = batched_spop_scores(
        calibration.costs,
        -bundle.calibration_values,
        calibration.prices,
        calibration.budgets,
        progress=progress,
    )
    eta = conformal_threshold(scores, MAIN_CONFIG.alphas[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        temporary,
        signature=np.asarray(signature),
        eta=np.asarray(eta),
        scores=scores,
    )
    os.replace(temporary, path)
    return float(eta)


def _common_fields(
    *,
    predictor: str,
    bundle: PredictionBundle,
    test_rmse: float,
    eta: float,
    index: int,
    sample_id: int,
    nominal_regret: float,
    result: SPORefinementResult,
    complete_count: int,
) -> dict[str, object]:
    """Create context evidence shared by nominal, pure, and continuous rows."""
    return {
        "section": "prediction_quality",
        "seed": GLOBAL_SEED,
        "alpha": MAIN_CONFIG.alphas[0],
        "test_index": index,
        "sample_id": sample_id,
        "n_items": MAIN_CONFIG.n_items,
        "predictor": predictor,
        "test_rmse": test_rmse,
        "selected_cv_mse": bundle.cv_mse,
        "eta": eta,
        "nominal_regret": nominal_regret,
        "gamma": result.gamma,
        "margin_bound": result.margin_bound,
        "margin_skip": result.master_skipped,
        "active_piece_count_complete": complete_count,
        "active_piece_count_used": result.active_count,
        "refinement_cap": REFINEMENT_CAP,
        "refinement_truncated": complete_count > result.active_count,
        "num_search_vertices": result.num_search_vertices,
    }


def _result_rows(
    *,
    predictor: str,
    bundle: PredictionBundle,
    test_rmse: float,
    eta: float,
    index: int,
    sample_id: int,
    true_cost: np.ndarray,
    hindsight_objective: float,
    nominal_decision: np.ndarray,
    nominal_diagnostics: object,
    prices: np.ndarray,
    budget: float,
    result: SPORefinementResult,
    complete_count: int,
    runtime: float,
    reused: bool,
) -> list[dict[str, object]]:
    """Create the paired three-method rows for one predictor and test context.

    Realized regret is recomputed from the held-out cost and cached hindsight
    objective.  Nominal PTO has no refinement certificate; pure and continuous
    rows record their own certificate, master iterations, cuts, gap, residual,
    decision-change flag, and whether the active-piece prefix was complete.
    """
    nominal_regret = max(
        0.0,
        float(true_cost @ nominal_decision - hindsight_objective),
    )
    common = _common_fields(
        predictor=predictor,
        bundle=bundle,
        test_rmse=test_rmse,
        eta=eta,
        index=index,
        sample_id=sample_id,
        nominal_regret=nominal_regret,
        result=result,
        complete_count=complete_count,
    )
    rows: list[dict[str, object]] = []
    for method, solution, decision in (
        ("Nominal PTO", result.nominal, nominal_decision),
        ("SPO+ Pure RR", result.pure, result.pure_decision),
        ("SPO+ Continuous RR", result.continuous, result.continuous_decision),
    ):
        residual = decision_feasibility_residual(
            decision, prices, budget
        )
        diagnostics = nominal_diagnostics if method == "Nominal PTO" else solution.diagnostics
        rows.append(
            {
                **common,
                "method": method,
                "realized_regret": max(
                    0.0,
                    float(true_cost @ decision - hindsight_objective),
                ),
                "certificate": (
                    np.nan if method == "Nominal PTO" else solution.certificate
                ),
                "num_master_iterations": (
                    0 if method == "Nominal PTO" else solution.outer_iterations
                ),
                "num_cuts": (
                    0
                    if method == "Nominal PTO"
                    else len(solution.generated_cuts)
                ),
                "solver_status": diagnostics.status,
                "solver_gap": diagnostics.gap,
                "max_feasibility_residual": max(
                    float(solution.feasibility_residual),
                    residual,
                ),
                "decision_change": (
                    False
                    if method == "Nominal PTO"
                    else decision_changed(decision, nominal_decision)
                ),
                "certificate_scope": (
                    "none"
                    if method == "Nominal PTO"
                    else (
                        "SPO+ complete"
                        if complete_count <= REFINEMENT_CAP
                        else "SPO+ prefix-150"
                    )
                ),
                "method_runtime": 0.0 if method == "Nominal PTO" else runtime,
                "reused_existing_result": reused,
            }
        )
    return rows


def _solve_context(
    *,
    predictor: str,
    bundle: PredictionBundle,
    test: FractionalKnapsackSplit,
    hindsight: np.ndarray,
    eta: float,
    test_rmse: float,
    index: int,
    known_complete_count: int | None = None,
) -> list[dict[str, object]]:
    """Solve one held-out context with complete screening and capped refinement.

    New predictor runs enumerate the complete active-piece set, pass it to the
    refinement solver, and retain at most ``REFINEMENT_CAP`` pieces.  When a
    trusted complete count is supplied for Polynomial KRR reuse, the capped
    search is checked against that count instead of repeating full screening.
    """
    true_cost = test.costs[index]
    predicted_cost = -bundle.test_values[index]
    prices = test.prices[index]
    budget = float(test.budgets[index])
    nominal, nominal_diagnostics = solve_fk_lp(
        predicted_cost,
        prices,
        budget,
        sense="min",
    )
    if known_complete_count is None:
        complete = search_active_vertices(
            nominal,
            predicted_cost,
            eta,
            prices,
            budget,
            max_active_pieces=None,
        )
        complete_count = complete.active_count
        started = perf_counter()
        result = solve_spop_refinements(
            predicted_cost,
            eta,
            prices,
            budget,
            max_active_pieces=REFINEMENT_CAP,
            max_cuts_per_iteration=None,
            precomputed_active_search=complete,
        )
    else:
        complete_count = int(known_complete_count)
        started = perf_counter()
        result = solve_spop_refinements(
            predicted_cost,
            eta,
            prices,
            budget,
            max_active_pieces=REFINEMENT_CAP,
            max_cuts_per_iteration=None,
        )
        if result.active_count != min(complete_count, REFINEMENT_CAP):
            raise RuntimeError("cached complete count disagrees with the cap-150 search")
    runtime = perf_counter() - started
    return _result_rows(
        predictor=predictor,
        bundle=bundle,
        test_rmse=test_rmse,
        eta=eta,
        index=index,
        sample_id=int(test.sample_ids[index]),
        true_cost=true_cost,
        hindsight_objective=float(hindsight[index]),
        nominal_decision=nominal,
        nominal_diagnostics=nominal_diagnostics,
        prices=prices,
        budget=budget,
        result=result,
        complete_count=complete_count,
        runtime=runtime,
        reused=False,
    )


def _validate_complete_frame(
    frame: pd.DataFrame,
    *,
    predictor: str,
    expected_n_test: int,
) -> pd.DataFrame:
    """Validate one predictor's complete long-format result population.

    The frame must contain every required column and exactly the nominal, pure,
    and continuous methods for each expected test index.  Active-piece counts,
    cap bounds, truncation flags, uniqueness, and feasibility tolerance are
    checked before canonical ordering.
    """
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"prediction-quality rows are missing columns: {missing}")
    result = frame.loc[:, RAW_COLUMNS].copy()
    if set(result["predictor"]) != {predictor}:
        raise ValueError("predictor rows are mixed")
    if set(result["method"]) != set(METHOD_ORDER):
        raise ValueError("predictor rows have incomplete methods")
    counts = result.groupby("test_index", sort=False).size()
    if (
        len(counts) != expected_n_test
        or not (counts == len(METHOD_ORDER)).all()
        or result.duplicated(["test_index", "method"]).any()
    ):
        raise ValueError("predictor rows have an incomplete test/method grid")
    if (
        (result["active_piece_count_complete"] < result["active_piece_count_used"]).any()
        or (result["active_piece_count_used"] < 1).any()
        or (result["active_piece_count_used"] > REFINEMENT_CAP).any()
    ):
        raise ValueError("active-piece count fields are inconsistent")
    expected_truncation = (
        result["active_piece_count_complete"]
        > result["active_piece_count_used"]
    )
    if not np.array_equal(
        result["refinement_truncated"].astype(bool).to_numpy(),
        expected_truncation.to_numpy(),
    ):
        raise ValueError("refinement truncation flags are inconsistent")
    if float(result["max_feasibility_residual"].max()) > 1e-6:
        raise ValueError("prediction-quality feasibility residual is too large")
    order = {method: index for index, method in enumerate(METHOD_ORDER)}
    result["_method_order"] = result["method"].map(order)
    result = result.sort_values(
        ["test_index", "_method_order"],
        kind="mergesort",
    ).drop(columns="_method_order")
    return result.reset_index(drop=True)


def _existing_completed_indices(frame: pd.DataFrame) -> set[int]:
    """Return contexts containing exactly one complete three-method checkpoint."""
    if frame.empty or not {"test_index", "method"}.issubset(frame.columns):
        return set()
    counts = frame.groupby("test_index", sort=False)["method"].agg(
        lambda values: len(values) == 3 and set(values) == set(METHOD_ORDER)
    )
    return {int(index) for index, complete in counts.items() if bool(complete)}


def _run_new_predictor(
    predictor: str,
    bundle: PredictionBundle,
    calibration: FractionalKnapsackSplit,
    test: FractionalKnapsackSplit,
    hindsight: np.ndarray,
    *,
    limit: int,
    progress: bool,
) -> pd.DataFrame:
    """Run or resume all requested contexts for a newly evaluated predictor.

    Existing rows count as complete only when all three methods are present.
    Every missing context is solved independently and the growing predictor CSV
    is atomically replaced, so interruption loses at most the current context.
    The final population is strictly validated before return.
    """
    eta = _spop_threshold(bundle, calibration, progress=progress)
    test_rmse = float(
        np.sqrt(np.mean((bundle.test_values - test.values) ** 2))
    )
    output = BY_PREDICTOR_ROOT / f"{_slug(predictor)}.csv"
    try:
        frame = pd.read_csv(output)
    except FileNotFoundError:
        frame = pd.DataFrame(columns=RAW_COLUMNS)
    completed = _existing_completed_indices(frame)
    rows = frame.to_dict("records")
    for index in range(limit):
        if index in completed:
            continue
        started = perf_counter()
        context_rows = _solve_context(
            predictor=predictor,
            bundle=bundle,
            test=test,
            hindsight=hindsight,
            eta=eta,
            test_rmse=test_rmse,
            index=index,
        )
        rows.extend(context_rows)
        frame = pd.DataFrame(rows, columns=RAW_COLUMNS)
        _atomic_write(frame, output)
        if progress and ((index + 1) % 10 == 0 or index + 1 == limit):
            complete_count = int(
                context_rows[0]["active_piece_count_complete"]
            )
            used_count = int(context_rows[0]["active_piece_count_used"])
            print(
                f"{predictor}: completed {index + 1}/{limit}; "
                f"active={complete_count}, used={used_count}, "
                f"seconds={perf_counter() - started:.3f}",
                flush=True,
            )
    result = pd.DataFrame(rows, columns=RAW_COLUMNS)
    return _validate_complete_frame(
        result,
        predictor=predictor,
        expected_n_test=limit,
    )


def _reuse_polynomial_rows(
    bundle: PredictionBundle,
    test: FractionalKnapsackSplit,
    hindsight: np.ndarray,
    *,
    limit: int,
    progress: bool,
) -> pd.DataFrame:
    """Reuse compatible Polynomial KRR rows and expand truncated contexts.

    Main performance rows, complete active-piece counts, predictions, and the
    SPO+ threshold all come from the same fixed split.  Contexts not truncated
    by the earlier 100-piece run are translated directly; truncated contexts
    are rerun with the 150-piece comparison cap and checked against their known
    complete counts.
    """
    performance = pd.read_csv(
        PERFORMANCE_OUTPUT_ROOT / "raw" / "performance.csv"
    )
    performance = performance[
        performance["method"].isin(METHOD_ORDER)
        & (performance["test_index"] < limit)
    ].copy()
    distribution = pd.read_csv(
        PERFORMANCE_OUTPUT_ROOT
        / "diagnostics"
        / "active_piece_distribution"
        / "active_piece_counts.csv"
    )
    distribution = distribution[distribution["test_index"] < limit]
    complete_counts = dict(
        zip(
            distribution["test_index"].astype(int),
            distribution["active_piece_count"].astype(int),
        )
    )
    if len(complete_counts) != limit:
        raise ValueError("polynomial complete active-count cache is incomplete")
    test_rmse = float(
        np.sqrt(np.mean((bundle.test_values - test.values) ** 2))
    )
    eta_values = performance.loc[
        performance["method"] == "SPO+ Pure RR",
        "eta",
    ].unique()
    if len(eta_values) != 1:
        raise ValueError("polynomial performance rows have inconsistent eta")
    eta = float(eta_values[0])
    rerun_indices = set(
        performance.loc[
            (performance["method"] == "SPO+ Pure RR")
            & performance["active_search_truncated"].astype(bool),
            "test_index",
        ].astype(int)
    )
    rows: list[dict[str, object]] = []
    for index in range(limit):
        if index in rerun_indices:
            context_rows = _solve_context(
                predictor="Polynomial KRR",
                bundle=bundle,
                test=test,
                hindsight=hindsight,
                eta=eta,
                test_rmse=test_rmse,
                index=index,
                known_complete_count=complete_counts[index],
            )
            rows.extend(context_rows)
            if progress:
                print(
                    f"Polynomial KRR: cap-150 rerun "
                    f"test_index={index}, complete={complete_counts[index]}",
                    flush=True,
                )
            continue

        subset = performance[performance["test_index"] == index]
        evidence = subset[subset["method"] == "SPO+ Pure RR"].iloc[0]
        complete_count = complete_counts[index]
        used_count = int(evidence["active_piece_count"])
        for method in METHOD_ORDER:
            source = subset[subset["method"] == method].iloc[0]
            rows.append(
                {
                    "section": "prediction_quality",
                    "seed": GLOBAL_SEED,
                    "alpha": MAIN_CONFIG.alphas[0],
                    "test_index": index,
                    "sample_id": int(source["sample_id"]),
                    "n_items": MAIN_CONFIG.n_items,
                    "predictor": "Polynomial KRR",
                    "method": method,
                    "test_rmse": test_rmse,
                    "selected_cv_mse": bundle.cv_mse,
                    "eta": eta,
                    "nominal_regret": float(source["nominal_regret"]),
                    "realized_regret": float(source["realized_regret"]),
                    "certificate": float(source["certificate"])
                    if pd.notna(source["certificate"])
                    else np.nan,
                    "gamma": float(evidence["gamma"]),
                    "margin_bound": float(evidence["margin_bound"]),
                    "margin_skip": bool(evidence["margin_skip"]),
                    "active_piece_count_complete": complete_count,
                    "active_piece_count_used": used_count,
                    "refinement_cap": REFINEMENT_CAP,
                    "refinement_truncated": complete_count > used_count,
                    "num_search_vertices": int(evidence["num_search_vertices"]),
                    "num_master_iterations": int(
                        source["num_master_iterations"]
                    ),
                    "num_cuts": int(source["num_cuts"]),
                    "solver_status": str(source["solver_status"]),
                    "solver_gap": float(source["solver_gap"]),
                    "max_feasibility_residual": float(
                        source["max_feasibility_residual"]
                    ),
                    "decision_change": bool(source["decision_change"]),
                    "certificate_scope": str(source["certificate_scope"]),
                    "method_runtime": float(source["method_runtime"]),
                    "reused_existing_result": True,
                }
            )
    result = _validate_complete_frame(
        pd.DataFrame(rows, columns=RAW_COLUMNS),
        predictor="Polynomial KRR",
        expected_n_test=limit,
    )
    output = BY_PREDICTOR_ROOT / "polynomial_krr.csv"
    _atomic_write(result, output)
    return result


def run_predictor(
    predictor: str,
    *,
    limit: int = MAIN_CONFIG.n_test,
    progress: bool = True,
) -> pd.DataFrame:
    """Fit/load one predictor, then run or resume its held-out comparison.

    The data split is regenerated with ``GLOBAL_SEED``.  Model selection and
    prediction caches are handled by
    :func:`codes.prediction_quality_predictors.fit_or_load_predictions`;
    hindsight objectives are separately content-signed.  The returned rows have
    already passed the predictor-level population and feasibility checks.
    """
    if predictor not in PREDICTOR_NAMES:
        raise ValueError(f"unknown predictor: {predictor}")
    if limit <= 0 or limit > MAIN_CONFIG.n_test:
        raise ValueError("limit must be a valid test-prefix length")
    train, calibration, test = generate_splits(MAIN_CONFIG, seed=GLOBAL_SEED)
    if progress:
        print(f"{predictor}: model selection/cache start", flush=True)
    bundle = fit_or_load_predictions(
        predictor,
        MAIN_CONFIG,
        train,
        calibration,
        test,
    )
    if progress:
        print(
            f"{predictor}: model ready cache_hit={bundle.cache_hit} "
            f"cv_mse={bundle.cv_mse:.9g} params={bundle.selected_parameters}",
            flush=True,
        )
    hindsight = _hindsight_objectives(test)
    if predictor == "Polynomial KRR":
        return _reuse_polynomial_rows(
            bundle,
            test,
            hindsight,
            limit=limit,
            progress=progress,
        )
    return _run_new_predictor(
        predictor,
        bundle,
        calibration,
        test,
        hindsight,
        limit=limit,
        progress=progress,
    )


def aggregate_outputs(
    *,
    expected_n_test: int = MAIN_CONFIG.n_test,
) -> pd.DataFrame:
    """Validate and merge all predictor checkpoints into reported artifacts.

    No partial predictor file is accepted: each must contain the requested
    number of test contexts and all three decision methods.  The validated
    long-format population is atomically written before the summary table is
    generated.
    """
    frames = []
    for predictor in PREDICTOR_NAMES:
        path = BY_PREDICTOR_ROOT / f"{_slug(predictor)}.csv"
        frame = _validate_complete_frame(
            pd.read_csv(path),
            predictor=predictor,
            expected_n_test=expected_n_test,
        )
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    _atomic_write(combined, FORMAL_RAW)
    build_prediction_quality_table(combined, output_root=OUTPUT_ROOT)
    return combined


def _parser() -> argparse.ArgumentParser:
    """Build CLI controls for predictor selection, resume length, and aggregation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictor",
        choices=(*PREDICTOR_NAMES, "all"),
        default="all",
    )
    parser.add_argument("--limit", type=int, default=MAIN_CONFIG.n_test)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run selected predictor checkpoints and aggregate a complete formal run."""
    arguments = _parser().parse_args(argv)
    if arguments.aggregate_only:
        frame = aggregate_outputs(expected_n_test=arguments.limit)
        print(f"saved {len(frame)} merged rows to {FORMAL_RAW}", flush=True)
        return 0
    predictors = (
        PREDICTOR_NAMES
        if arguments.predictor == "all"
        else (arguments.predictor,)
    )
    for predictor in predictors:
        result = run_predictor(
            predictor,
            limit=arguments.limit,
            progress=not arguments.quiet,
        )
        if not arguments.quiet:
            print(f"{predictor}: saved {len(result)} rows", flush=True)
    if arguments.predictor == "all" and arguments.limit == MAIN_CONFIG.n_test:
        frame = aggregate_outputs()
        print(f"saved {len(frame)} merged rows to {FORMAL_RAW}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
