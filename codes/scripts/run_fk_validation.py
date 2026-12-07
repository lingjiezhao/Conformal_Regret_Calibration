"""Generate exact small-instance evidence for SPO+ regret refinements.

The runner uses the fixed ``n_items=8`` train/calibration/test configuration and
``GLOBAL_SEED``.  An RBF kernel-ridge predictor is fitted on the training split;
SPO+ scores on the disjoint calibration split define one finite-sample
split-conformal threshold per requested alpha.  For every held-out test context,
the script solves both the pure and continuous regret refinements.

Small instances permit complete fractional-knapsack vertex enumeration.  The
saved evidence therefore cross-checks active-piece screening and the local
margin ``gamma`` against exhaustive results, verifies the pure/continuous
certificate hierarchy, and records empirical score, nominal-regret,
set-relative, and margin-bound coverage events.  A strict schema validator
rejects incomplete grids, inconsistent paired rows, non-optimal solves, or
residuals above tolerance before ``validation.csv`` is atomically replaced.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from codes.config import GLOBAL_SEED, OUTPUT_ROOT, VALIDATION_CONFIG, ExperimentConfig
from codes.experiment_common import conformal_threshold, decision_changed
from codes.fk_adjacency import ActiveSearchResult, search_active_vertices
from codes.fk_predictors import fit_predictor
from codes.fk_spop_gurobi import SPORefinementResult, solve_spop_refinements
from codes.fractional_knapsack import (
    decision_feasibility_residual,
    enumerate_vertices,
    generate_splits,
    solve_fk_lp,
    spop_score,
)


FORMAL_CONFIG = VALIDATION_CONFIG
METHODS = ("SPO+ Pure RR", "SPO+ Continuous RR")
BOOLEAN_COLUMNS = (
    "margin_skip", "score_inclusion", "nominal_coverage", "set_relative_coverage",
    "margin_coverage", "active_enumeration_match", "gamma_enumeration_match", "decision_change",
)
COMMON_COLUMNS = (
    "section", "seed", "alpha", "test_index", "sample_id", "n_items", "predictor", "method",
    "eta", "nominal_regret", "realized_regret", "certificate", "gamma", "margin_bound",
    "margin_skip", "active_piece_count", "num_search_vertices", "num_master_iterations",
    "num_cuts", "solver_status", "solver_gap", "max_feasibility_residual", "decision_change",
    "nominal_certificate", "pure_or_continuous",
)
METHOD_COLUMNS = ("decision_feasibility_residual",)
AUDIT_COLUMNS = (
    "spop_score", "score_inclusion", "nominal_coverage", "set_relative_coverage", "margin_coverage",
    "complete_vertex_count", "enumeration_active_count", "active_enumeration_match",
    "enumeration_gamma", "gamma_enumeration_match", "paired_runtime",
)
RAW_COLUMNS = COMMON_COLUMNS + METHOD_COLUMNS + AUDIT_COLUMNS
TEXT_COLUMNS = {"section", "predictor", "method", "solver_status", "pure_or_continuous"}
NUMERIC_COLUMNS = tuple(column for column in RAW_COLUMNS if column not in TEXT_COLUMNS | set(BOOLEAN_COLUMNS))


def _event(lhs: np.ndarray | pd.Series, rhs: np.ndarray | pd.Series) -> np.ndarray:
    """Evaluate elementwise ``lhs <= rhs`` with the reporting tolerance."""
    left = np.asarray(lhs, dtype=float)
    right = np.asarray(rhs, dtype=float)
    return left <= right + 1e-6 * np.maximum(1.0, np.abs(right))


def compute_validation_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Recompute the coverage events implied by saved numerical evidence.

    The nominal SPO+ score and nominal-regret events are shared by the paired
    pure and continuous rows.  Set-relative and margin events use each row's
    realized regret and certificate.  Artifact builders call this function
    rather than trusting serialized Boolean columns.
    """
    result = frame.copy()
    result["score_inclusion"] = _event(result["spop_score"], result["eta"])
    result["nominal_coverage"] = _event(result["nominal_regret"], result["eta"])
    result["set_relative_coverage"] = _event(result["realized_regret"], result["certificate"])
    result["margin_coverage"] = _event(result["realized_regret"], result["margin_bound"])
    return result


def _within(lhs: float, rhs: float) -> bool:
    """Compare two scalar certificates with the reporting tolerance."""
    return bool(lhs <= rhs + 1e-6 * max(1.0, abs(rhs)))


def validate_validation_frame(
    frame: pd.DataFrame,
    *,
    expected_n_test: int,
    expected_alphas: tuple[float, ...],
    expected_n_items: int,
    expected_sample_ids: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Validate exhaustive small-instance evidence before artifact generation.

    The validator requires the full alpha/test/method Cartesian product, stable
    sample identifiers, Boolean and numeric types, accepted solver statuses,
    gap and feasibility tolerances, and agreement between serialized and
    recomputed coverage events.  It also verifies that adjacency-based active
    pieces and ``gamma`` match complete enumeration and that each paired pure
    and continuous result obeys the theoretical certificate hierarchy and
    margin-skip rule.

    A canonically sorted copy is returned only after every check passes.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("validation results must be a pandas DataFrame")
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"validation results are missing columns: {missing}")
    result = frame.loc[:, RAW_COLUMNS].copy()
    if result.empty or result.isna().any().any():
        raise ValueError("validation results must be complete")
    if len(result) != expected_n_test * len(expected_alphas) * len(METHODS):
        raise ValueError("validation result row count is incomplete")
    if result.duplicated(["alpha", "test_index", "method"]).any():
        raise ValueError("validation result keys must be unique")
    if set(result["method"]) != set(METHODS):
        raise ValueError("validation methods do not match the prescribed names")
    observed_alphas = tuple(sorted(float(value) for value in result["alpha"].unique()))
    if len(observed_alphas) != len(expected_alphas) or not np.allclose(
        observed_alphas, tuple(sorted(expected_alphas)), rtol=0.0, atol=1e-12
    ):
        raise ValueError("validation alpha coverage is incomplete")
    if set(result["test_index"].astype(int)) != set(range(expected_n_test)):
        raise ValueError("validation test-index coverage is incomplete")
    if set(result["n_items"].astype(int)) != {expected_n_items}:
        raise ValueError("validation item dimension is inconsistent")
    if set(result["seed"].astype(int)) != {GLOBAL_SEED}:
        raise ValueError("validation seed is inconsistent")
    if set(result["section"]) != {"validation"} or set(result["predictor"]) != {"RBF Kernel Ridge"}:
        raise ValueError("validation section or predictor tag is inconsistent")
    for column in BOOLEAN_COLUMNS:
        if not is_bool_dtype(result[column]):
            raise ValueError(f"{column} must contain stable boolean values")
    numeric = result.loc[:, NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("validation numeric evidence must be finite")
    nonnegative = (
        "eta", "nominal_regret", "realized_regret", "certificate", "gamma", "margin_bound",
        "active_piece_count", "num_search_vertices", "num_master_iterations", "num_cuts",
        "solver_gap", "max_feasibility_residual", "decision_feasibility_residual",
        "nominal_certificate", "spop_score", "complete_vertex_count", "enumeration_active_count",
        "enumeration_gamma", "paired_runtime",
    )
    if (numeric.loc[:, nonnegative] < -1e-10).any().any():
        raise ValueError("validation evidence must be nonnegative")
    integer_columns = (
        "seed", "test_index", "sample_id", "n_items", "active_piece_count", "num_search_vertices",
        "num_master_iterations", "num_cuts", "complete_vertex_count", "enumeration_active_count",
    )
    for column in integer_columns:
        if not np.equal(numeric[column], np.round(numeric[column])).all():
            raise ValueError(f"{column} must contain integer evidence")
    if not result["active_enumeration_match"].all() or not result["gamma_enumeration_match"].all():
        raise ValueError("adjacency and complete enumeration evidence disagree")
    if not result["solver_status"].isin(("OPTIMAL", "MARGIN_SKIP")).all():
        raise ValueError("validation contains an unaccepted solver status")
    if (result["solver_gap"] > 1e-6).any():
        raise ValueError("validation contains a solver gap above tolerance")
    if (result["max_feasibility_residual"] > 1e-6).any() or (result["decision_feasibility_residual"] > 1e-6).any():
        raise ValueError("validation contains a feasibility residual above tolerance")
    if (result["active_piece_count"] != result["enumeration_active_count"]).any():
        raise ValueError("saved active-piece counts disagree")
    if (np.abs(result["gamma"] - result["enumeration_gamma"]) > 1e-7).any():
        raise ValueError("saved gamma values disagree beyond tolerance")
    if (result["num_search_vertices"] < result["active_piece_count"]).any():
        raise ValueError("search evidence evaluates fewer vertices than it accepts")
    if (result["complete_vertex_count"] < result["active_piece_count"]).any():
        raise ValueError("active-piece count exceeds the complete vertex count")
    expected_kind = result["method"].map({"SPO+ Pure RR": "pure", "SPO+ Continuous RR": "continuous"})
    if not (result["pure_or_continuous"] == expected_kind).all():
        raise ValueError("method domain labels are inconsistent")

    recomputed = compute_validation_events(result)
    for column in ("score_inclusion", "nominal_coverage", "set_relative_coverage", "margin_coverage"):
        if not np.array_equal(result[column].to_numpy(dtype=bool), recomputed[column].to_numpy(dtype=bool)):
            raise ValueError(f"saved {column} flags disagree with their mathematical event")

    paired_common = (
        "sample_id", "eta", "nominal_regret", "gamma", "margin_bound", "margin_skip",
        "active_piece_count", "num_search_vertices", "nominal_certificate", "spop_score",
        "complete_vertex_count", "enumeration_active_count", "enumeration_gamma",
        "active_enumeration_match", "gamma_enumeration_match", "paired_runtime",
    )
    for _, group in result.groupby(["alpha", "test_index"], sort=False):
        if len(group) != 2 or set(group["method"]) != set(METHODS):
            raise ValueError("every context must contain exactly the paired methods")
        for column in paired_common:
            if group[column].nunique(dropna=False) != 1:
                raise ValueError(f"paired rows disagree on {column}")
        pure = group[group["method"] == "SPO+ Pure RR"].iloc[0]
        continuous = group[group["method"] == "SPO+ Continuous RR"].iloc[0]
        chain = (
            (float(continuous["certificate"]), float(pure["certificate"])),
            (float(pure["certificate"]), float(pure["nominal_certificate"])),
            (float(pure["nominal_certificate"]), float(pure["margin_bound"])),
        )
        if any(not _within(lower, upper) for lower, upper in chain):
            raise ValueError("SPO+ certificate hierarchy is violated")
        skip_expected = _within(float(pure["eta"]), 2.0 * float(pure["gamma"]))
        if bool(pure["margin_skip"]) != skip_expected:
            raise ValueError("margin-skip evidence is inconsistent with eta and gamma")
        if skip_expected:
            if not (group["solver_status"] == "MARGIN_SKIP").all():
                raise ValueError("margin-skipped rows must have the MARGIN_SKIP status")
            if (group["solver_gap"].abs() > 1e-12).any() or (group["num_master_iterations"] != 0).any() or (group["num_cuts"] != 0).any():
                raise ValueError("margin-skipped rows must contain zero solve evidence")
            if group["decision_change"].any() or (group["certificate"].abs() > 1e-10).any():
                raise ValueError("margin-skipped rows must retain the zero-certificate nominal decision")
        elif not (group["solver_status"] == "OPTIMAL").all():
            raise ValueError("non-skipped refinements must have OPTIMAL status")

    per_alpha_eta = result.drop_duplicates(["alpha", "test_index"])
    if (per_alpha_eta.groupby("alpha")["eta"].nunique() != 1).any():
        raise ValueError("each alpha must use one shared conformal threshold")
    context_rows = result.drop_duplicates(["alpha", "test_index"])
    invariant_columns = (
        "sample_id", "nominal_regret", "gamma", "spop_score", "complete_vertex_count", "enumeration_gamma",
    )
    for _, group in context_rows.groupby("test_index", sort=False):
        if any(group[column].nunique(dropna=False) != 1 for column in invariant_columns):
            raise ValueError("alpha-invariant context evidence is inconsistent")
    sample_map = context_rows.drop_duplicates("test_index").sort_values("test_index")["sample_id"].astype(int)
    if sample_map.nunique() != expected_n_test:
        raise ValueError("sample IDs must identify unique test observations")
    if expected_sample_ids is not None and tuple(sample_map) != tuple(expected_sample_ids):
        raise ValueError("sample IDs do not match the expected test split")

    return result.sort_values(["alpha", "test_index", "method"], kind="mergesort").reset_index(drop=True)


def _enumeration_audit(
    vertices: list[np.ndarray], nominal: np.ndarray, predicted: np.ndarray, eta: float
) -> tuple[set[tuple[float, ...]], float, int]:
    """Compute exhaustive active-piece keys and the local margin certificate.

    Every feasible vertex is scored by its predicted objective gap from the
    nominal optimizer.  Vertices within ``eta / 2`` are the complete active
    piece set, while the smallest positive alternative gap is ``gamma``.
    Rounded tuple keys make the comparison with adjacency search stable under
    solver-level floating-point noise.
    """
    nominal_key = tuple(np.round(nominal, 10))
    gaps: dict[tuple[float, ...], float] = {}
    for vertex in vertices:
        key = tuple(np.round(vertex, 10))
        gap = float(predicted @ (vertex - nominal))
        if gap < -1e-8:
            raise RuntimeError("complete enumeration found a negative nominal gap")
        gaps[key] = max(0.0, gap)
    if nominal_key not in gaps or len(gaps) < 2:
        raise RuntimeError("complete enumeration does not contain a usable nominal vertex")
    gamma = min(gap for key, gap in gaps.items() if key != nominal_key)
    threshold = eta / 2.0 + 1e-9 * max(1.0, abs(eta))
    active = {key for key, gap in gaps.items() if gap <= threshold}
    return active, float(gamma), len(gaps)


def _audit_search_fields(search: ActiveSearchResult) -> dict[str, int]:
    """Expose accepted pieces separately from all explicitly evaluated gaps.

    A margin skip can retain only the nominal active piece while still
    evaluating adjacent alternatives to certify the skip, so these counts have
    different meanings and must remain separate in the raw evidence.
    """
    return {
        "active_piece_count": len(search.vertices),
        "num_search_vertices": len(search.evaluated_gaps),
    }


def _method_row(
    result: SPORefinementResult,
    *,
    method: str,
    true_cost: np.ndarray,
    hindsight_objective: float,
    prices: np.ndarray,
    budget: float,
) -> dict[str, object]:
    """Convert one refinement domain into an independently checked result row.

    Realized regret uses the true held-out cost and hindsight optimum.
    Feasibility is recomputed directly from the decision and combined with the
    solver's own residual before the row is eligible for validation.
    """
    solution = result.pure if method == "SPO+ Pure RR" else result.continuous
    realized = max(0.0, float(true_cost @ solution.decision - hindsight_objective))
    independent_residual = decision_feasibility_residual(
        solution.decision, prices, budget
    )
    return {
        "method": method,
        "realized_regret": realized,
        "certificate": solution.certificate,
        "set_relative_coverage": _within(realized, solution.certificate),
        "margin_coverage": _within(realized, result.margin_bound),
        "num_master_iterations": solution.outer_iterations,
        "num_cuts": len(solution.generated_cuts),
        "solver_status": solution.status,
        "solver_gap": solution.relative_gap,
        "max_feasibility_residual": max(solution.feasibility_residual, independent_residual),
        "decision_feasibility_residual": independent_residual,
        "decision_change": decision_changed(solution.decision, result.nominal_decision),
        "pure_or_continuous": "pure" if method == "SPO+ Pure RR" else "continuous",
    }


def run_validation(
    *,
    output_path: Path = OUTPUT_ROOT / "raw" / "validation.csv",
    config: ExperimentConfig = FORMAL_CONFIG,
) -> pd.DataFrame:
    """Run the deterministic exhaustive validation and save validated rows.

    Training fits the configured value predictor, calibration produces exact
    split-conformal SPO+ thresholds, and testing evaluates both regret
    refinement domains for every context-alpha pair.  Complete vertex
    enumeration is used only as an audit on these small instances and never to
    choose the predictor or conformal threshold.

    No partial result is published: all rows pass
    :func:`validate_validation_frame`, then a temporary CSV atomically replaces
    ``output_path``.  Failures include the test index and alpha where possible.
    """
    train, calibration, test = generate_splits(config, seed=GLOBAL_SEED)
    predictor = fit_predictor(config.predictor, train.Z, train.values)
    calibration_predictions = -predictor.predict(calibration.Z)
    test_predictions = -predictor.predict(test.Z)
    calibration_scores = np.array([
        spop_score(calibration.costs[index], calibration_predictions[index],
                   calibration.prices[index], float(calibration.budgets[index]))
        for index in range(config.n_calibration)
    ])
    thresholds = {alpha: conformal_threshold(calibration_scores, alpha) for alpha in config.alphas}
    if not all(np.isfinite(value) and value >= 0.0 for value in thresholds.values()):
        raise RuntimeError("validation thresholds must be finite and nonnegative")

    rows: list[dict[str, object]] = []
    for test_index in range(config.n_test):
        true_cost = test.costs[test_index]
        predicted = test_predictions[test_index]
        prices = test.prices[test_index]
        budget = float(test.budgets[test_index])
        nominal, _ = solve_fk_lp(predicted, prices, budget, sense="min")
        hindsight, hindsight_diagnostics = solve_fk_lp(true_cost, prices, budget, sense="min")
        score = spop_score(true_cost, predicted, prices, budget)
        nominal_regret = max(0.0, float(true_cost @ nominal - hindsight_diagnostics.objective))
        vertices = enumerate_vertices(prices, budget)

        for alpha in config.alphas:
            eta = thresholds[alpha]
            started = perf_counter()
            try:
                result = solve_spop_refinements(predicted, eta, prices, budget)
            except RuntimeError as error:
                raise RuntimeError(
                    f"validation refinement failed at test_index={test_index}, alpha={alpha}"
                ) from error
            paired_runtime = perf_counter() - started
            audit_search = search_active_vertices(result.nominal_decision, predicted, eta, prices, budget)
            complete_active, enumeration_gamma, complete_count = _enumeration_audit(
                vertices, result.nominal_decision, predicted, eta
            )
            audit_keys = set(audit_search.canonical_keys)
            active_match = audit_keys == complete_active and set(result.active_keys) == audit_keys
            gamma_match = abs(result.gamma - enumeration_gamma) <= 1e-7
            if not active_match:
                raise RuntimeError(f"active search disagrees with complete enumeration at test={test_index}, alpha={alpha}")
            if not gamma_match:
                raise RuntimeError(f"local gamma disagrees with complete enumeration at test={test_index}, alpha={alpha}")
            if not (
                _within(result.continuous_certificate, result.pure_certificate)
                and _within(result.pure_certificate, result.nominal_certificate)
                and _within(result.nominal_certificate, result.margin_bound)
            ):
                raise RuntimeError("SPO+ certificate hierarchy failed in the validation run")

            # Active-piece membership and search work are different evidence:
            # certifying a margin skip still evaluates alternatives even though
            # the retained active set contains only the nominal piece.
            common: dict[str, object] = {
                "section": "validation", "seed": GLOBAL_SEED, "alpha": alpha,
                "test_index": test_index, "sample_id": int(test.sample_ids[test_index]),
                "n_items": config.n_items, "predictor": config.predictor, "eta": eta,
                "nominal_regret": nominal_regret, "gamma": result.gamma,
                "margin_bound": result.margin_bound, "margin_skip": result.master_skipped,
                **_audit_search_fields(audit_search),
                "nominal_certificate": result.nominal_certificate, "spop_score": score,
                "score_inclusion": _within(score, eta), "nominal_coverage": _within(nominal_regret, eta),
                "complete_vertex_count": complete_count, "enumeration_active_count": len(complete_active),
                "active_enumeration_match": active_match, "enumeration_gamma": enumeration_gamma,
                "gamma_enumeration_match": gamma_match, "paired_runtime": paired_runtime,
            }
            for method in METHODS:
                rows.append({
                    **common,
                    **_method_row(result, method=method, true_cost=true_cost,
                                  hindsight_objective=float(true_cost @ hindsight),
                                  prices=prices, budget=budget),
                })

    frame = validate_validation_frame(
        pd.DataFrame(rows), expected_n_test=config.n_test,
        expected_alphas=config.alphas, expected_n_items=config.n_items,
        expected_sample_ids=tuple(int(value) for value in test.sample_ids),
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, output_path)
    return frame


def _parser() -> argparse.ArgumentParser:
    """Build the command-line interface for the validated output path."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "raw" / "validation.csv")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the formal validation configuration and report its row count."""
    arguments = _parser().parse_args(argv)
    frame = run_validation(output_path=arguments.output, config=FORMAL_CONFIG)
    print(f"saved {len(frame)} validated rows to {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
