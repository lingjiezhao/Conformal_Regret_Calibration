"""Audit the 100-piece active-screening cap used by the main comparison.

For every held-out context whose complete SPO+ active set exceeds 100 pieces,
this script loads the formal prediction and performance evidence, solves the
100-piece pure and continuous regret refinements, then evaluates both decisions
against every piece in the complete active set.  It verifies that the retained
pieces are the deterministic gap-ordered prefix and that no omitted piece
increases either certificate.

Context rows retain capped and full certificates, worst-piece ranks, numerical
solver evidence, structural flags, and timing.  Rows are checkpointed after each
context.  Every one of the expected 28 contexts must pass directly at cap 100;
otherwise the runner preserves its completed rows and exits with an error.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from codes.config import GLOBAL_SEED, MAIN_CONFIG, PERFORMANCE_OUTPUT_ROOT
from codes.fk_adjacency import search_active_vertices
from codes.fk_spop_gurobi import FixedPieceOracle, solve_spop_refinements
from codes.fractional_knapsack import generate_splits
from codes.gurobi_common import scale_aware_tolerance
from codes.main_prediction_evidence import (
    load_formal_prediction_evidence,
    load_formal_spop_threshold,
)


DEFAULT_COUNTS = (
    PERFORMANCE_OUTPUT_ROOT
    / "diagnostics"
    / "active_piece_distribution"
    / "active_piece_counts.csv"
)
DEFAULT_OUTPUT = PERFORMANCE_OUTPUT_ROOT / "diagnostics" / "active_piece_cap_audit"
DEFAULT_PERFORMANCE = PERFORMANCE_OUTPUT_ROOT / "raw" / "performance.csv"


def _load_inputs(performance_path: Path):
    """Load the formal test predictions and the reported SPO+ threshold.

    The signed cache is bound to the regenerated formal training split and its
    validated model-selection record.  The threshold is read from the complete
    main performance population, so this audit never refits KRR or recalibrates
    SPO+ independently.
    """
    train, _, test = generate_splits(MAIN_CONFIG, seed=GLOBAL_SEED)
    evidence = load_formal_prediction_evidence(MAIN_CONFIG, train)
    eta = load_formal_spop_threshold(performance_path, test)
    return test, evidence.test_predictions, eta


def _evaluate_full_set(
    vertices: tuple[np.ndarray, ...],
    cap: int,
    predicted: np.ndarray,
    eta: float,
    prices: np.ndarray,
    budget: float,
    nominal: np.ndarray,
    pure_decision: np.ndarray,
    continuous_decision: np.ndarray,
    pure_capped: float,
    continuous_capped: float,
) -> dict[str, float | int]:
    """Evaluate capped decisions against every piece in the complete active set.

    The routine tracks the largest pure and continuous piece value, the rank of
    a piece attaining each capped certificate, and the maximum oracle gap and
    residual.  Pieces within the prefix are revisited only until attainment of
    the saved capped value is witnessed; every omitted piece is evaluated.
    """
    pure_full = float(pure_capped)
    continuous_full = float(continuous_capped)
    pure_rank = 0 if pure_capped == 0.0 else -1
    continuous_rank = 0 if continuous_capped == 0.0 else -1
    max_oracle_gap = 0.0
    max_oracle_residual = 0.0

    for rank, vertex in enumerate(vertices, start=1):
        evaluate_pure = rank > cap or pure_rank < 0
        evaluate_continuous = rank > cap or continuous_rank < 0
        if not evaluate_pure and not evaluate_continuous:
            continue

        oracle = FixedPieceOracle._from_prevalidated(
            vertex,
            predicted,
            eta,
            prices,
            budget,
            nominal,
        )
        try:
            if evaluate_pure:
                pure_result = oracle.evaluate(pure_decision)
                pure_value = max(0.0, float(pure_result.piece_value))
                max_oracle_gap = max(max_oracle_gap, pure_result.gap)
                max_oracle_residual = max(
                    max_oracle_residual,
                    pure_result.residuals.maximum,
                )
                if rank <= cap and pure_rank < 0 and abs(
                    pure_value - pure_capped
                ) <= scale_aware_tolerance(pure_value, pure_capped):
                    pure_rank = rank
                if pure_value > pure_full + scale_aware_tolerance(
                    pure_value, pure_full
                ):
                    pure_full = pure_value
                    pure_rank = rank

            if evaluate_continuous:
                continuous_result = oracle.evaluate(continuous_decision)
                continuous_value = max(0.0, float(continuous_result.piece_value))
                max_oracle_gap = max(max_oracle_gap, continuous_result.gap)
                max_oracle_residual = max(
                    max_oracle_residual,
                    continuous_result.residuals.maximum,
                )
                if rank <= cap and continuous_rank < 0 and abs(
                    continuous_value - continuous_capped
                ) <= scale_aware_tolerance(
                    continuous_value, continuous_capped
                ):
                    continuous_rank = rank
                if continuous_value > continuous_full + scale_aware_tolerance(
                    continuous_value, continuous_full
                ):
                    continuous_full = continuous_value
                    continuous_rank = rank
        finally:
            # Each fixed-piece oracle owns a solver model.  Dispose it immediately
            # so exhaustive audits do not accumulate thousands of live models.
            oracle._model.dispose()

    if pure_rank < 0 or continuous_rank < 0:
        raise RuntimeError("capped certificate was not attained by its retained pieces")

    return {
        "pure_full_certificate": pure_full,
        "pure_worst_rank": pure_rank,
        "continuous_full_certificate": continuous_full,
        "continuous_worst_rank": continuous_rank,
        "max_oracle_gap": max_oracle_gap,
        "max_oracle_residual": max_oracle_residual,
    }


def _audit_context(
    test,
    test_predictions: np.ndarray,
    eta: float,
    test_index: int,
    exact_count: int,
    cap: int,
) -> dict[str, object]:
    """Audit one context at one cap and return structural and solver evidence.

    The capped refinement is compared with a complete active search and
    full-piece reevaluation for both decision domains.  A pass requires prefix
    identity, expected truncation state, accepted optimal solves, numerical
    tolerances, and equality of capped and full certificates.  Exceptions are
    captured in the row so long audits retain completed-context evidence.
    """
    started = perf_counter()
    sample_id = int(test.sample_ids[test_index])
    predicted = test_predictions[test_index]
    prices = test.prices[test_index]
    budget = float(test.budgets[test_index])
    row: dict[str, object] = {
        "test_index": test_index,
        "sample_id": sample_id,
        "exact_active_piece_count": exact_count,
        "cap": cap,
    }

    try:
        solve_started = perf_counter()
        result = solve_spop_refinements(
            predicted,
            eta,
            prices,
            budget,
            max_active_pieces=cap,
            max_cuts_per_iteration=None,
        )
        solve_seconds = perf_counter() - solve_started

        search_started = perf_counter()
        full = search_active_vertices(
            result.nominal_decision,
            predicted,
            eta,
            prices,
            budget,
        )
        search_seconds = perf_counter() - search_started
        prefix_match = result.active_keys == full.canonical_keys[: result.active_count]
        structural_pass = (
            full.active_count == exact_count
            and result.active_count == min(exact_count, cap)
            and result.active_search_truncated == (exact_count > cap)
            and not full.truncated
            and prefix_match
        )

        audit_started = perf_counter()
        evaluated = _evaluate_full_set(
            full.vertices,
            cap,
            predicted,
            eta,
            prices,
            budget,
            result.nominal_decision,
            result.pure_decision,
            result.continuous_decision,
            result.pure_certificate,
            result.continuous_certificate,
        )
        audit_seconds = perf_counter() - audit_started
        pure_gap = float(evaluated["pure_full_certificate"]) - result.pure_certificate
        continuous_gap = (
            float(evaluated["continuous_full_certificate"])
            - result.continuous_certificate
        )
        pure_pass = abs(pure_gap) <= scale_aware_tolerance(
            float(evaluated["pure_full_certificate"]),
            result.pure_certificate,
        )
        continuous_pass = abs(continuous_gap) <= scale_aware_tolerance(
            float(evaluated["continuous_full_certificate"]),
            result.continuous_certificate,
        )
        solver_pass = (
            result.pure.status == "OPTIMAL"
            and result.continuous.status == "OPTIMAL"
            and max(result.pure.relative_gap, result.continuous.relative_gap) <= 1e-6
            and max(
                result.pure.feasibility_residual,
                result.continuous.feasibility_residual,
                float(evaluated["max_oracle_residual"]),
            )
            <= 1e-6
        )
        audit_pass = structural_pass and solver_pass and pure_pass and continuous_pass

        row.update(
            {
                "capped_active_piece_count": result.active_count,
                "active_search_truncated": result.active_search_truncated,
                "prefix_match": prefix_match,
                "pure_status": result.pure.status,
                "continuous_status": result.continuous.status,
                "max_solver_gap": max(
                    result.pure.relative_gap,
                    result.continuous.relative_gap,
                    float(evaluated["max_oracle_gap"]),
                ),
                "max_feasibility_residual": max(
                    result.pure.feasibility_residual,
                    result.continuous.feasibility_residual,
                    float(evaluated["max_oracle_residual"]),
                ),
                "pure_capped_certificate": result.pure_certificate,
                "pure_full_certificate": evaluated["pure_full_certificate"],
                "pure_certificate_gap": pure_gap,
                "pure_worst_rank": evaluated["pure_worst_rank"],
                "pure_pass": pure_pass,
                "continuous_capped_certificate": result.continuous_certificate,
                "continuous_full_certificate": evaluated[
                    "continuous_full_certificate"
                ],
                "continuous_certificate_gap": continuous_gap,
                "continuous_worst_rank": evaluated["continuous_worst_rank"],
                "continuous_pass": continuous_pass,
                "structural_pass": structural_pass,
                "solver_pass": solver_pass,
                "audit_pass": audit_pass,
                "solve_seconds": solve_seconds,
                "full_search_seconds": search_seconds,
                "full_audit_seconds": audit_seconds,
                "total_seconds": perf_counter() - started,
                "error": "",
            }
        )
    except Exception as error:
        row.update(
            {
                "audit_pass": False,
                "total_seconds": perf_counter() - started,
                "error": f"{type(error).__name__}: {error}",
            }
        )
    return row


def _write_summary(
    rows: list[dict[str, object]],
    output_dir: Path,
    eta: float,
) -> None:
    """Summarize direct cap-100 exactness over the prescribed population."""
    frame = pd.DataFrame(rows)
    if len(frame) != 28 or set(frame["cap"].astype(int)) != {100}:
        raise ValueError("cap audit summary requires exactly 28 cap-100 rows")
    passed100 = frame[frame["audit_pass"].astype(bool)]

    def maximum(column: str) -> float:
        """Return a finite-column maximum or NaN for wholly failed evidence."""
        if column not in frame:
            return float("nan")
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        return float(values.max()) if not values.empty else float("nan")

    summary = [
        {"statistic": "n_contexts_above_100", "value": len(frame)},
        {"statistic": "cap100_pass_count", "value": len(passed100)},
        {"statistic": "cap100_pass_rate", "value": len(passed100) / len(frame)},
        {
            "statistic": "max_pure_worst_rank_cap100",
            "value": maximum("pure_worst_rank"),
        },
        {
            "statistic": "max_continuous_worst_rank_cap100",
            "value": maximum("continuous_worst_rank"),
        },
        {
            "statistic": "max_pure_certificate_gap_cap100",
            "value": maximum("pure_certificate_gap"),
        },
        {
            "statistic": "max_continuous_certificate_gap_cap100",
            "value": maximum("continuous_certificate_gap"),
        },
        {"statistic": "eta", "value": eta},
    ]
    pd.DataFrame(summary).to_csv(output_dir / "cap_audit_summary.csv", index=False)


def main(
    counts_path: Path,
    output_dir: Path,
    performance_path: Path = DEFAULT_PERFORMANCE,
) -> None:
    """Run the complete cap audit and write context-level and summary CSVs.

    The input count file must identify the expected 28 contexts above the
    100-piece cap.  Results are flushed after each context for recoverability;
    after all direct audits are summarized, any failed context makes the runner
    exit unsuccessfully.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = pd.read_csv(counts_path)
    selected = counts[counts["active_piece_count"] > 100].copy()
    selected = selected.sort_values(
        ["active_piece_count", "test_index"],
        ascending=[False, True],
        kind="mergesort",
    )
    if len(selected) != 28:
        raise ValueError(f"expected 28 contexts above 100 pieces, found {len(selected)}")

    print("loading formal predictor and SPO+ threshold evidence", flush=True)
    test, predictions, eta = _load_inputs(performance_path)
    print(
        f"formal evidence ready: eta={eta:.12g}; "
        f"auditing {len(selected)} contexts at cap=100",
        flush=True,
    )

    rows: list[dict[str, object]] = []
    raw_path = output_dir / "cap_audit.csv"
    for ordinal, record in enumerate(selected.itertuples(index=False), start=1):
        test_index = int(record.test_index)
        exact_count = int(record.active_piece_count)
        print(
            f"cap=100 context {ordinal}/28: test_index={test_index}, "
            f"exact_pieces={exact_count}",
            flush=True,
        )
        row = _audit_context(
            test,
            predictions,
            eta,
            test_index,
            exact_count,
            100,
        )
        rows.append(row)
        pd.DataFrame(rows).to_csv(raw_path, index=False)
        print(
            f"cap=100 test_index={test_index}: pass={row['audit_pass']}, "
            f"pure_rank={row.get('pure_worst_rank')}, "
            f"continuous_rank={row.get('continuous_worst_rank')}, "
            f"runtime={float(row['total_seconds']):.2f}s",
            flush=True,
        )
    _write_summary(rows, output_dir, eta)
    failed_indices = [
        int(row["test_index"]) for row in rows if not bool(row["audit_pass"])
    ]
    cap100_passes = len(rows) - len(failed_indices)
    print(
        f"complete: cap100_passes={cap100_passes}/28",
        flush=True,
    )
    if failed_indices:
        raise RuntimeError(
            "cap-100 audit failed for test indices "
            + ", ".join(str(index) for index in failed_indices)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts-path", type=Path, default=DEFAULT_COUNTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--performance-path",
        type=Path,
        default=DEFAULT_PERFORMANCE,
    )
    arguments = parser.parse_args()
    main(arguments.counts_path, arguments.output_dir, arguments.performance_path)
