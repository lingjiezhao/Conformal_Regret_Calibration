"""Measure complete SPO+ active sets on the formal main-test population.

The script consumes the already selected polynomial-KRR predictions and the
SPO+ threshold validated in the main performance results.  It performs an
uncapped active-piece search for every held-out context, without refitting a
predictor, recalibrating a threshold, or solving a regret-refinement master.

The context-level output is the complete-count evidence consumed by the
cap audit and certified anytime experiment.  The compact summary retains only
the aggregate quantities used in the paper and the cap-100 audit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from codes.config import GLOBAL_SEED, MAIN_CONFIG, PERFORMANCE_OUTPUT_ROOT
from codes.fk_adjacency import local_margin, search_active_vertices
from codes.fractional_knapsack import generate_splits, solve_fk_lp
from codes.main_prediction_evidence import (
    load_formal_prediction_evidence,
    load_formal_spop_threshold,
)


DEFAULT_OUTPUT = PERFORMANCE_OUTPUT_ROOT / "diagnostics" / "active_piece_distribution"
FORMAL_PERFORMANCE = PERFORMANCE_OUTPUT_ROOT / "raw" / "performance.csv"


def count_feasible_vertices(prices: np.ndarray, budget: float) -> int:
    """Count feasible cube corners and edges cut strictly by the budget plane.

    For the integer prices in the data generator, track the number and total
    cardinality of subsets at each feasible price sum. Each selected item
    gives one downward edge to another feasible subset. Subtracting both
    endpoints of each such edge from the total degree leaves the cut edges.
    """
    capacity = int(np.floor(budget))
    counts = np.zeros(capacity + 1, dtype=np.int64)
    sizes = np.zeros_like(counts)
    counts[0] = 1
    for price in prices.astype(int):
        sizes[price:] += sizes[:-price] + counts[:-price]
        counts[price:] += counts[:-price]
    corners = counts.sum()
    cut_edges = len(prices) * corners - 2 * sizes.sum()
    if budget == capacity:
        # Edges starting exactly on the plane add no new vertex.
        cut_edges -= len(prices) * counts[-1] - sizes[-1]
    return int(corners + cut_edges)


def main(output_dir: Path, performance_path: Path = FORMAL_PERFORMANCE) -> None:
    """Enumerate every formal test active set and write auditable counts.

    Each row binds the exact active-piece count to its test index and sample ID,
    local margin, validated conformal threshold, margin-skip indicator, number
    of evaluated gaps, predictor-support diagnostic, and screening runtime.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    train, _, test = generate_splits(MAIN_CONFIG, seed=GLOBAL_SEED)
    evidence = load_formal_prediction_evidence(MAIN_CONFIG, train)
    test_predictions = evidence.test_predictions
    eta = load_formal_spop_threshold(
        performance_path,
        test,
        config=MAIN_CONFIG,
    )
    print(
        f"formal predictions and SPO+ threshold loaded: eta={eta:.12g}",
        flush=True,
    )

    rows: list[dict[str, float | int | bool]] = []
    search_started = perf_counter()
    for test_index in range(MAIN_CONFIG.n_test):
        predicted = test_predictions[test_index]
        prices = test.prices[test_index]
        budget = float(test.budgets[test_index])
        nominal, _ = solve_fk_lp(predicted, prices, budget, sense="min")
        gamma = local_margin(nominal, predicted, prices, budget)
        context_started = perf_counter()
        active = search_active_vertices(nominal, predicted, eta, prices, budget)
        context_runtime = perf_counter() - context_started
        rows.append(
            {
                "test_index": test_index,
                "sample_id": int(test.sample_ids[test_index]),
                "eta": float(eta),
                "gamma": float(gamma),
                "margin_skip": bool(2.0 * gamma >= eta),
                "active_piece_count": active.active_count,
                "num_search_vertices": len(active.evaluated_gaps),
                "raw_nonpositive_count": int(
                    np.sum(test_predictions[test_index] == 0.0)
                ),
                "search_seconds": context_runtime,
            }
        )
        if (test_index + 1) % 25 == 0 or test_index + 1 == MAIN_CONFIG.n_test:
            print(
                f"completed {test_index + 1}/{MAIN_CONFIG.n_test} exact searches",
                flush=True,
            )

    search_seconds = perf_counter() - search_started
    frame = pd.DataFrame(rows)
    frame["complete_vertex_count"] = [
        count_feasible_vertices(prices, budget)
        for prices, budget in zip(test.prices, test.budgets, strict=True)
    ]
    frame.to_csv(output_dir / "active_piece_counts.csv", index=False)
    counts = frame["active_piece_count"].to_numpy(dtype=int)
    searched = frame["num_search_vertices"].to_numpy(dtype=int)
    exceedances = int(np.sum(counts > 100))
    summary_rows: list[dict[str, float | int]] = [
        {"statistic": "n_test", "value": int(counts.size)},
        {"statistic": "mean_vertex_count", "value": float(frame["complete_vertex_count"].mean())},
        {"statistic": "mean_active_piece_count", "value": float(counts.mean())},
        {"statistic": "mean_num_search_vertices", "value": float(searched.mean())},
        {"statistic": "maximum_active_piece_count", "value": int(counts.max())},
        {"statistic": "count_above_100", "value": exceedances},
        {"statistic": "rate_above_100", "value": exceedances / counts.size},
        {"statistic": "eta", "value": float(eta)},
        {
            "statistic": "full_search_seconds",
            "value": search_seconds,
        },
    ]
    pd.DataFrame(summary_rows).to_csv(
        output_dir / "active_piece_summary.csv",
        index=False,
    )
    print(
        {
            "mean_active_piece_count": float(counts.mean()),
            "mean_num_search_vertices": float(searched.mean()),
            "maximum_active_piece_count": int(counts.max()),
            "count_above_100": exceedances,
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--performance-path",
        type=Path,
        default=FORMAL_PERFORMANCE,
    )
    arguments = parser.parse_args()
    main(arguments.output_dir, arguments.performance_path)
