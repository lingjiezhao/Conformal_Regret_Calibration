"""Rebuild manuscript tables and figures from validated raw evidence.

This entry point never reruns optimization or model fitting.  It first applies
the same population, schema, Boolean-event, sample-ID, solver-gap, feasibility,
and certificate checks used by the experiment runners.  Only a validated frame
can be aggregated, rounded for presentation, or passed to plotting functions.

Validation and decision-performance artifacts may be rebuilt independently.
CSV and LaTeX tables are written through temporary files, and figures are
emitted in both PDF and PNG formats for manuscript inclusion and visual review.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from codes.config import (
    MAIN_CONFIG,
    METHOD_NAMES,
    OUTPUT_ROOT,
    PERFORMANCE_OUTPUT_ROOT,
    VALIDATION_CONFIG,
)
from codes.experiment_common import summary_metrics
from codes.plotting import (
    plot_performance_quantiles,
    plot_section6_geometry,
    plot_validation_active_margin,
)
from codes.scripts.run_fk_performance import validate_performance_frame
from codes.scripts.run_fk_validation import compute_validation_events, validate_validation_frame


EVENT_ORDER = (
    "SPO+ score inclusion",
    "Nominal regret",
    "Pure RR set-relative certificate",
    "Continuous RR set-relative certificate",
    "Pure RR margin certificate",
    "Continuous RR margin certificate",
)
PERFORMANCE_COLUMNS = (
    "Method", "Mean", "Q95", "CVaR95", "Mean Certificate", "Change Rate",
)


def aggregate_validation_coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate six marginal validation events over held-out contexts.

    Score inclusion and nominal regret are context-level events duplicated by
    the paired pure/continuous raw schema, so they are deterministically
    deduplicated before averaging.  Refinement certificate and margin-bound
    coverage remain domain-specific.  Columns follow the observed alpha grid.
    """
    events = compute_validation_events(frame)
    alphas = tuple(sorted(float(value) for value in events["alpha"].unique()))
    values: dict[str, list[float]] = {event: [] for event in EVENT_ORDER}
    for alpha in alphas:
        subset = events[np.isclose(events["alpha"], alpha)]
        nominal = subset.sort_values("method", kind="mergesort").drop_duplicates("test_index")
        if nominal["test_index"].nunique() * 2 != len(subset):
            raise ValueError("nominal validation events cannot be uniquely deduplicated")
        pure = subset[subset["method"] == "SPO+ Pure RR"]
        continuous = subset[subset["method"] == "SPO+ Continuous RR"]
        values[EVENT_ORDER[0]].append(float(nominal["score_inclusion"].mean()))
        values[EVENT_ORDER[1]].append(float(nominal["nominal_coverage"].mean()))
        values[EVENT_ORDER[2]].append(float(pure["set_relative_coverage"].mean()))
        values[EVENT_ORDER[3]].append(float(continuous["set_relative_coverage"].mean()))
        values[EVENT_ORDER[4]].append(float(pure["margin_coverage"].mean()))
        values[EVENT_ORDER[5]].append(float(continuous["margin_coverage"].mean()))
    result = pd.DataFrame({"Event": EVENT_ORDER})
    for position, alpha in enumerate(alphas):
        result[f"{alpha:.2f}"] = [values[event][position] for event in EVENT_ORDER]
    return result


def _write_table_tex(coverage: pd.DataFrame, path: Path) -> None:
    """Atomically write the formatted empirical-coverage LaTeX table."""
    column_count = coverage.shape[1] - 1
    header = " & ".join(["Event", *[fr"$\alpha={column}$" for column in coverage.columns[1:]]])
    display_names = {
        "SPO+ score inclusion": r"SPO$+$ score inclusion",
        "Nominal regret": "Nominal regret",
        "Pure RR set-relative certificate": "Pure RR set-relative certificate",
        "Continuous RR set-relative certificate": "Continuous RR set-relative certificate",
        "Pure RR margin certificate": "Pure RR margin certificate",
        "Continuous RR margin certificate": "Continuous RR margin certificate",
    }
    body = []
    for _, row in coverage.iterrows():
        cells = [display_names[str(row["Event"])], *[f"{float(row[column]):.3f}" for column in coverage.columns[1:]]]
        body.append(" & ".join(cells) + r" \\")
    latex = "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
        r"\caption{Empirical probabilities for the six validation events; nominal target $1-\alpha$. These marginal frequencies summarize one fixed-seed experiment and do not claim conditional coverage.}",
        r"\label{tab:validation_coverage}", rf"\begin{{tabular}}{{l{'c' * column_count}}}",
        r"\toprule", header + " \\\\", r"\midrule", *body, r"\bottomrule",
        r"\end{tabular}", r"\end{table*}", "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(latex, encoding="utf-8")
    os.replace(temporary, path)


def build_validation_artifacts(
    *,
    raw_path: Path = OUTPUT_ROOT / "raw" / "validation.csv",
    output_root: Path = OUTPUT_ROOT,
    expected_n_test: int = VALIDATION_CONFIG.n_test,
    expected_alphas: tuple[float, ...] = VALIDATION_CONFIG.alphas,
    expected_n_items: int = VALIDATION_CONFIG.n_items,
) -> dict[str, Path]:
    """Validate exhaustive small-instance rows and rebuild their artifacts.

    Formal-sized inputs are additionally bound to the deterministic sample-ID
    range implied by the declared split.  The outputs are a coverage CSV and
    LaTeX table plus geometry and active-margin figures in PDF and PNG formats.
    """
    raw_path = Path(raw_path)
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    expected_ids = None
    if (
        expected_n_test == VALIDATION_CONFIG.n_test
        and expected_alphas == VALIDATION_CONFIG.alphas
        and expected_n_items == VALIDATION_CONFIG.n_items
    ):
        start = VALIDATION_CONFIG.n_train + VALIDATION_CONFIG.n_calibration
        expected_ids = tuple(range(start, start + VALIDATION_CONFIG.n_test))
    frame = validate_validation_frame(
        pd.read_csv(raw_path), expected_n_test=expected_n_test,
        expected_alphas=expected_alphas, expected_n_items=expected_n_items,
        expected_sample_ids=expected_ids,
    )
    output_root = Path(output_root)
    tables = output_root / "tables"
    figures = output_root / "figures"
    paths = {
        "coverage_csv": tables / "validation_coverage.csv",
        "coverage_tex": tables / "validation_coverage.tex",
        "geometry_pdf": figures / "section6_geometry.pdf",
        "geometry_png": figures / "section6_geometry.png",
        "active_margin_pdf": figures / "validation_active_margin.pdf",
        "active_margin_png": figures / "validation_active_margin.png",
    }
    coverage = aggregate_validation_coverage(frame)
    tables.mkdir(parents=True, exist_ok=True)
    temporary_csv = paths["coverage_csv"].with_name(".validation_coverage.csv.tmp")
    coverage.to_csv(temporary_csv, index=False, float_format="%.3f")
    os.replace(temporary_csv, paths["coverage_csv"])
    _write_table_tex(coverage, paths["coverage_tex"])
    plot_section6_geometry(paths["geometry_pdf"], paths["geometry_png"])
    plot_validation_active_margin(frame, expected_alphas, paths["active_margin_pdf"], paths["active_margin_png"])
    return paths


def aggregate_performance(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute full-precision regret and decision-change summaries by method.

    Mean, 0.95 quantile, and 0.95 CVaR are calculated from all held-out contexts.
    Mean regret certificates are reported only for the two SPO+ refinement
    methods because the Cost-RO rows store a robust cost objective instead.
    """
    rows: list[dict[str, object]] = []
    for method in METHOD_NAMES:
        subset = frame[frame["method"] == method]
        if subset.empty:
            raise ValueError(f"performance rows are missing method {method}")
        metrics = summary_metrics(subset["realized_regret"].to_numpy(dtype=float))
        certificate = (
            float(subset["certificate"].to_numpy(dtype=float).mean())
            if method.startswith("SPO+")
            else np.nan
        )
        rows.append({
            "Method": method, **metrics, "Mean Certificate": certificate,
            "Change Rate": float(subset["decision_change"].mean()),
        })
    return pd.DataFrame(rows, columns=PERFORMANCE_COLUMNS)


def write_performance_table_tex(table: pd.DataFrame, path: Path) -> None:
    """Validate ordering and atomically write the formatted performance table."""
    if tuple(table.columns) != PERFORMANCE_COLUMNS or list(table["Method"]) != list(METHOD_NAMES):
        raise ValueError("performance table order or columns are inconsistent")
    display_names = {
        "Nominal PTO": "Nominal",
        "SPO+ Pure RR": "Pure RR",
        "SPO+ Continuous RR": "Continuous RR",
        "Conformal Residual-L2 Cost-RO": r"Residual-$\ell_2$ RO",
        "Conformal Box Cost-RO": "Box RO",
        "KNN-Ellipsoid Cost-RO": "KNN RO",
    }
    rows = []
    for _, row in table.iterrows():
        rows.append(
            f"{display_names[str(row['Method'])]} & {float(row['Mean']):.3f} & "
            f"{float(row['Q95']):.3f} & {float(row['CVaR95']):.3f} & "
            f"{float(row['Change Rate']):.3f} \\\\"
        )
    latex = "\n".join([
        r"\begin{table}[t]", r"\centering", r"\footnotesize",
        r"\setlength{\tabcolsep}{2.6pt}", r"\renewcommand{\arraystretch}{0.96}",
        r"\caption{Decision performance at $\alpha=0.10$; lower regret is better. Change denotes the decision-change rate.}",
        r"\label{tab:performance_main}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Method & Mean & Q95 & CVaR95 & Change \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(latex, encoding="utf-8")
    os.replace(temporary, path)


def build_performance_artifacts(
    *, raw_path: Path = PERFORMANCE_OUTPUT_ROOT / "raw" / "performance.csv",
    output_root: Path = PERFORMANCE_OUTPUT_ROOT, expected_n_test: int = MAIN_CONFIG.n_test,
    expected_n_items: int = MAIN_CONFIG.n_items,
    expected_sample_ids: tuple[int, ...] | None = None,
    expected_predictor: str | None = None,
) -> dict[str, Path]:
    """Validate main comparison rows and rebuild performance artifacts.

    Formal-sized inputs are checked against deterministic sample IDs and the
    configured predictor.  Outputs include full-precision summary CSV data, a
    formatted LaTeX table, and empirical regret-quantile figures in PDF and PNG.
    """
    raw_path = Path(raw_path)
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    if expected_sample_ids is None and expected_n_test == MAIN_CONFIG.n_test and expected_n_items == MAIN_CONFIG.n_items:
        start = MAIN_CONFIG.n_train + MAIN_CONFIG.n_calibration
        expected_sample_ids = tuple(range(start, start + MAIN_CONFIG.n_test))
        expected_predictor = MAIN_CONFIG.predictor
    frame = validate_performance_frame(
        pd.read_csv(raw_path), expected_n_test=expected_n_test,
        expected_n_items=expected_n_items, expected_sample_ids=expected_sample_ids,
        expected_predictor=expected_predictor,
    )
    root = Path(output_root)
    paths = {
        "performance_csv": root / "tables" / "performance_main.csv",
        "performance_tex": root / "tables" / "performance_main.tex",
        "quantiles_pdf": root / "figures" / "performance_quantiles.pdf",
        "quantiles_png": root / "figures" / "performance_quantiles.png",
    }
    table = aggregate_performance(frame)
    paths["performance_csv"].parent.mkdir(parents=True, exist_ok=True)
    temporary = paths["performance_csv"].with_name(".performance_main.csv.tmp")
    table.to_csv(temporary, index=False, float_format="%.3f", na_rep="--")
    os.replace(temporary, paths["performance_csv"])
    write_performance_table_tex(table, paths["performance_tex"])
    plot_performance_quantiles(frame, paths["quantiles_pdf"], paths["quantiles_png"])
    return paths


def _parser() -> argparse.ArgumentParser:
    """Build CLI controls for selecting an artifact family and input paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--validation-only", action="store_true", help="build only validation artifacts")
    group.add_argument("--performance-only", action="store_true", help="build only performance artifacts")
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--output-root", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Validate the requested raw evidence and report each generated artifact."""
    arguments = _parser().parse_args(argv)
    if arguments.performance_only:
        raw = arguments.raw or PERFORMANCE_OUTPUT_ROOT / "raw" / "performance.csv"
        root = arguments.output_root or PERFORMANCE_OUTPUT_ROOT
        outputs = build_performance_artifacts(raw_path=raw, output_root=root)
    else:
        raw = arguments.raw or OUTPUT_ROOT / "raw" / "validation.csv"
        root = arguments.output_root or OUTPUT_ROOT
        outputs = build_validation_artifacts(raw_path=raw, output_root=root)
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
