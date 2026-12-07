"""Validate and report parameter- versus decision-regret coverage.

This module produces the supplementary evidence in
``tab:set_coverage_comparison`` and ``tab:set_certificate_scale``.  It keeps
two distinct events explicit: membership of the realized objective vector in
an uncertainty set, and coverage of realized decision regret by that set's
method-specific certificate.  The former must imply the latter, but the events
need not have the same empirical frequency.

Before aggregation, the validator reconstructs both events from primitive
scores and certificates, checks the complete method/alpha/test grid, and
enforces solver and KNN covariance diagnostics.  Coverage rates and certificate
quantiles are fixed-split descriptive summaries, not conditional-coverage or
statistical-significance claims.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

from .config import GLOBAL_SEED


SET_COVERAGE_METHODS = (
    "SPO+ CRS",
    "Residual-L2 Cost-RO",
    "Contextual Box Cost-RO",
    "KNN-Ellipsoid Cost-RO",
)
SET_COVERAGE_ALPHAS = (0.05, 0.10, 0.20, 0.30, 0.40)
BOOLEAN_COLUMNS = (
    "support_covered",
    "parameter_covered",
    "decision_regret_covered",
)
RAW_COLUMNS = (
    "section",
    "seed",
    "alpha",
    "test_index",
    "sample_id",
    "n_items",
    "predictor",
    "method",
    "eta",
    "set_score",
    "support_upper",
    "true_cost_max",
    "support_covered",
    "parameter_covered",
    "decision_rule",
    "realized_regret",
    "regret_certificate",
    "decision_regret_covered",
    "certificate_slack",
    "decision_status",
    "decision_gap",
    "decision_residual",
    "decision_runtime",
    "certificate_status",
    "certificate_gap",
    "certificate_residual",
    "certificate_runtime",
    "knn_k",
    "covariance_min_eigenvalue",
    "covariance_jitter",
    "certificate_scope",
    "source",
)
TEXT_COLUMNS = {
    "section",
    "predictor",
    "method",
    "decision_rule",
    "decision_status",
    "certificate_status",
    "certificate_scope",
    "source",
}
CONDITIONAL_COLUMNS = {
    "knn_k",
    "covariance_min_eigenvalue",
    "covariance_jitter",
}


def _within(lhs: np.ndarray | pd.Series, rhs: np.ndarray | pd.Series) -> np.ndarray:
    """Evaluate a saved upper-bound event with scale-aware solver tolerance."""
    left = np.asarray(lhs, dtype=float)
    right = np.asarray(rhs, dtype=float)
    return left <= right + 1e-6 * np.maximum(1.0, np.abs(right))


def _expected_grid(
    methods: tuple[str, ...], alphas: tuple[float, ...], n_test: int
) -> pd.MultiIndex:
    """Construct the complete method, miscoverage-level, and test-context grid."""
    return pd.MultiIndex.from_product(
        [methods, alphas, range(n_test)],
        names=("method", "alpha", "test_index"),
    )


def validate_set_coverage_frame(
    frame: pd.DataFrame,
    *,
    expected_n_test: int,
    expected_n_items: int,
    expected_methods: tuple[str, ...] = SET_COVERAGE_METHODS,
    expected_alphas: tuple[float, ...] = SET_COVERAGE_ALPHAS,
    expected_sample_ids: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Return canonical instance-level evidence after a full contract audit.

    The audit verifies schema completeness, unique grid keys, immutable
    experiment metadata, exact Boolean event encodings, finite numeric fields,
    certificate slack, and the defining support/set/certificate inequalities.
    It also checks accepted solver status, gaps and residuals; validates the
    conditional KNN covariance metadata; and enforces threshold monotonicity and
    sample identity across calibration levels.

    Rows are returned in the prescribed method/alpha/test order.  Invalid rows
    are never dropped or imputed before reporting.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("set-coverage results must be a pandas DataFrame")
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"set-coverage results are missing columns: {missing}")
    result = frame.loc[:, RAW_COLUMNS].copy()
    if result.empty:
        raise ValueError("set-coverage results must be nonempty")
    if result.drop(columns=list(CONDITIONAL_COLUMNS)).isna().any().any():
        raise ValueError("set-coverage evidence must be complete")
    if result.duplicated(["method", "alpha", "test_index"]).any():
        raise ValueError("set-coverage keys must be unique")

    observed = pd.MultiIndex.from_frame(result[["method", "alpha", "test_index"]])
    expected = _expected_grid(expected_methods, expected_alphas, expected_n_test)
    if len(result) != len(expected) or set(observed) != set(expected):
        raise ValueError("set-coverage method-alpha-test grid is incomplete")
    if set(result["n_items"].astype(int)) != {expected_n_items}:
        raise ValueError("set-coverage item dimension is inconsistent")
    if set(result["seed"].astype(int)) != {GLOBAL_SEED}:
        raise ValueError("set-coverage seed is inconsistent")
    if set(result["section"]) != {"set_coverage"}:
        raise ValueError("set-coverage section tag is inconsistent")
    if set(result["predictor"]) != {"RBF Kernel Ridge"}:
        raise ValueError("set-coverage predictor tag is inconsistent")

    for column in BOOLEAN_COLUMNS:
        if not is_bool_dtype(result[column]):
            raise ValueError(f"{column} must contain stable boolean values")

    numeric_columns = [
        column
        for column in RAW_COLUMNS
        if column not in TEXT_COLUMNS | set(BOOLEAN_COLUMNS) | CONDITIONAL_COLUMNS
    ]
    numeric = result[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("set-coverage numeric evidence must be finite")
    for column in CONDITIONAL_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")

    nonnegative = (
        "eta",
        "set_score",
        "realized_regret",
        "regret_certificate",
        "decision_gap",
        "decision_residual",
        "decision_runtime",
        "certificate_gap",
        "certificate_residual",
        "certificate_runtime",
    )
    if (numeric[list(nonnegative)] < -1e-10).any().any():
        raise ValueError("set-coverage solve evidence must be nonnegative")
    for column in ("seed", "test_index", "sample_id", "n_items"):
        if not np.equal(numeric[column], np.round(numeric[column])).all():
            raise ValueError(f"{column} must contain integer evidence")
    if not np.allclose(
        result["certificate_slack"],
        result["regret_certificate"] - result["realized_regret"],
        rtol=1e-10,
        atol=1e-9,
    ):
        raise ValueError("certificate slack disagrees with its defining values")

    expected_support = result["method"].map(
        {
            "SPO+ CRS": 0.0,
            "Residual-L2 Cost-RO": -1e-6,
            "Contextual Box Cost-RO": -1e-6,
            "KNN-Ellipsoid Cost-RO": -1e-6,
        }
    )
    if expected_support.isna().any() or not np.allclose(
        result["support_upper"], expected_support, rtol=0.0, atol=1e-15
    ):
        raise ValueError("uncertainty-set support bounds are inconsistent")
    support_expected = _within(result["true_cost_max"], result["support_upper"])
    parameter_expected = support_expected & _within(result["set_score"], result["eta"])
    regret_expected = _within(
        result["realized_regret"], result["regret_certificate"]
    )
    if not np.array_equal(
        result["support_covered"].to_numpy(dtype=bool), support_expected
    ):
        raise ValueError("support coverage disagrees with the saved cost evidence")
    if not np.array_equal(
        result["parameter_covered"].to_numpy(dtype=bool), parameter_expected
    ):
        raise ValueError("parameter coverage disagrees with set membership")
    if not np.array_equal(
        result["decision_regret_covered"].to_numpy(dtype=bool), regret_expected
    ):
        raise ValueError("decision-regret coverage disagrees with its certificate")
    if np.any(
        result["parameter_covered"].to_numpy(dtype=bool)
        & ~result["decision_regret_covered"].to_numpy(dtype=bool)
    ):
        raise ValueError("parameter coverage must imply decision-regret coverage")

    if not result["decision_status"].isin(("OPTIMAL", "MARGIN_SKIP")).all():
        raise ValueError("set-coverage contains an unaccepted decision status")
    if not result["certificate_status"].isin(("OPTIMAL", "MARGIN_SKIP")).all():
        raise ValueError("set-coverage contains an unaccepted certificate status")
    if (result[["decision_gap", "certificate_gap"]] > 1e-6).any().any():
        raise ValueError("set-coverage contains a solver gap above tolerance")
    if (result[["decision_residual", "certificate_residual"]] > 1e-6).any().any():
        raise ValueError("set-coverage contains a residual above tolerance")

    knn = result["method"] == "KNN-Ellipsoid Cost-RO"
    if result.loc[knn, list(CONDITIONAL_COLUMNS)].isna().any().any():
        raise ValueError("KNN rows require complete covariance metadata")
    if result.loc[~knn, list(CONDITIONAL_COLUMNS)].notna().any().any():
        raise ValueError("non-KNN rows cannot contain KNN metadata")
    if not np.allclose(result.loc[knn, "knn_k"], 100.0):
        raise ValueError("KNN rows must use k=100")
    minimum = result.loc[knn, "covariance_min_eigenvalue"].to_numpy(dtype=float)
    jitter = result.loc[knn, "covariance_jitter"].to_numpy(dtype=float)
    if np.any(minimum + jitter <= 0.0):
        raise ValueError("KNN covariance remains nonpositive after jitter")
    if np.any((minimum >= 1e-10) & (jitter != 0.0)) or np.any(
        (minimum < 1e-10) & (jitter <= 0.0)
    ):
        raise ValueError("KNN covariance jitter branch is inconsistent")

    expected_rules = result["method"].map(
        {
            "SPO+ CRS": "Continuous RR",
            "Residual-L2 Cost-RO": "Cost-RO",
            "Contextual Box Cost-RO": "Cost-RO",
            "KNN-Ellipsoid Cost-RO": "Cost-RO",
        }
    )
    if not (result["decision_rule"] == expected_rules).all():
        raise ValueError("method-specific decision rules are inconsistent")
    baseline = result["method"] != "SPO+ CRS"
    if not (result.loc[baseline, "decision_status"] == "OPTIMAL").all():
        raise ValueError("Cost-RO decisions require OPTIMAL status")
    if not (result.loc[baseline, "certificate_status"] == "OPTIMAL").all():
        raise ValueError("baseline regret certificates require OPTIMAL status")

    for (_, test_index), group in result.groupby(
        ["method", "test_index"], sort=False
    ):
        if group["sample_id"].nunique() != 1:
            raise ValueError(f"sample identity changes across alpha at test {test_index}")
        if not np.allclose(
            group["set_score"], float(group["set_score"].iloc[0]), rtol=0.0, atol=1e-10
        ):
            raise ValueError("set score must be invariant across alpha")
        ordered = group.sort_values("alpha", kind="mergesort")
        if np.any(np.diff(ordered["eta"].to_numpy(dtype=float)) > 1e-10):
            raise ValueError("conformal thresholds must be nonincreasing in alpha")
    for (_, alpha), group in result.groupby(["method", "alpha"], sort=False):
        if group["eta"].nunique() != 1:
            raise ValueError(f"method {group['method'].iloc[0]} alpha {alpha} has multiple thresholds")

    sample_map = (
        result.drop_duplicates("test_index")
        .sort_values("test_index", kind="mergesort")["sample_id"]
        .astype(int)
    )
    if sample_map.nunique() != expected_n_test:
        raise ValueError("sample IDs must uniquely identify test observations")
    if expected_sample_ids is not None and tuple(sample_map) != expected_sample_ids:
        raise ValueError("sample IDs do not match the expected test split")

    order = {method: index for index, method in enumerate(expected_methods)}
    result["_method_order"] = result["method"].map(order)
    return (
        result.sort_values(
            ["_method_order", "alpha", "test_index"], kind="mergesort"
        )
        .drop(columns="_method_order")
        .reset_index(drop=True)
    )


def aggregate_set_coverage(
    frame: pd.DataFrame,
    *,
    alphas: tuple[float, ...] = SET_COVERAGE_ALPHAS,
    decimals: int = 3,
) -> pd.DataFrame:
    """Return paired empirical coverage rates for every method and alpha.

    Each cell is ``parameter coverage / decision-regret coverage`` over the
    fixed test population, preserving the conceptual distinction between set
    membership and the downstream certificate event.
    """
    rows: list[dict[str, object]] = []
    for method in SET_COVERAGE_METHODS:
        row: dict[str, object] = {"Method": method}
        for alpha in alphas:
            subset = frame[
                (frame["method"] == method)
                & np.isclose(frame["alpha"], alpha, rtol=0.0, atol=1e-12)
            ]
            if subset.empty:
                raise ValueError("coverage aggregation requires the complete method-alpha grid")
            row[f"{alpha:.2f}"] = (
                f"{subset['parameter_covered'].mean():.{decimals}f}/"
                f"{subset['decision_regret_covered'].mean():.{decimals}f}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_certificate_scale(frame: pd.DataFrame) -> pd.DataFrame:
    """Return median and 95th-percentile certificate magnitudes.

    These empirical quantiles expose how conservative each method-specific
    full-set regret certificate is, complementing the paired coverage rates.
    """
    rows: list[dict[str, object]] = []
    for method in SET_COVERAGE_METHODS:
        row: dict[str, object] = {"Method": method}
        for alpha in SET_COVERAGE_ALPHAS:
            values = frame.loc[
                (frame["method"] == method)
                & np.isclose(frame["alpha"], alpha, rtol=0.0, atol=1e-12),
                "regret_certificate",
            ].to_numpy(dtype=float)
            if values.size == 0:
                raise ValueError("certificate aggregation requires the complete method-alpha grid")
            row[f"{alpha:.2f}"] = (
                f"{np.quantile(values, 0.50):.3f}/{np.quantile(values, 0.95):.3f}"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _latex_method(method: str) -> str:
    """Map raw method identifiers to stable manuscript display labels."""
    return {
        "SPO+ CRS": r"SPO+ CRS",
        "Residual-L2 Cost-RO": r"Residual-$\ell_2$",
        "Contextual Box Cost-RO": r"Contextual box",
        "KNN-Ellipsoid Cost-RO": r"KNN--ellipsoid",
    }[method]


def _write_tex(
    table: pd.DataFrame,
    path: Path,
    *,
    caption: str,
    label: str,
    header_note: str,
) -> None:
    """Render one checked fixed-order table through an atomic text replacement."""
    columns = [f"{alpha:.2f}" for alpha in SET_COVERAGE_ALPHAS]
    if list(table.columns) != ["Method", *columns]:
        raise ValueError("set-coverage table columns are inconsistent")
    if list(table["Method"]) != list(SET_COVERAGE_METHODS):
        raise ValueError("set-coverage method order is inconsistent")
    body = [
        _latex_method(str(row["Method"]))
        + " & "
        + " & ".join(str(row[column]) for column in columns)
        + r" \\"
        for _, row in table.iterrows()
    ]
    latex = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\begin{tabular}{@{}lccccc@{}}",
            r"\toprule",
            r"Method & $\alpha=.05$ & $\alpha=.10$ & $\alpha=.20$ & $\alpha=.30$ & $\alpha=.40$ \\",
            rf"\multicolumn{{6}}{{c}}{{\footnotesize {header_note}}} \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(latex, encoding="utf-8")
    os.replace(temporary, output)


def build_set_coverage_tables(
    frame: pd.DataFrame, *, output_root: Path
) -> dict[str, Path]:
    """Build coverage and certificate-scale CSV/LaTeX artifacts.

    ``frame`` is expected to have passed :func:`validate_set_coverage_frame`;
    aggregation still requires every method-alpha group to be present.  The
    returned mapping records all four derived files.
    """
    coverage = aggregate_set_coverage(frame)
    certificates = aggregate_certificate_scale(frame)
    table_root = Path(output_root) / "tables"
    table_root.mkdir(parents=True, exist_ok=True)
    paths = {
        "coverage_csv": table_root / "set_coverage_comparison.csv",
        "coverage_tex": table_root / "set_coverage_comparison.tex",
        "certificate_csv": table_root / "set_certificate_scale.csv",
        "certificate_tex": table_root / "set_certificate_scale.tex",
    }
    for table, key in (
        (coverage, "coverage_csv"),
        (certificates, "certificate_csv"),
    ):
        output = paths[key]
        temporary = output.with_name(f".{output.name}.tmp")
        table.to_csv(temporary, index=False)
        os.replace(temporary, output)
    _write_tex(
        coverage,
        paths["coverage_tex"],
        caption=(
            "Marginal parameter coverage and decision-regret coverage across "
            "uncertainty sets."
        ),
        label="tab:set_coverage_comparison",
        header_note="Each entry reports parameter coverage / decision-regret coverage.",
    )
    _write_tex(
        certificates,
        paths["certificate_tex"],
        caption=(
            "Scale of the method-specific regret certificates across uncertainty sets."
        ),
        label="tab:set_certificate_scale",
        header_note="Each entry reports the median / 95th percentile.",
    )
    return paths
