"""Validate and report the fixed-split predictor comparison.

The table associated with ``tab:prediction_quality`` compares prediction RMSE,
realized decision regret, complete active-piece counts, and the margin early
exit across five predictors.  Reporting is deliberately downstream of the
experiment: it checks balanced method/test grids and paired geometric evidence
before computing any statistic.

All entries are descriptive summaries of the same fixed test split.  The
module does not interpret RMSE as a causal explanation of regret, and it does
not add confidence intervals or significance claims.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


PREDICTOR_ORDER = (
    "Ridge",
    "Polynomial KRR",
    "RBF KRR",
    "MLP",
    "Random Forest",
)

METHOD_ORDER = (
    "Nominal PTO",
    "SPO+ Pure RR",
    "SPO+ Continuous RR",
)

RAW_COLUMNS = (
    "predictor",
    "method",
    "test_rmse",
    "realized_regret",
    "active_piece_count_complete",
    "margin_skip",
)

TABLE_COLUMNS = (
    "Predictor",
    "Test RMSE",
    "Nominal Mean Regret",
    "Pure RR Mean Regret",
    "Continuous RR Mean Regret",
    "Mean Active Pieces",
    "Margin-Skip Rate",
)


def _coerce_boolean(series: pd.Series, *, name: str) -> pd.Series:
    """Return a strict Boolean series from standard memory or CSV encodings."""
    if series.dtype == bool:
        return series.astype(bool)
    normalized = series.map(
        lambda value: (
            value
            if isinstance(value, (bool, np.bool_))
            else str(value).strip().lower()
        )
    )
    mapping = {
        True: True,
        False: False,
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    if not normalized.isin(mapping).all():
        raise ValueError(f"{name} must contain Boolean values")
    return normalized.map(mapping).astype(bool)


def _validate_raw_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return reporting evidence after enforcing the predictor-table contract.

    Every predictor must have a balanced population for Nominal PTO, Pure RR,
    and Continuous RR, with one common test RMSE.  The two refinements must
    agree context by context on complete active-piece counts and margin-skip
    flags because those quantities depend on shared calibrated geometry, not on
    the refinement domain.  When test indices are present, duplicate and
    mismatched grids are rejected explicitly.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"prediction-quality rows are missing columns: {missing}")
    if frame.empty:
        raise ValueError("prediction-quality rows are empty")

    result = frame.copy()
    if result[list(RAW_COLUMNS)].isna().any().any():
        raise ValueError("prediction-quality reporting columns must be nonmissing")
    if set(result["predictor"]) != set(PREDICTOR_ORDER):
        raise ValueError("prediction-quality rows must contain exactly the five predictors")
    if set(result["method"]) != set(METHOD_ORDER):
        raise ValueError("prediction-quality rows must contain exactly the three methods")

    numeric_columns = (
        "test_rmse",
        "realized_regret",
        "active_piece_count_complete",
    )
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="raise")
        if not np.isfinite(result[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{column} must be finite")
    if (result["test_rmse"] < 0.0).any():
        raise ValueError("test_rmse must be nonnegative")
    if (result["realized_regret"] < -1e-10).any():
        raise ValueError("realized_regret must be nonnegative")
    counts = result["active_piece_count_complete"].to_numpy(dtype=float)
    if np.any(counts < 0.0) or not np.equal(counts, np.round(counts)).all():
        raise ValueError("active_piece_count_complete must contain nonnegative integers")
    result["margin_skip"] = _coerce_boolean(result["margin_skip"], name="margin_skip")

    for predictor in PREDICTOR_ORDER:
        subset = result[result["predictor"] == predictor]
        if "test_index" in result.columns and subset.duplicated(
            ["method", "test_index"]
        ).any():
            raise ValueError(f"{predictor} has duplicate method/test-index rows")
        method_counts = subset.groupby("method", sort=False).size()
        if (
            set(method_counts.index) != set(METHOD_ORDER)
            or method_counts.nunique() != 1
        ):
            raise ValueError(f"{predictor} does not have a balanced method grid")
        rmse = subset["test_rmse"].to_numpy(dtype=float)
        if not np.allclose(rmse, rmse[0], rtol=1e-12, atol=1e-12):
            raise ValueError(f"{predictor} has inconsistent test_rmse values")

        pure = subset[subset["method"] == "SPO+ Pure RR"]
        continuous = subset[subset["method"] == "SPO+ Continuous RR"]
        if "test_index" in result.columns:
            pure = pure.sort_values("test_index", kind="mergesort")
            continuous = continuous.sort_values("test_index", kind="mergesort")
        pure = pure.reset_index(drop=True)
        continuous = continuous.reset_index(drop=True)
        if not np.array_equal(
            pure["active_piece_count_complete"].to_numpy(dtype=int),
            continuous["active_piece_count_complete"].to_numpy(dtype=int),
        ):
            raise ValueError(
                f"{predictor} has inconsistent complete active-piece counts"
            )
        if not np.array_equal(
            pure["margin_skip"].to_numpy(dtype=bool),
            continuous["margin_skip"].to_numpy(dtype=bool),
        ):
            raise ValueError(f"{predictor} has inconsistent margin-skip evidence")

        if "test_index" in result.columns:
            identifiers = {
                method: tuple(
                    subset.loc[subset["method"] == method, "test_index"]
                    .sort_values(kind="mergesort")
                    .tolist()
                )
                for method in METHOD_ORDER
            }
            if len(set(identifiers.values())) != 1:
                raise ValueError(f"{predictor} has inconsistent test-index grids")
    return result


def aggregate_prediction_quality(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate validated rows into the fixed five-predictor table.

    RMSE is the predictor-level value saved on each row; decision regret and
    complete active-piece count are arithmetic means over test contexts, and
    the margin-skip entry is the empirical fraction of exact early exits.
    Active counts come from the complete uncapped search, independently of the
    cap used to solve the refinement masters.
    """
    validated = _validate_raw_frame(frame)
    rows: list[dict[str, object]] = []
    for predictor in PREDICTOR_ORDER:
        subset = validated[validated["predictor"] == predictor]
        method_rows = {
            method: subset[subset["method"] == method] for method in METHOD_ORDER
        }
        geometry = method_rows["SPO+ Pure RR"]
        rows.append(
            {
                "Predictor": predictor,
                "Test RMSE": float(subset["test_rmse"].iloc[0]),
                "Nominal Mean Regret": float(
                    method_rows["Nominal PTO"]["realized_regret"].mean()
                ),
                "Pure RR Mean Regret": float(
                    method_rows["SPO+ Pure RR"]["realized_regret"].mean()
                ),
                "Continuous RR Mean Regret": float(
                    method_rows["SPO+ Continuous RR"]["realized_regret"].mean()
                ),
                "Mean Active Pieces": float(
                    geometry["active_piece_count_complete"].mean()
                ),
                "Margin-Skip Rate": float(geometry["margin_skip"].mean()),
            }
        )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def write_prediction_quality_table_tex(table: pd.DataFrame, path: Path) -> None:
    """Write the checked table in manuscript order with compact display labels.

    A sibling temporary file is atomically replaced only after the complete
    LaTeX source has been produced.
    """
    if tuple(table.columns) != TABLE_COLUMNS:
        raise ValueError("prediction-quality table columns are inconsistent")
    if list(table["Predictor"]) != list(PREDICTOR_ORDER):
        raise ValueError("prediction-quality predictor order is inconsistent")

    display_names = {
        "Ridge": "Ridge",
        "Polynomial KRR": "Poly. KRR",
        "RBF KRR": "RBF KRR",
        "MLP": "MLP",
        "Random Forest": "Random forest",
    }
    body = []
    for _, row in table.iterrows():
        body.append(
            f"{display_names[str(row['Predictor'])]} & "
            f"{float(row['Test RMSE']):.2f} & "
            f"{float(row['Nominal Mean Regret']):.2f} & "
            f"{float(row['Pure RR Mean Regret']):.2f} & "
            f"{float(row['Continuous RR Mean Regret']):.2f} & "
            f"{float(row['Mean Active Pieces']):.2f} & "
            f"{100.0 * float(row['Margin-Skip Rate']):.2f} \\\\"
        )
    latex = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{5pt}",
            r"\caption{Prediction quality, decision regret, and refinement geometry. Active counts use the complete uncapped search; refinement uses at most 150 pieces. Lower values are better except for the skip rate.}",
            r"\label{tab:prediction_quality}",
            r"\begin{tabular}{@{}lrrrrrr@{}}",
            r"\toprule",
            r"Predictor & RMSE & Nominal & Pure RR & Continuous RR & Active & Skip (\%) \\",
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


def build_prediction_quality_table(
    frame: pd.DataFrame,
    *,
    output_root: Path,
) -> dict[str, Path]:
    """Validate, aggregate, and write machine-readable and LaTeX tables.

    The returned paths identify the two equivalent views of the same fixed
    statistics; neither file is written from unvalidated instance-level rows.
    """
    table = aggregate_prediction_quality(frame)
    tables = Path(output_root) / "tables"
    csv_path = tables / "prediction_quality.csv"
    tex_path = tables / "prediction_quality.tex"
    tables.mkdir(parents=True, exist_ok=True)

    temporary_csv = csv_path.with_name(f".{csv_path.name}.tmp")
    table.to_csv(temporary_csv, index=False, float_format="%.6f")
    os.replace(temporary_csv, csv_path)
    write_prediction_quality_table_tex(table, tex_path)
    return {"table_csv": csv_path, "table_tex": tex_path}
