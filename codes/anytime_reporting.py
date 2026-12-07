"""Validate and publish evidence from the certified anytime-prefix experiment.

The rows handled here are the computational audit of the gap-ordered truncation
guarantee in Corollary ``cor:gap-ordered-truncation`` of the paper.  Before any
summary is produced, the validator checks the full context/domain/budget grid,
the lower- and upper-bound identities, exact-certification flags, solver
diagnostics, and monotonicity properties that the certificate requires.

Reported rates and empirical quantiles summarize the fixed test population;
they are descriptive computational evidence, not confidence intervals or
additional probabilistic guarantees.  Tables and figures are written
atomically so an interrupted reporting run cannot replace a valid artifact
with a partial file.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import GLOBAL_SEED


ANYTIME_DOMAINS = ("Pure RR", "Continuous RR")
ANYTIME_BUDGETS = (1, 5, 10, 25, 50, 100)
ANYTIME_ALPHA = 0.10
ANYTIME_N_TEST = 500
ANYTIME_OUTPUT_ROOT = Path("codes/results/section6_anytime")

RAW_COLUMNS = (
    "seed",
    "alpha",
    "test_index",
    "sample_id",
    "domain",
    "requested_K",
    "effective_K",
    "tie_expansion",
    "tau",
    "total_active_count",
    "full_set_reached",
    "R_tau",
    "B_tau",
    "U_tau",
    "certified_gap_abs",
    "certified_gap_eta",
    "exact_certified",
    "R_star_reference",
    "bound_validation_flags",
    "prefix_search_seconds",
    "solve_seconds",
    "solver_status",
    "solver_gap",
    "residual",
    "iterations",
    "cuts",
)

SUMMARY_COLUMNS = (
    "domain",
    "requested_K",
    "exact_certification_rate",
    "full_set_rate",
    "tie_expansion_rate",
    "median_effective_K",
    "q90_effective_K",
    "median_certified_gap_eta",
    "q90_certified_gap_eta",
    "median_prefix_search_seconds",
    "q90_prefix_search_seconds",
    "median_solve_seconds",
    "q90_solve_seconds",
)

_BOOLEAN_COLUMNS = ("full_set_reached", "exact_certified")
_TEXT_COLUMNS = ("domain", "bound_validation_flags", "solver_status")
_INTEGER_COLUMNS = (
    "seed",
    "test_index",
    "sample_id",
    "requested_K",
    "effective_K",
    "tie_expansion",
    "total_active_count",
    "iterations",
    "cuts",
)
_NONNEGATIVE_COLUMNS = (
    "alpha",
    "requested_K",
    "effective_K",
    "tie_expansion",
    "tau",
    "total_active_count",
    "R_tau",
    "B_tau",
    "U_tau",
    "certified_gap_abs",
    "certified_gap_eta",
    "R_star_reference",
    "prefix_search_seconds",
    "solve_seconds",
    "solver_gap",
    "residual",
    "iterations",
    "cuts",
)


def _scale_tolerance(*values: np.ndarray | pd.Series | float) -> np.ndarray:
    """Return the scale-aware tolerance used to audit saved numeric identities.

    Each entry is ``1e-6`` times the largest of one and the magnitudes being
    compared.  This mirrors the solver-evidence tolerance without weakening
    exact grid, integer, or Boolean checks.
    """
    arrays = np.broadcast_arrays(*(np.asarray(value, dtype=float) for value in values))
    scale = np.ones_like(arrays[0], dtype=float)
    for array in arrays:
        scale = np.maximum(scale, np.abs(array))
    return 1e-6 * scale


def _coerce_boolean(series: pd.Series, *, name: str) -> pd.Series:
    """Parse stable in-memory and ordinary CSV Boolean encodings.

    Only actual Boolean values and the conventional zero/one or true/false
    encodings are accepted; missing or ambiguous strings are rejected rather
    than silently treated as truthy.
    """
    mapping = {
        True: True,
        False: False,
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        1: True,
        0: False,
    }
    normalized = series.map(
        lambda value: (
            value
            if isinstance(value, (bool, np.bool_, int, np.integer))
            else str(value).strip().lower()
        )
    )
    if not normalized.isin(mapping).all():
        raise ValueError(f"{name} must contain Boolean values")
    return normalized.map(mapping).astype(bool)


def _expected_grid(
    *,
    n_test: int,
    domains: tuple[str, ...],
    budgets: tuple[int, ...],
) -> pd.MultiIndex:
    """Construct the complete test-context, domain, and prefix-budget index."""
    return pd.MultiIndex.from_product(
        [range(n_test), domains, budgets],
        names=("test_index", "domain", "requested_K"),
    )


def _validate_normalized_gap(result: pd.DataFrame) -> None:
    """Verify that normalized gaps use one common positive calibration scale.

    The locked raw schema stores both the absolute gap and the gap divided by
    ``eta``, but not ``eta`` itself.  Positive rows therefore imply the common
    scale by their ratio, while exact rows must remain zero in both units.
    """
    absolute = result["certified_gap_abs"].to_numpy(dtype=float)
    normalized = result["certified_gap_eta"].to_numpy(dtype=float)
    zero = absolute <= _scale_tolerance(absolute, 0.0)
    if np.any(np.abs(normalized[zero]) > _scale_tolerance(normalized[zero], 0.0)):
        raise ValueError("zero certified gaps must have zero normalized gaps")

    positive = ~zero
    if not np.any(positive):
        return
    if np.any(normalized[positive] <= 0.0):
        raise ValueError("positive certified gaps require positive normalized gaps")
    implied_eta = absolute[positive] / normalized[positive]
    if (
        not np.all(np.isfinite(implied_eta))
        or np.any(implied_eta <= 0.0)
        or not np.allclose(
            implied_eta,
            float(implied_eta[0]),
            rtol=1e-8,
            atol=1e-10 * max(1.0, abs(float(implied_eta[0]))),
        )
    ):
        raise ValueError("normalized gaps do not use one common positive eta")


def _bound_flags_pass(value: object) -> bool:
    """Recognize a complete passing bound audit.

    The formal runner emits ``PASS`` only after all prescribed named checks
    succeed.  A nonempty JSON mapping is also accepted when every named flag is
    explicitly Boolean and true, allowing the detailed audit representation to
    be validated without weakening the pass condition.
    """
    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "PASS":
            return True
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return False
    if not isinstance(value, dict) or not value:
        return False
    return all(
        isinstance(name, str)
        and bool(name)
        and isinstance(flag, (bool, np.bool_))
        and bool(flag)
        for name, flag in value.items()
    )


def validate_anytime_frame(
    frame: pd.DataFrame,
    *,
    expected_n_test: int = ANYTIME_N_TEST,
    expected_domains: tuple[str, ...] = ANYTIME_DOMAINS,
    expected_budgets: tuple[int, ...] = ANYTIME_BUDGETS,
    expected_seed: int = GLOBAL_SEED,
    expected_alpha: float = ANYTIME_ALPHA,
    expected_sample_ids: tuple[int, ...] | None = None,
) -> pd.DataFrame:
    """Return canonical anytime evidence after enforcing its certificate contract.

    The input must contain exactly one row for every expected test context,
    decision domain, and requested prefix budget.  The audit recomputes
    ``U_tau = max(R_tau, B_tau)``, exact termination, the certified gap, tie
    expansion, and full-prefix status from primitive columns.  It also verifies
    accepted solver status/gap/residual evidence and the required monotonicity
    of effective prefix size and restricted optimum ``R_tau``.

    The returned frame contains the locked raw columns in deterministic order.
    No aggregation is allowed to repair, drop, or impute malformed evidence.
    """
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("anytime results must be a pandas DataFrame")
    if expected_n_test <= 0:
        raise ValueError("expected_n_test must be positive")
    if not expected_domains or len(set(expected_domains)) != len(expected_domains):
        raise ValueError("expected_domains must be nonempty and unique")
    if (
        not expected_budgets
        or tuple(sorted(expected_budgets)) != expected_budgets
        or any(budget <= 0 for budget in expected_budgets)
    ):
        raise ValueError("expected_budgets must be positive and strictly ordered")

    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"anytime results are missing columns: {missing}")
    result = frame.loc[:, RAW_COLUMNS].copy()
    if result.empty:
        raise ValueError("anytime results must be nonempty")
    if result.isna().any().any():
        raise ValueError("anytime evidence must be complete")
    if result.duplicated(["test_index", "domain", "requested_K"]).any():
        raise ValueError("anytime test-domain-budget keys must be unique")

    for column in _BOOLEAN_COLUMNS:
        result[column] = _coerce_boolean(result[column], name=column)
    numeric_columns = [
        column
        for column in RAW_COLUMNS
        if column not in set(_TEXT_COLUMNS) | set(_BOOLEAN_COLUMNS)
    ]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if not np.isfinite(result[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("anytime numeric evidence must be finite")
    for column in _INTEGER_COLUMNS:
        values = result[column].to_numpy(dtype=float)
        if not np.equal(values, np.round(values)).all():
            raise ValueError(f"{column} must contain integer evidence")
        result[column] = values.astype(int)
    if (result[list(_NONNEGATIVE_COLUMNS)] < -1e-10).any().any():
        raise ValueError("anytime numeric evidence must be nonnegative")

    observed = pd.MultiIndex.from_frame(
        result[["test_index", "domain", "requested_K"]]
    )
    expected = _expected_grid(
        n_test=expected_n_test,
        domains=expected_domains,
        budgets=expected_budgets,
    )
    if len(result) != len(expected) or set(observed) != set(expected):
        raise ValueError("anytime test-domain-budget grid is incomplete")
    if set(result["seed"]) != {int(expected_seed)}:
        raise ValueError("anytime seed is inconsistent")
    if not np.allclose(
        result["alpha"], expected_alpha, rtol=0.0, atol=1e-12
    ):
        raise ValueError("anytime alpha is inconsistent")

    sample_ids = (
        tuple(7000 + index for index in range(expected_n_test))
        if expected_sample_ids is None
        else tuple(int(value) for value in expected_sample_ids)
    )
    if len(sample_ids) != expected_n_test or len(set(sample_ids)) != expected_n_test:
        raise ValueError("expected_sample_ids must uniquely cover the test split")
    expected_id = result["test_index"].map(dict(enumerate(sample_ids)))
    if not np.array_equal(
        result["sample_id"].to_numpy(dtype=int),
        expected_id.to_numpy(dtype=int),
    ):
        raise ValueError("sample IDs do not match test indices")

    requested = result["requested_K"].to_numpy(dtype=int)
    effective = result["effective_K"].to_numpy(dtype=int)
    total = result["total_active_count"].to_numpy(dtype=int)
    if np.any(total <= 0):
        raise ValueError("total active-piece counts must be positive")
    expected_minimum = np.minimum(requested, total)
    if np.any(effective < expected_minimum) or np.any(effective > total):
        raise ValueError("effective K is inconsistent with the requested prefix")
    expected_expansion = effective - expected_minimum
    if not np.array_equal(
        result["tie_expansion"].to_numpy(dtype=int), expected_expansion
    ):
        raise ValueError("tie expansion disagrees with effective K")
    full_expected = effective == total
    if not np.array_equal(
        result["full_set_reached"].to_numpy(dtype=bool), full_expected
    ):
        raise ValueError("full-set flags disagree with effective K")

    r_tau = result["R_tau"].to_numpy(dtype=float)
    b_tau = result["B_tau"].to_numpy(dtype=float)
    u_tau = result["U_tau"].to_numpy(dtype=float)
    r_star = result["R_star_reference"].to_numpy(dtype=float)
    expected_upper = np.maximum(r_tau, b_tau)
    if np.any(np.abs(u_tau - expected_upper) > _scale_tolerance(u_tau, expected_upper)):
        raise ValueError("U_tau must equal max(R_tau, B_tau)")

    exact_expected = full_expected | (
        b_tau <= r_tau + _scale_tolerance(b_tau, r_tau)
    )
    if not np.array_equal(
        result["exact_certified"].to_numpy(dtype=bool), exact_expected
    ):
        raise ValueError("exact-certification flags disagree with the bound")
    if np.any(r_tau > r_star + _scale_tolerance(r_tau, r_star)):
        raise ValueError("R_tau exceeds the full reference")
    if np.any(r_star > u_tau + _scale_tolerance(r_star, u_tau)):
        raise ValueError("U_tau falls below the full reference")
    if np.any(
        np.abs(r_tau[full_expected] - r_star[full_expected])
        > _scale_tolerance(r_tau[full_expected], r_star[full_expected])
    ):
        raise ValueError("a full prefix must reproduce the full reference")

    gap_expected = np.where(exact_expected, 0.0, np.maximum(0.0, u_tau - r_tau))
    saved_gap = result["certified_gap_abs"].to_numpy(dtype=float)
    if np.any(
        np.abs(saved_gap - gap_expected)
        > _scale_tolerance(saved_gap, gap_expected)
    ):
        raise ValueError("certified absolute gaps disagree with the anytime bound")
    _validate_normalized_gap(result)

    if not result["bound_validation_flags"].map(_bound_flags_pass).all():
        raise ValueError("bound-validation flags must contain only passing checks")
    if not result["solver_status"].isin(("OPTIMAL", "MARGIN_SKIP")).all():
        raise ValueError("anytime results contain an unaccepted solver status")
    if (result[["solver_gap", "residual"]] > 1e-6).any().any():
        raise ValueError("anytime solver evidence exceeds tolerance")

    domain_order = {domain: index for index, domain in enumerate(expected_domains)}
    result["_domain_order"] = result["domain"].map(domain_order)
    result = result.sort_values(
        ["test_index", "_domain_order", "requested_K"], kind="mergesort"
    ).reset_index(drop=True)
    for (test_index, domain), group in result.groupby(
        ["test_index", "domain"], sort=False
    ):
        if group["total_active_count"].nunique() != 1:
            raise ValueError(
                f"active count changes across budgets for test {test_index}, {domain}"
            )
        if not np.allclose(
            group["R_star_reference"],
            float(group["R_star_reference"].iloc[0]),
            rtol=1e-10,
            atol=1e-9,
        ):
            raise ValueError(
                f"full reference changes across budgets for test {test_index}, {domain}"
            )
        effective_values = group["effective_K"].to_numpy(dtype=int)
        if np.any(np.diff(effective_values) < 0):
            raise ValueError("effective K must be nondecreasing across requested budgets")
        r_values = group["R_tau"].to_numpy(dtype=float)
        if np.any(
            r_values[:-1]
            > r_values[1:] + _scale_tolerance(r_values[:-1], r_values[1:])
        ):
            raise ValueError("R_tau must be nondecreasing across requested budgets")
    return result.drop(columns="_domain_order").loc[:, RAW_COLUMNS]


def aggregate_anytime_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive evidence for every available domain-budget group.

    Rates are empirical fractions over test contexts.  Prefix sizes,
    normalized certified gaps, and the separately recorded search and solve
    times are summarized by their median and 90th empirical percentile.
    """
    missing = [column for column in RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"anytime aggregation is missing columns: {missing}")
    rows: list[dict[str, object]] = []
    for domain in ANYTIME_DOMAINS:
        for budget in ANYTIME_BUDGETS:
            subset = frame[
                (frame["domain"] == domain) & (frame["requested_K"] == budget)
            ]
            if subset.empty:
                continue
            rows.append(
                {
                    "domain": domain,
                    "requested_K": budget,
                    "exact_certification_rate": float(
                        subset["exact_certified"].astype(bool).mean()
                    ),
                    "full_set_rate": float(
                        subset["full_set_reached"].astype(bool).mean()
                    ),
                    "tie_expansion_rate": float(
                        (subset["tie_expansion"].astype(int) > 0).mean()
                    ),
                    "median_effective_K": float(
                        subset["effective_K"].quantile(0.50)
                    ),
                    "q90_effective_K": float(
                        subset["effective_K"].quantile(0.90)
                    ),
                    "median_certified_gap_eta": float(
                        subset["certified_gap_eta"].quantile(0.50)
                    ),
                    "q90_certified_gap_eta": float(
                        subset["certified_gap_eta"].quantile(0.90)
                    ),
                    "median_prefix_search_seconds": float(
                        subset["prefix_search_seconds"].quantile(0.50)
                    ),
                    "q90_prefix_search_seconds": float(
                        subset["prefix_search_seconds"].quantile(0.90)
                    ),
                    "median_solve_seconds": float(
                        subset["solve_seconds"].quantile(0.50)
                    ),
                    "q90_solve_seconds": float(
                        subset["solve_seconds"].quantile(0.90)
                    ),
                }
            )
    result = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if result.empty:
        raise ValueError("anytime aggregation requires at least one domain-budget group")
    return result


def aggregate_first_exact_budget(frame: pd.DataFrame) -> pd.DataFrame:
    """Tabulate the first requested grid budget that certifies each context.

    The category is based on the requested budget, not the tie-expanded
    effective prefix.  Contexts that remain uncertified at the largest budget
    are retained in an explicit right-censored category.
    """
    missing = [
        column
        for column in ("test_index", "domain", "requested_K", "exact_certified")
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(f"first-exact aggregation is missing columns: {missing}")
    budgets = tuple(
        int(value) for value in sorted(frame["requested_K"].unique().tolist())
    )
    rows: list[dict[str, object]] = []
    for domain in ANYTIME_DOMAINS:
        subset = frame[frame["domain"] == domain]
        if subset.empty:
            continue
        first: list[int | None] = []
        for _, group in subset.groupby("test_index", sort=True):
            exact = group[group["exact_certified"].astype(bool)]
            first.append(
                None if exact.empty else int(exact["requested_K"].min())
            )
        n_instances = len(first)
        for budget in budgets:
            count = sum(value == budget for value in first)
            rows.append(
                {
                    "domain": domain,
                    "first_requested_grid_budget": str(budget),
                    "count": count,
                    "rate": count / n_instances,
                }
            )
        count = sum(value is None for value in first)
        rows.append(
            {
                "domain": domain,
                "first_requested_grid_budget": f">{max(budgets)}",
                "count": count,
                "rate": count / n_instances,
            }
        )
    result = pd.DataFrame(
        rows,
        columns=("domain", "first_requested_grid_budget", "count", "rate"),
    )
    if result.empty:
        raise ValueError("first-exact aggregation requires at least one domain")
    return result


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    """Write a CSV through a sibling temporary file and atomic replacement."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    frame.to_csv(temporary, index=False, float_format="%.10g")
    os.replace(temporary, output)


def _atomic_text(text: str, path: Path) -> None:
    """Write UTF-8 text through a sibling temporary file and atomic replacement."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, output)


def write_anytime_summary_tex(summary: pd.DataFrame, path: Path) -> None:
    """Render the checked budget summary as the paper-ready LaTeX table.

    The function accepts only the fixed reporting schema, preserving the
    distinction between requested and effective prefix sizes and between
    prefix-search and robust-solve runtimes.
    """
    if tuple(summary.columns) != SUMMARY_COLUMNS:
        raise ValueError("anytime summary columns are inconsistent")
    display = {"Pure RR": "Pure RR", "Continuous RR": "Continuous RR"}
    body = []
    for _, row in summary.iterrows():
        domain = str(row["domain"])
        if domain not in display:
            raise ValueError(f"unknown anytime domain: {domain}")
        body.append(
            f"{display[domain]} & {int(row['requested_K'])} & "
            f"{100.0 * float(row['exact_certification_rate']):.1f} & "
            f"{100.0 * float(row['full_set_rate']):.1f} & "
            f"{100.0 * float(row['tie_expansion_rate']):.1f} & "
            f"{float(row['median_effective_K']):.1f}/"
            f"{float(row['q90_effective_K']):.1f} & "
            f"{1000 * float(row['median_prefix_search_seconds']):.3f}/"
            f"{1000 * float(row['q90_prefix_search_seconds']):.3f} & "
            f"{float(row['median_solve_seconds']):.3f}/"
            f"{float(row['q90_solve_seconds']):.3f} \\\\"
        )
    latex = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{4pt}",
            r"\caption{Certified anytime behavior by requested prefix budget $M$. Effective prefix sizes $M_{\mathrm{eff}}$ and runtimes report median/90th percentile; rates are percentages.}",
            r"\label{tab:anytime_summary}",
            r"\begin{tabular}{@{}lrrrrrrr@{}}",
            r"\toprule",
            r"Domain & $M$ & Exact & Full set & Tie exp. & $M_{\mathrm{eff}}$ & Search (ms) & Solve (s) \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    _atomic_text(latex, Path(path))


def write_first_exact_budget_tex(distribution: pd.DataFrame, path: Path) -> None:
    """Render counts and rates for the first certifying requested budget."""
    required = {
        "domain",
        "first_requested_grid_budget",
        "count",
        "rate",
    }
    if set(distribution.columns) != required:
        raise ValueError("first-exact distribution columns are inconsistent")
    categories = tuple(
        distribution.loc[
            distribution["domain"] == distribution["domain"].iloc[0],
            "first_requested_grid_budget",
        ].astype(str)
    )
    rows = []
    for domain in ANYTIME_DOMAINS:
        subset = distribution[distribution["domain"] == domain].set_index(
            "first_requested_grid_budget"
        )
        if subset.empty or set(subset.index.astype(str)) != set(categories):
            continue
        cells = [
            f"{int(subset.loc[category, 'count'])} "
            f"({100.0 * float(subset.loc[category, 'rate']):.1f}\\%)"
            for category in categories
        ]
        rows.append(f"{domain} & " + " & ".join(cells) + r" \\")
    column_spec = "@{}l" + "r" * len(categories) + "@{}"
    header = "Domain & " + " & ".join(
        rf"$M={category}$" if not category.startswith(">") else rf"$M{category}$"
        for category in categories
    ) + r" \\"
    latex = "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering",
            r"\small",
            r"\setlength{\tabcolsep}{4pt}",
            r"\caption{Distribution of the first requested grid budget at which exact certification is obtained. Entries report count (percentage); the final column denotes instances not certified by the largest grid budget.}",
            r"\label{tab:anytime_first_exact}",
            rf"\begin{{tabular}}{{{column_spec}}}",
            r"\toprule",
            header,
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
        ]
    )
    _atomic_text(latex, Path(path))


def _atomic_figure(fig: plt.Figure, pdf_path: Path, png_path: Path) -> None:
    """Save matching vector and raster figures without exposing partial files."""
    pdf = Path(pdf_path)
    png = Path(png_path)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf_tmp = pdf.with_name(f".{pdf.stem}.tmp.pdf")
    png_tmp = png.with_name(f".{png.stem}.tmp.png")
    fig.savefig(pdf_tmp, format="pdf", bbox_inches="tight")
    fig.savefig(png_tmp, format="png", dpi=240, bbox_inches="tight")
    os.replace(pdf_tmp, pdf)
    os.replace(png_tmp, png)


def plot_anytime_certification(
    summary: pd.DataFrame,
    *,
    pdf_path: Path,
    png_path: Path,
) -> None:
    """Plot exact-certification rates and residual certified gaps.

    Panel (a) reports the empirical fraction of contexts satisfying the exact
    stopping condition from ``cor:gap-ordered-truncation``.  Panel (b) reports
    median and 90th-percentile remaining gaps normalized by the common
    calibration threshold; it does not display sampling uncertainty.
    """
    if tuple(summary.columns) != SUMMARY_COLUMNS:
        raise ValueError("anytime summary columns are inconsistent")
    colors = {"Pure RR": "#1f77b4", "Continuous RR": "#d62728"}
    markers = {"Pure RR": "o", "Continuous RR": "s"}
    budgets = tuple(
        int(value) for value in sorted(summary["requested_K"].unique().tolist())
    )
    x_positions = np.arange(len(budgets), dtype=float)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(3.55, 3.85),
        sharex=True,
        constrained_layout=True,
    )
    try:
        for domain in ANYTIME_DOMAINS:
            subset = (
                summary[summary["domain"] == domain]
                .set_index("requested_K")
                .reindex(budgets)
            )
            if subset.isna().any().any():
                raise ValueError(f"anytime summary is incomplete for {domain}")
            axes[0].plot(
                x_positions,
                subset["exact_certification_rate"],
                color=colors[domain],
                marker=markers[domain],
                markersize=3.8,
                linewidth=1.25,
                label=domain,
            )
            axes[1].plot(
                x_positions,
                subset["median_certified_gap_eta"],
                color=colors[domain],
                marker=markers[domain],
                markersize=3.8,
                linewidth=1.25,
                label=f"{domain}, median",
            )
            axes[1].plot(
                x_positions,
                subset["q90_certified_gap_eta"],
                color=colors[domain],
                linestyle="--",
                linewidth=1.15,
                label=f"{domain}, Q90",
            )
        for axis in axes:
            axis.set_xticks(x_positions, [str(value) for value in budgets])
            axis.tick_params(axis="both", labelsize=7, length=2.5)
            axis.grid(axis="y", color="0.88", linewidth=0.55)
            axis.spines[["top", "right"]].set_visible(False)
            axis.margins(x=0.04)
        axes[1].set_xlabel(r"Requested prefix budget $M$", fontsize=8)
        axes[0].set_title("(a) Exact certification", fontsize=8)
        axes[0].set_ylabel("Certification rate", fontsize=8)
        axes[0].set_ylim(-0.02, 1.02)
        axes[0].set_yticks(np.linspace(0.0, 1.0, 6))
        axes[0].legend(
            frameon=False,
            fontsize=6.3,
            ncol=2,
            loc="lower right",
            columnspacing=0.9,
            handlelength=1.8,
        )
        axes[1].set_title("(b) Remaining certified gap", fontsize=8)
        axes[1].set_ylabel(r"Certified optimality gap / $\eta$", fontsize=8)
        axes[1].set_ylim(bottom=-0.01)
        axes[1].legend(
            frameon=False,
            fontsize=5.8,
            ncol=2,
            loc="upper right",
            columnspacing=0.8,
            handlelength=1.8,
        )
        _atomic_figure(fig, Path(pdf_path), Path(png_path))
    finally:
        plt.close(fig)


def build_anytime_reports(
    frame: pd.DataFrame,
    *,
    output_root: Path = ANYTIME_OUTPUT_ROOT,
    expected_n_test: int = ANYTIME_N_TEST,
    expected_domains: tuple[str, ...] = ANYTIME_DOMAINS,
    expected_budgets: tuple[int, ...] = ANYTIME_BUDGETS,
    expected_sample_ids: tuple[int, ...] | None = None,
) -> dict[str, Path]:
    """Validate one formal raw frame and build all derived reporting artifacts.

    Validation precedes every aggregation or write.  The returned mapping
    identifies two CSV summaries, their LaTeX renderings, and matched PDF/PNG
    versions of the certification figure.
    """
    validated = validate_anytime_frame(
        frame,
        expected_n_test=expected_n_test,
        expected_domains=expected_domains,
        expected_budgets=expected_budgets,
        expected_sample_ids=expected_sample_ids,
    )
    summary = aggregate_anytime_summary(validated)
    first_exact = aggregate_first_exact_budget(validated)
    root = Path(output_root)
    paths = {
        "summary_csv": root / "tables" / "anytime_summary.csv",
        "summary_tex": root / "tables" / "anytime_summary.tex",
        "first_exact_csv": root / "tables" / "anytime_first_exact_budget.csv",
        "first_exact_tex": root / "tables" / "anytime_first_exact_budget.tex",
        "figure_pdf": root / "figures" / "anytime_certification.pdf",
        "figure_png": root / "figures" / "anytime_certification.png",
    }
    _atomic_csv(summary, paths["summary_csv"])
    _atomic_csv(first_exact, paths["first_exact_csv"])
    write_anytime_summary_tex(summary, paths["summary_tex"])
    write_first_exact_budget_tex(first_exact, paths["first_exact_tex"])
    plot_anytime_certification(
        summary,
        pdf_path=paths["figure_pdf"],
        png_path=paths["figure_png"],
    )
    return paths
