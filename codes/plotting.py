"""Construct manuscript figures from checked fractional-knapsack evidence.

The geometry routines evaluate the exact-regret, residual, and SPO+ definitions
used in Figure ``fig:section6_geometry`` and the active-screening rule in
Theorem ``thm:screening``.  The empirical routines first verify paired context
evidence before plotting active-piece/margin diagnostics or regret quantiles.
All empirical curves and rates are descriptive summaries of the fixed test
split; this module does not compute confidence intervals or significance tests.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GeometryScores:
    """Exact pointwise quantities behind the objective-space geometry figure.

    ``optimal_indices`` records the normal-fan piece selected at each cost
    point.  The remaining arrays contain the residual norm, exact decision
    regret from ``eq:decision-regret``, and the SPO+ score used to define the
    conformal regret set.
    """

    nominal_index: int
    optimal_indices: np.ndarray
    residual_l2: np.ndarray
    exact_regret: np.ndarray
    spop: np.ndarray


@dataclass(frozen=True)
class RegularOctagonGeometry:
    """Deterministic grid and masks used by the four-panel geometry figure.

    The three masks are thresholded from their corresponding score arrays, and
    ``active_indices`` is independently obtained from the exact
    ``eta / 2`` active-piece screen in ``eq:exact_active_screen``.
    """

    actions: np.ndarray
    predicted_cost: np.ndarray
    eta: float
    residual_radius: float
    grid_x: np.ndarray
    grid_y: np.ndarray
    optimal_piece: np.ndarray
    residual_score: np.ndarray
    exact_score: np.ndarray
    spop_score: np.ndarray
    residual_mask: np.ndarray
    exact_mask: np.ndarray
    spop_mask: np.ndarray
    active_indices: tuple[int, ...]


def regular_octagon_actions() -> np.ndarray:
    """Return the eight unit-circle actions in deterministic angular order.

    This fixed finite action set makes every plotted normal-fan region and score
    independently reproducible without a solver.
    """
    angles = np.arange(8, dtype=float) * np.pi / 4.0
    return np.column_stack((np.cos(angles), np.sin(angles)))


def _checked_geometry_inputs(
    points: np.ndarray, actions: np.ndarray, predicted_cost: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert and validate finite two-dimensional geometry inputs."""
    points_array = np.asarray(points, dtype=float)
    actions_array = np.asarray(actions, dtype=float)
    predicted_array = np.asarray(predicted_cost, dtype=float)
    if points_array.ndim != 2 or points_array.shape[1] != 2:
        raise ValueError("geometry points must have shape (n_points, 2)")
    if actions_array.ndim != 2 or actions_array.shape[1] != 2 or len(actions_array) < 2:
        raise ValueError("geometry actions must have shape (n_actions, 2)")
    if predicted_array.shape != (2,):
        raise ValueError("predicted geometry cost must have shape (2,)")
    if not (
        np.isfinite(points_array).all()
        and np.isfinite(actions_array).all()
        and np.isfinite(predicted_array).all()
    ):
        raise ValueError("geometry inputs must be finite")
    return points_array, actions_array, predicted_array


def compute_geometry_scores(
    points: np.ndarray, actions: np.ndarray, predicted_cost: np.ndarray
) -> GeometryScores:
    """Evaluate all geometry scores directly from the finite action set.

    For each cost point, the function enumerates the hindsight-optimal action,
    measures regret of the prediction-optimal action, and evaluates SPO+ by its
    actionwise maximum.  These direct definitions provide plot data independent
    of the optimization code used by the main experiment.
    """
    points_array, actions_array, predicted_array = _checked_geometry_inputs(
        points, actions, predicted_cost
    )
    objectives = points_array @ actions_array.T
    optimal_indices = np.argmin(objectives, axis=1)
    nominal_index = int(np.argmin(actions_array @ predicted_array))
    optimal_actions = actions_array[optimal_indices]
    nominal_action = actions_array[nominal_index]

    residual_l2 = np.linalg.norm(points_array - predicted_array, axis=1)
    exact_regret = np.einsum(
        "ij,ij->i", points_array, nominal_action[np.newaxis, :] - optimal_actions
    )
    directions = points_array - 2.0 * predicted_array
    spop = np.max(directions @ actions_array.T, axis=1) - np.einsum(
        "ij,ij->i", directions, optimal_actions
    )
    return GeometryScores(
        nominal_index=nominal_index,
        optimal_indices=optimal_indices,
        residual_l2=residual_l2,
        exact_regret=exact_regret,
        spop=spop,
    )


def active_piece_indices(
    actions: np.ndarray, predicted_cost: np.ndarray, eta: float
) -> tuple[int, ...]:
    """Return exactly the pieces passing the paper's active-screening rule.

    Indices are retained when their predicted suboptimality gap from the
    nominal action is at most ``eta / 2``, as stated in Theorem
    ``thm:screening`` and Equation ``eq:exact_active_screen``.
    """
    if not np.isfinite(eta) or eta < 0.0:
        raise ValueError("eta must be finite and nonnegative")
    _, actions_array, predicted_array = _checked_geometry_inputs(
        np.empty((0, 2)), actions, predicted_cost
    )
    nominal_index = int(np.argmin(actions_array @ predicted_array))
    gaps = (actions_array - actions_array[nominal_index]) @ predicted_array
    return tuple(int(index) for index in np.flatnonzero(gaps <= eta / 2.0))


def build_regular_octagon_geometry(
    *,
    grid_size: int = 241,
    eta: float = 1.10,
    residual_radius: float = 0.70,
    coordinate_limit: float = 2.75,
) -> RegularOctagonGeometry:
    """Evaluate all four geometry panels on one deterministic objective grid.

    Sharing one grid ensures that normal-fan labels and all three level-set
    masks can be compared pointwise.  Returned arrays include the unthresholded
    scores so tests can verify every mask against its defining inequality.
    """
    if grid_size < 3:
        raise ValueError("grid_size must be at least three")
    if not np.isfinite(residual_radius) or residual_radius <= 0.0:
        raise ValueError("residual_radius must be finite and positive")
    if not np.isfinite(coordinate_limit) or coordinate_limit <= 0.0:
        raise ValueError("coordinate_limit must be finite and positive")
    actions = regular_octagon_actions()
    predicted_cost = np.array([-1.0, -0.35])
    axis_values = np.linspace(-coordinate_limit, coordinate_limit, grid_size)
    grid_x, grid_y = np.meshgrid(axis_values, axis_values)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    scores = compute_geometry_scores(points, actions, predicted_cost)
    shape = grid_x.shape
    residual_score = scores.residual_l2.reshape(shape)
    exact_score = scores.exact_regret.reshape(shape)
    spop_score = scores.spop.reshape(shape)
    return RegularOctagonGeometry(
        actions=actions,
        predicted_cost=predicted_cost,
        eta=float(eta),
        residual_radius=float(residual_radius),
        grid_x=grid_x,
        grid_y=grid_y,
        optimal_piece=scores.optimal_indices.reshape(shape),
        residual_score=residual_score,
        exact_score=exact_score,
        spop_score=spop_score,
        residual_mask=residual_score <= residual_radius,
        exact_mask=exact_score <= eta,
        spop_mask=spop_score <= eta,
        active_indices=active_piece_indices(actions, predicted_cost, eta),
    )


def _save_pair(fig: plt.Figure, pdf_path: Path, png_path: Path) -> None:
    """Save matching PDF/PNG artifacts through atomic sibling replacements."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_tmp = pdf_path.with_name(f".{pdf_path.stem}.tmp.pdf")
    png_tmp = png_path.with_name(f".{png_path.stem}.tmp.png")
    fig.savefig(pdf_tmp, format="pdf", bbox_inches="tight")
    fig.savefig(png_tmp, format="png", dpi=240, bbox_inches="tight")
    os.replace(pdf_tmp, pdf_path)
    os.replace(png_tmp, png_path)


def plot_section6_geometry(pdf_path: Path, png_path: Path) -> None:
    """Draw Figure ``fig:section6_geometry`` from finite-action definitions.

    The legacy function name is retained for artifact compatibility.  The four
    panels respectively expose normal-fan regions, a residual ball, the exact
    regret sublevel set, and SPO+ active pieces; no experimental result is read
    or approximated by a solver.
    """
    geometry = build_regular_octagon_geometry()
    colors = np.asarray(plt.get_cmap("tab10").colors[:8])
    extent = (
        float(geometry.grid_x.min()),
        float(geometry.grid_x.max()),
        float(geometry.grid_y.min()),
        float(geometry.grid_y.max()),
    )

    fig, axes = plt.subplots(1, 4, figsize=(7.05, 2.05), constrained_layout=True)
    titles = (
        "Normal-fan pieces",
        r"Residual $\ell_2$ set",
        "Exact-regret set",
        r"SPO$+$ set / active pieces",
    )
    for axis, title in zip(axes, titles):
        axis.set_title(title, fontsize=8, pad=3)
        axis.set_aspect("equal")
        axis.set_xlim(extent[:2])
        axis.set_ylim(extent[2:])
        axis.set_xticks((-2.0, 0.0, 2.0))
        axis.set_yticks((-2.0, 0.0, 2.0))
        axis.set_yticklabels(("-2", "", "2"))
        axis.tick_params(axis="both", labelsize=6, length=2.0, pad=1)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_linewidth(0.6)
        axis.spines["bottom"].set_position(("data", 0.0))
        axis.spines["left"].set_position(("data", 0.0))
        axis.spines["bottom"].set_color("0.35")
        axis.spines["left"].set_color("0.35")
        axis.annotate(
            r"$c_1$", xy=(extent[1], 0.0), xytext=(-2, 3),
            textcoords="offset points", ha="right", va="bottom", fontsize=7,
        )
    axes[0].annotate(
        r"$c_2$", xy=(0.0, extent[3]), xytext=(3, -2),
        textcoords="offset points", ha="left", va="top", fontsize=7,
    )

    normal_rgb = colors[geometry.optimal_piece]
    axes[0].imshow(normal_rgb, origin="lower", extent=extent, interpolation="nearest", alpha=0.30)
    for index, color in enumerate(colors):
        axes[0].contour(
            geometry.grid_x,
            geometry.grid_y,
            geometry.optimal_piece == index,
            levels=[0.5],
            colors=[color],
            linewidths=0.45,
        )

    axes[1].contourf(
        geometry.grid_x,
        geometry.grid_y,
        geometry.residual_mask.astype(float),
        levels=[0.5, 1.5],
        colors=[colors[0]],
        alpha=0.24,
    )
    axes[1].contour(
        geometry.grid_x,
        geometry.grid_y,
        geometry.residual_score,
        levels=[geometry.residual_radius],
        colors=[colors[0]],
        linewidths=1.0,
    )

    axes[2].contourf(
        geometry.grid_x,
        geometry.grid_y,
        geometry.exact_mask.astype(float),
        levels=[0.5, 1.5],
        colors=[colors[2]],
        alpha=0.24,
    )
    axes[2].contour(
        geometry.grid_x,
        geometry.grid_y,
        geometry.exact_score,
        levels=[geometry.eta],
        colors=[colors[2]],
        linewidths=1.0,
    )

    active_rgb = colors[geometry.optimal_piece]
    active_rgba = np.concatenate(
        (active_rgb, (0.34 * geometry.spop_mask)[..., np.newaxis]), axis=2
    )
    axes[3].imshow(active_rgba, origin="lower", extent=extent, interpolation="nearest")
    axes[3].contour(
        geometry.grid_x,
        geometry.grid_y,
        geometry.spop_score,
        levels=[geometry.eta],
        colors=["0.20"],
        linewidths=1.0,
    )

    for axis in axes:
        axis.scatter(
            *geometry.predicted_cost,
            marker="x",
            s=22,
            color="black",
            linewidth=1.0,
            zorder=4,
        )
    axes[1].annotate(
        r"$\hat c$",
        geometry.predicted_cost + np.array([0.12, 0.12]),
        fontsize=7.5,
    )
    axes[3].text(
        0.50,
        0.035,
        fr"illustrative $\eta={geometry.eta:.2f}$",
        transform=axes[3].transAxes,
        ha="center",
        va="bottom",
        fontsize=6.3,
        color="0.30",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0},
    )

    _save_pair(fig, Path(pdf_path), Path(png_path))
    plt.close(fig)


def validation_plot_data(
    frame: pd.DataFrame, alphas: tuple[float, ...]
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Extract paired validation contexts and the margin-certificate scatter.

    Exactly two refinement rows must agree on every context-level geometric
    field before they are deduplicated.  The scatter uses ``alpha = .10`` when
    present and verifies the nominal certificate against
    ``(eta - 2 Gamma)_+`` from Theorem ``thm:margin_refinement``.  The returned
    skip rate is an empirical fraction over those checked contexts.
    """
    pair_counts = frame.groupby(["alpha", "test_index"], sort=False).size()
    if not (pair_counts == 2).all():
        raise ValueError("plot input must contain exactly two method rows per context")
    common = (
        "sample_id", "active_piece_count", "margin_bound", "nominal_certificate", "margin_skip",
    )
    for _, group in frame.groupby(["alpha", "test_index"], sort=False):
        if any(group[column].nunique(dropna=False) != 1 for column in common):
            raise ValueError("paired plot evidence must agree on all context fields")
    contexts = (
        frame.sort_values("method", kind="mergesort")
        .drop_duplicates(["alpha", "test_index"])
        .sort_values(["alpha", "test_index"], kind="mergesort")
        .reset_index(drop=True)
    )
    scatter_alpha = 0.10 if any(np.isclose(alphas, 0.10)) else float(alphas[0])
    scatter = contexts[np.isclose(contexts["alpha"], scatter_alpha)].copy()
    x_values = scatter["margin_bound"].to_numpy(dtype=float)
    y_values = scatter["nominal_certificate"].to_numpy(dtype=float)
    tolerance = 1e-6 * np.maximum(1.0, np.abs(x_values))
    if np.any(y_values > x_values + tolerance):
        raise ValueError("nominal certificates exceed the analytical margin bound")
    return contexts, scatter, float(scatter["margin_skip"].mean())


def plot_validation_active_margin(
    frame: pd.DataFrame,
    alphas: tuple[float, ...],
    pdf_path: Path,
    png_path: Path,
) -> float:
    """Plot active-piece counts and the nominal margin-certificate audit.

    Panel (a) uses complete, uncapped active-set counts at each calibration
    level.  Panel (b) compares the observed nominal set-relative certificate
    with the upper bound in Equation ``eq:refinement_ordering`` and annotates
    the exact early-exit rate from ``eq:zero_certificate_condition``.
    """
    contexts, scatter, skip_rate = validation_plot_data(frame, alphas)
    counts = contexts["active_piece_count"].to_numpy(dtype=int)
    bins = np.arange(counts.min() - 0.5, counts.max() + 1.5, 1.0)
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, len(alphas)))

    fig, axes = plt.subplots(2, 1, figsize=(3.35, 4.15), constrained_layout=True)
    for alpha, color in zip(alphas, colors):
        subset = contexts[np.isclose(contexts["alpha"], alpha)]
        axes[0].hist(subset["active_piece_count"], bins=bins, histtype="step",
                     linewidth=1.2, color=color, label=fr"$\alpha={alpha:.2f}$")
    axes[0].set_title("(a) Active pieces", fontsize=8, pad=2)
    axes[0].set_xlabel("Active-piece count")
    axes[0].set_ylabel("Frequency")
    axes[0].legend(frameon=False, fontsize=6.3, ncol=3, loc="upper right")

    x_values = scatter["margin_bound"].to_numpy(dtype=float)
    y_values = scatter["nominal_certificate"].to_numpy(dtype=float)
    upper = max(1.0, float(np.max(x_values, initial=0.0)), float(np.max(y_values, initial=0.0)))
    axes[1].scatter(x_values, y_values, s=11, alpha=0.55, color="#3b6ea8", edgecolors="none")
    axes[1].plot([0.0, upper], [0.0, upper], linestyle="--", color="0.25", linewidth=1.0)
    axes[1].set_xlim(-0.02 * upper, 1.03 * upper)
    axes[1].set_ylim(-0.02 * upper, 1.03 * upper)
    axes[1].set_title("(b) Margin certificate", fontsize=8, pad=2)
    axes[1].set_xlabel(r"$(\eta-2\Gamma)_+$")
    axes[1].set_ylabel(r"Nominal certificate $\rho_\eta(\hat v)$")
    axes[1].text(0.04, 0.95, f"Skip = {100.0 * skip_rate:.1f}%",
                 transform=axes[1].transAxes, va="top", fontsize=7,
                 bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.9, "pad": 2.5})

    _save_pair(fig, Path(pdf_path), Path(png_path))
    plt.close(fig)
    return skip_rate


@dataclass(frozen=True)
class PerformanceQuantileData:
    """Checked regret curves and the deterministic KNN display decision.

    ``absolute`` contains empirical regret quantiles for every method and
    ``gaps`` subtracts the nominal curve pointwise.  ``plotted_methods`` may
    omit the KNN curve solely under the stored four-times-Q99 readability rule;
    the method remains in the numerical table.
    """

    quantiles: np.ndarray
    absolute: dict[str, np.ndarray]
    gaps: dict[str, np.ndarray]
    plotted_methods: tuple[str, ...]
    omit_knn: bool
    caption: str


def performance_quantile_data(frame: pd.DataFrame) -> PerformanceQuantileData:
    """Compute fixed-grid empirical regret quantiles and gaps to Nominal PTO.

    The input must contain a nonempty, balanced population for all six methods.
    Quantiles use the shared 100-point grid, and the KNN plotting decision is
    derived only from Q99 magnitudes.  No method or observation is removed from
    the underlying table-level evidence.
    """
    from codes.config import METHOD_NAMES
    from codes.experiment_common import quantile_grid

    if set(frame["method"]) != set(METHOD_NAMES):
        raise ValueError("quantile input must contain all six prescribed methods")
    counts = frame.groupby("method", sort=False).size()
    if counts.nunique() != 1 or int(counts.iloc[0]) == 0:
        raise ValueError("quantile input must contain one balanced method population")
    quantiles = quantile_grid()
    absolute = {
        method: np.quantile(
            frame.loc[frame["method"] == method, "realized_regret"].to_numpy(dtype=float),
            quantiles,
        )
        for method in METHOD_NAMES
    }
    nominal = absolute["Nominal PTO"]
    gaps = {method: absolute[method] - nominal for method in METHOD_NAMES[1:]}
    knn = "KNN-Ellipsoid Cost-RO"
    other_q99 = max(float(absolute[method][-1]) for method in METHOD_NAMES if method != knn)
    omit_knn = bool(float(absolute[knn][-1]) > 4.0 * other_q99)
    plotted = tuple(method for method in METHOD_NAMES if not (omit_knn and method == knn))
    if omit_knn:
        caption = (
            "Regret quantiles for two SPO+ regret refinements and three Cost-RO baselines; "
            "negative gaps favor the method. KNN-Ellipsoid Cost-RO is retained in the table "
            "but omitted here because its q=.99 regret "
            "is strictly greater than four times the largest q=.99 regret among the other methods."
        )
    else:
        caption = (
            "Regret quantiles for Nominal PTO, two SPO+ regret refinements, and three "
            "Cost-RO baselines; negative gaps favor the method."
        )
    return PerformanceQuantileData(quantiles, absolute, gaps, plotted, omit_knn, caption)


def plot_performance_quantiles(
    frame: pd.DataFrame, pdf_path: Path, png_path: Path
) -> PerformanceQuantileData:
    """Plot descriptive regret distributions and method-minus-nominal gaps.

    The upper panel shows empirical quantile curves; the lower panel subtracts
    the nominal curve at each quantile so negative values favor the compared
    method.  Both vector and raster artifacts are written from the same figure.
    """
    data = performance_quantile_data(frame)
    colors = {
        "Nominal PTO": "#333333",
        "SPO+ Pure RR": "#0072b2",
        "SPO+ Continuous RR": "#56b4e9",
        "Conformal Residual-L2 Cost-RO": "#009e73",
        "Conformal Box Cost-RO": "#e69f00",
        "KNN-Ellipsoid Cost-RO": "#cc79a7",
    }
    styles = {
        "Nominal PTO": "--", "SPO+ Pure RR": "-", "SPO+ Continuous RR": "-",
        "Conformal Residual-L2 Cost-RO": "-.", "Conformal Box Cost-RO": ":",
        "KNN-Ellipsoid Cost-RO": "-.",
    }
    display_names = {
        "Nominal PTO": "Nominal",
        "SPO+ Pure RR": "Pure RR",
        "SPO+ Continuous RR": "Continuous RR",
        "Conformal Residual-L2 Cost-RO": r"Residual-$\ell_2$ RO",
        "Conformal Box Cost-RO": "Box RO",
        "KNN-Ellipsoid Cost-RO": "KNN RO",
    }
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 4.15), constrained_layout=True)
    for method in data.plotted_methods:
        axes[0].plot(
            data.quantiles, data.absolute[method], label=display_names[method], color=colors[method],
            linestyle=styles[method], linewidth=1.2,
        )
        if method != "Nominal PTO":
            axes[1].plot(
                data.quantiles, data.gaps[method], label=display_names[method], color=colors[method],
                linestyle=styles[method], linewidth=1.2,
            )
    axes[0].set_title("(a) Regret quantiles", fontsize=8, pad=2)
    axes[0].set_xlabel("Quantile")
    axes[0].set_ylabel("Regret")
    axes[1].set_title("(b) Gap to nominal", fontsize=8, pad=2)
    axes[1].set_xlabel("Quantile")
    axes[1].set_ylabel("Gap to nominal")
    axes[1].axhline(0.0, color="0.35", linewidth=0.8, linestyle="--")
    for axis in axes:
        axis.set_xlim(0.50, 0.99)
        axis.grid(alpha=0.18, linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=6.2, ncol=2, loc="upper left")
    _save_pair(fig, Path(pdf_path), Path(png_path))
    plt.close(fig)
    return data
