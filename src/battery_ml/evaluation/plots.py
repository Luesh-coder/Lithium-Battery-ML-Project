"""Matplotlib figures for the results written by the training scripts.

Color means the data split in every figure: train is gray context, and the primary and
secondary test sets take the first two categorical slots (blue, orange). That pair passes
the dataviz palette validator in light mode on all pairs (CVD delta E 24.7).

Call `use_style()` once before plotting. The functions build `matplotlib.figure.Figure`
objects directly, so they don't depend on pyplot or a GUI backend.
"""

import math

import matplotlib as mpl
import numpy as np
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
from matplotlib.ticker import (
    FixedLocator,
    MaxNLocator,
    MultipleLocator,
    NullLocator,
    PercentFormatter,
    StrMethodFormatter,
)

from battery_ml.data import SPLITS
from battery_ml.evaluation.calibration import coverage_curve

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

SPLIT_COLORS = {"train": INK_MUTED, "primary_test": "#2a78d6", "secondary_test": "#eb6834"}
SPLIT_LABELS = {"train": "Train", "primary_test": "Primary test", "secondary_test": "Secondary test"}
MODEL_LABELS = {
    "elastic_net": "Elastic net",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
METRIC_LABELS = {"rmse": "RMSE (cycles)", "mape": "MAPE (%)"}
UNCERTAINTY_METHODS = {"gp": "GP", "deep_ensemble": "Ensemble"}  # panel titles; "Deep ensemble" is too long
INTERVAL_AXIS_MARGIN = 2.5  # interval plots span observed cycle life / 2.5 to x 2.5
CALIBRATION_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
TEST_SPLITS = ("primary_test", "secondary_test")

# Elastic net at 100 cycles from [1], Table 1, per split (train, primary, secondary).
# The primary test set includes b2c1, the cell that reaches 80% capacity after 148 cycles;
# without it [1] reports primary RMSE 138 / 86 / 100 and MAPE 13.2 / 10.1 / 7.5 %.
SEVERSON_TABLE1 = {
    "variance": {"rmse": (103, 138, 196), "mape": (14.1, 14.7, 11.4)},
    "discharge": {"rmse": (76, 91, 173), "mape": (9.8, 13.0, 8.6)},
    "full": {"rmse": (51, 118, 214), "mape": (5.6, 14.1, 10.7)},
}

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9,
    "text.color": INK,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": INK_SECONDARY,
    "axes.titlesize": 10,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.linestyle": "-",
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY,
    "legend.frameon": False,
    "savefig.dpi": 200,
}

BAR_MAX_WIDTH_PT = 18  # about 24 px on screen
BAR_GAP_PT = 1.5  # surface gap between touching bars
BAR_RADIUS_PT = 3  # rounded data end; the baseline end stays square
MARKER_SIZE = 40  # scatter area in pt^2 (about 9 px across)


def use_style():
    """Apply the shared chart style globally (system sans, hairline grid, light surface)."""
    mpl.rcParams.update(STYLE)


def save_figure(fig, stem, formats=("png", "pdf")):
    """Write `fig` to stem.png and stem.pdf (PDF for the LaTeX report)."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(stem.with_suffix(f".{fmt}"), bbox_inches="tight")


def _points_to_data(ax, points):
    """(dx, dy) in data units of a length in points, for the axes as currently laid out."""
    bbox = ax.get_window_extent()
    px = points * ax.figure.dpi / 72
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return px * (x1 - x0) / bbox.width, px * (y1 - y0) / bbox.height


def _bar(ax, x0, x1, height, color, radius):
    """A bar from y=0 with rounded top corners. `radius` is (rx, ry) in data units."""
    rx, ry = min(radius[0], (x1 - x0) / 2), min(radius[1], height)
    k = 0.5523  # cubic Bezier control distance for a quarter ellipse
    verts = [
        (x0, 0), (x0, height - ry),
        (x0, height - ry + k * ry), (x0 + rx - k * rx, height), (x0 + rx, height),
        (x1 - rx, height),
        (x1 - rx + k * rx, height), (x1, height - ry + k * ry), (x1, height - ry),
        (x1, 0), (x0, 0),
    ]
    codes = [Path.MOVETO, Path.LINETO] + [Path.CURVE4] * 3 + [Path.LINETO] + [Path.CURVE4] * 3
    codes += [Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=2))


def _split_legend_handles(marker=None):
    if marker:
        return [
            Line2D([], [], ls="", marker=marker, markersize=7, markerfacecolor=SPLIT_COLORS[s],
                   markeredgecolor=SURFACE, label=SPLIT_LABELS[s])
            for s in SPLITS
        ]
    return [Patch(facecolor=SPLIT_COLORS[s], label=SPLIT_LABELS[s]) for s in SPLITS]


def plot_metric_bars(scores, metric, title, reference=None):
    """Grouped bars of one metric: a panel per feature set, models on x, one bar per split.

    `scores` is the long format written by the training scripts (window, model, split,
    rmse, mape) for a single window, plus a `feature_set` column. `reference` maps
    feature set -> metric -> per-split values for the elastic net (e.g. SEVERSON_TABLE1);
    each value is drawn as a black tick across the matching bar.
    """
    feature_sets = list(dict.fromkeys(scores["feature_set"]))
    models = [m for m in MODEL_LABELS if m in set(scores["model"])]
    values = scores.set_index(["feature_set", "model", "split"])[metric]

    top = values.max()
    if reference:
        top = max(top, *(v for fs in feature_sets for v in reference[fs][metric]))

    fig = Figure(figsize=(3.2 * len(feature_sets), 3.7), layout="constrained")
    axes = fig.subplots(1, len(feature_sets), sharey=True, squeeze=False)[0]
    for ax, fs in zip(axes, feature_sets):
        ax.set_title(f"{fs.capitalize()} features")
        ax.set_xlim(-0.5, len(models) - 0.5)
        ax.set_ylim(0, 1.08 * top)
        ax.set_xticks(range(len(models)), [MODEL_LABELS[m].replace(" ", "\n") for m in models])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(METRIC_LABELS[metric])

    handles = _split_legend_handles()
    if reference:
        handles.append(Line2D([], [], color=INK, lw=1.6, label="Severson et al. (2019), elastic net"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    fig.suptitle(title, fontsize=11, fontweight="semibold")

    # Bar geometry is set in points, so freeze the layout before converting to data units.
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    for ax, fs in zip(axes, feature_sets):
        max_width, _ = _points_to_data(ax, BAR_MAX_WIDTH_PT)
        gap, _ = _points_to_data(ax, BAR_GAP_PT)
        width = min(max_width, (0.8 - (len(SPLITS) - 1) * gap) / len(SPLITS))
        group = len(SPLITS) * width + (len(SPLITS) - 1) * gap
        radius = _points_to_data(ax, BAR_RADIUS_PT)
        tick_pad, _ = _points_to_data(ax, 3)

        for i, model in enumerate(models):
            for j, split in enumerate(SPLITS):
                x0 = i - group / 2 + j * (width + gap)
                value = values[fs, model, split]
                _bar(ax, x0, x0 + width, value, SPLIT_COLORS[split], radius)
                if value < 0.03 * top:  # too short to see: print the value instead
                    ax.annotate(f"{value:.1f}", (x0 + width / 2, value), xytext=(0, 2), textcoords="offset points",
                                ha="center", va="bottom", fontsize=7.5, color=INK_SECONDARY)
                if reference and model == "elastic_net":
                    ax.plot(
                        [x0 - tick_pad, x0 + width + tick_pad], [reference[fs][metric][j]] * 2,
                        color=INK, lw=1.6, solid_capstyle="butt", zorder=3,
                        path_effects=[patheffects.withStroke(linewidth=3.6, foreground=SURFACE)],
                    )
    return fig


def plot_predicted_vs_observed(predictions, scores, title, outlier_ratio=2.5):
    """Predicted vs observed cycle life per cell: rows are models, columns feature sets.

    `predictions` is the per-cell output of a training script (indexed by cell id) plus a
    `feature_set` column; `scores` supplies the test RMSE printed in each panel. Cells
    predicted more than `outlier_ratio` times too high or too low are labeled by id.
    """
    feature_sets = list(dict.fromkeys(predictions["feature_set"]))
    models = [m for m in MODEL_LABELS if m in set(predictions["model"])]
    rmse = scores.set_index(["feature_set", "model", "split"])["rmse"]
    lim = 500 * math.ceil(max(predictions["cycle_life"].max(), predictions["predicted"].max()) / 500)

    fig = Figure(figsize=(3.0 * len(feature_sets), 3.0 * len(models) + 0.7), layout="constrained")
    axes = fig.subplots(len(models), len(feature_sets), sharex=True, sharey=True, squeeze=False)
    for r, model in enumerate(models):
        for c, fs in enumerate(feature_sets):
            ax = axes[r, c]
            cell = predictions[(predictions["model"] == model) & (predictions["feature_set"] == fs)]
            ax.plot([0, lim], [0, lim], color=INK_MUTED, lw=0.8, zorder=1)
            for z, split in enumerate(SPLITS):
                d = cell[cell["split"] == split]
                # clip_on=False keeps dots sitting on an axis (predicted ~0) whole
                ax.scatter(d["cycle_life"], d["predicted"], s=MARKER_SIZE, color=SPLIT_COLORS[split],
                           edgecolors=SURFACE, linewidths=1.1, zorder=2 + z, clip_on=False)

            ratio = cell["predicted"] / cell["cycle_life"]
            for cell_id, row in cell[(ratio > outlier_ratio) | (ratio < 1 / outlier_ratio)].iterrows():
                ax.annotate(cell_id, (row["cycle_life"], row["predicted"]), xytext=(0, 8),
                            textcoords="offset points", ha="center", fontsize=7.5, color=INK_SECONDARY, zorder=6,
                            path_effects=[patheffects.withStroke(linewidth=2.5, foreground=SURFACE)])

            ax.text(0.04, 0.96, f"Test RMSE: primary {rmse[fs, model, 'primary_test']:.0f}, "
                    f"secondary {rmse[fs, model, 'secondary_test']:.0f}",
                    transform=ax.transAxes, va="top", fontsize=7.5, color=INK_SECONDARY)
            ax.set(xlim=(0, lim), ylim=(0, lim), aspect="equal")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MultipleLocator(1000))
                axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            if r == 0:
                ax.set_title(f"{fs.capitalize()} features")
            if c == 0:
                ax.set_ylabel(f"{MODEL_LABELS[model]}\npredicted cycle life")
            if r == len(models) - 1:
                ax.set_xlabel("Observed cycle life")

    handles = _split_legend_handles(marker="o") + [Line2D([], [], color=INK_MUTED, lw=0.8, label="Perfect prediction")]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    fig.suptitle(title, fontsize=11, fontweight="semibold")
    return fig


def uncertainty_label(model):
    """Panel title for an uncertainty run: 'gp_full' -> 'GP, full features'. The deep ensemble's
    CNNs always see the delta Q curves: 'deep_ensemble_full' -> 'Deep ensemble, curves + full'."""
    for method, label in UNCERTAINTY_METHODS.items():
        if model == method:
            return label
        if model.startswith(f"{method}_"):
            inputs = model[len(method) + 1 :]
            if method == "deep_ensemble":
                return f"{label}, curves only" if inputs == "curves" else f"{label}, curves + {inputs}"
            return f"{label}, {inputs} features"
    return model


def _uncertainty_method(model):
    return next((m for m in UNCERTAINTY_METHODS if model == m or model.startswith(f"{m}_")), model)


def _panels(models, size):
    """A row per method and a column per run of it, in the order given, so each column compares
    the methods on the same inputs. Square panels with shared axes; unused grid cells are hidden.
    Returns (fig, axes in the order of `models`, the full grid of axes)."""
    rows = {}
    for model in models:
        rows.setdefault(_uncertainty_method(model), []).append(model)
    nrows, ncols = len(rows), max(map(len, rows.values()))
    fig = Figure(figsize=(size * ncols, size * nrows + 0.9), layout="constrained")
    grid = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
    placed = {}
    for i, row in enumerate(rows.values()):
        placed.update(zip(row, grid[i]))
        for ax in grid[i, len(row) :]:
            ax.set_visible(False)
    return fig, [placed[m] for m in models], grid


def _label_outer(grid, xlabel, ylabel):
    """y label on the first column; x label and tick labels on the lowest visible panel per column."""
    for ax in grid[:, 0]:
        ax.set_ylabel(ylabel)
    for column in grid.T:
        lowest = [ax for ax in column if ax.get_visible()][-1]
        lowest.set_xlabel(xlabel)
        lowest.tick_params(labelbottom=True)


def _free_height(placed, x, y, step, gap_pt, width_pt):
    """Nearest height from y, moving by `step` (-1 down, +1 up), where a label at x clears the
    labels already placed: (x, y) pairs closer than width_pt across or gap_pt up and down."""
    while True:
        hits = [py for px, py in placed if abs(x - px) < width_pt and abs(y - py) < gap_pt]
        if not hits:
            return y
        y = min(hits) - gap_pt if step < 0 else max(hits) + gap_pt


def _label_cells(ax, cells, gap_pt=9, width_pt=36, leader_pt=3):
    """Label each cell's median by id, on the side away from its interval (right when the cell
    outlived it). A label that would overlap one on the same side moves down, or up when that
    would leave the axes, and gets a thin line to its point if it moved more than `leader_pt`.

    Spacing is in points on the page, so call this once the layout is final
    (Figure.draw_without_rendering); before that the axes have a different size.
    """
    pt_per_px = 72 / ax.figure.dpi
    floor = ax.get_window_extent().y0 * pt_per_px + 4
    leader = {"arrowstyle": "-", "color": INK_MUTED, "lw": 0.6, "shrinkA": 1, "shrinkB": 4}
    for right in (True, False):
        side = cells[(cells["cycle_life"] > cells["upper"]) == right]
        xy = ax.transData.transform(side[["cycle_life", "predicted"]].to_numpy(dtype=float)) * pt_per_px
        placed = []
        for i in np.argsort(-xy[:, 1], kind="stable"):
            x, y = xy[i]
            target = _free_height(placed, x, y, -1, gap_pt, width_pt)
            if target < floor:
                target = _free_height(placed, x, max(y, floor), +1, gap_pt, width_pt)
            placed.append((x, target))
            row = side.iloc[i]
            label = ax.annotate(side.index[i], (row["cycle_life"], row["predicted"]), xytext=(9 if right else -9,
                                target - y), textcoords="offset points", ha="left" if right else "right",
                                va="center", fontsize=7, color=INK_SECONDARY, zorder=7,
                                arrowprops=leader if abs(target - y) > leader_pt else None,
                                path_effects=[patheffects.withStroke(linewidth=2.5, foreground=SURFACE)])
            label.set_in_layout(False)  # labels must not move the axes they were spaced for


def plot_calibration(predictions, title, log_target=True, levels=CALIBRATION_LEVELS):
    """Observed vs nominal coverage of central intervals: a panel per model (a row per method),
    a line per split.

    `predictions` is the per-cell output of run_uncertainty.py for one window (it needs the
    `mu` and `sigma` columns). A line below the diagonal means the intervals are too narrow.
    """
    models = list(dict.fromkeys(predictions["model"]))
    fig, axes, grid = _panels(models, 3.0)
    ticks = (0, 0.25, 0.5, 0.75, 1)
    for ax, model in zip(axes, models):
        ax.plot([0, 1], [0, 1], color=INK_MUTED, lw=0.8, zorder=1)
        cells = predictions[predictions["model"] == model]
        for z, split in enumerate(SPLITS):
            d = cells[cells["split"] == split]
            observed = coverage_curve(d["cycle_life"], d["mu"], d["sigma"], levels, log_target)
            ax.plot(levels, observed, color=SPLIT_COLORS[split], lw=1.5, marker="o", markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=2 + z, clip_on=False)
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=ticks, yticks=ticks)
        ax.set_title(uncertainty_label(model))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axes[0].text(0.97, 0.03, "Below the line:\nintervals too narrow", transform=axes[0].transAxes,
                 ha="right", va="bottom", fontsize=7.5, color=INK_SECONDARY)
    _label_outer(grid, "Nominal coverage", "Observed coverage")

    handles = [
        Line2D([], [], color=SPLIT_COLORS[s], lw=1.5, marker="o", markersize=6, markeredgecolor=SURFACE,
               label=SPLIT_LABELS[s])
        for s in SPLITS
    ] + [Line2D([], [], color=INK_MUTED, lw=0.8, label="Perfect calibration")]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    fig.suptitle(title, fontsize=11, fontweight="semibold")
    return fig


def plot_intervals(predictions, title, splits=TEST_SPLITS, max_labels=5):
    """Median prediction and interval per test cell against observed cycle life, a panel per
    model (a row per method).

    `predictions` is the per-cell output of run_uncertainty.py for one window (indexed by cell
    id). Training cells are left out: the model was fit to them. Both axes are logarithmic, so
    an interval from a Gaussian in log10 space is symmetric about its median. Intervals that
    miss the observed cycle life are drawn at full strength, and the `max_labels` that miss by
    the largest factor are labeled by id.

    The axes span the observed cycle life, widened by INTERVAL_AXIS_MARGIN each way, so one
    absurd prediction can't squash every panel. Intervals are cut at the edge, and a median
    beyond it is drawn as a triangle on the edge.
    """
    models = list(dict.fromkeys(predictions["model"]))
    test = predictions[predictions["split"].isin(splits)]
    lo = test["cycle_life"].min() / INTERVAL_AXIS_MARGIN
    hi = test["cycle_life"].max() * INTERVAL_AXIS_MARGIN
    any_off_scale = False
    ticks = [t for t in (100, 200, 500, 1000, 2000, 5000, 10000, 20000) if lo <= t <= hi]
    fig, axes, grid = _panels(models, 3.3)
    to_label = []
    for ax, model in zip(axes, models):
        ax.plot([lo, hi], [lo, hi], color=INK_MUTED, lw=0.8, zorder=1)
        cells = test[test["model"] == model]
        # factor by which the observed cycle life misses the interval (1 = inside)
        miss = np.maximum(cells["lower"] / cells["cycle_life"], cells["cycle_life"] / cells["upper"]).clip(lower=1)
        outside = miss > 1
        for z, split in enumerate(splits):
            in_split = cells["split"] == split
            for missed, alpha, lw in ((False, 0.35, 1.0), (True, 1.0, 1.2)):
                d = cells[in_split & (outside == missed)]
                ax.vlines(d["cycle_life"], d["lower"], d["upper"], color=SPLIT_COLORS[split], lw=lw, alpha=alpha,
                          zorder=2 + missed)
            d = cells[in_split]
            shown = d["predicted"].clip(lo, hi)
            off_scale = shown != d["predicted"]
            any_off_scale |= bool(off_scale.any())
            for marker, keep in (("o", ~off_scale), ("v", off_scale & (shown == lo)), ("^", off_scale & (shown == hi))):
                ax.scatter(d["cycle_life"][keep], shown[keep], s=0.7 * MARKER_SIZE, marker=marker,
                           color=SPLIT_COLORS[split], edgecolors=SURFACE, linewidths=0.9, zorder=4 + z, clip_on=False)

        ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        labeled = cells.loc[miss[outside].nlargest(max_labels).index]
        to_label.append((ax, labeled.assign(predicted=labeled["predicted"].clip(lo, hi))))
        counts = ", ".join(
            f"{SPLIT_LABELS[s].split()[0].lower()} {outside[cells['split'] == s].sum()}/{(cells['split'] == s).sum()}"
            for s in splits
        )
        ax.text(0.04, 0.96, f"Outside interval: {counts}", transform=ax.transAxes, va="top", fontsize=7.5,
                color=INK_SECONDARY)
        ax.set_title(uncertainty_label(model))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(ticks))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _label_outer(grid, "Observed cycle life", "Predicted cycle life")

    handles = [
        Line2D([], [], color=SPLIT_COLORS[s], lw=1.0, marker="o", markersize=6, markeredgecolor=SURFACE,
               label=f"{SPLIT_LABELS[s]} (median and interval)")
        for s in splits
    ] + [
        Line2D([], [], color=INK_SECONDARY, lw=1.2, label="Missed interval (full strength)"),
        Line2D([], [], color=INK_MUTED, lw=0.8, label="Perfect prediction"),
    ]
    if any_off_scale:
        handles.append(Line2D([], [], color=INK_SECONDARY, marker="v", linestyle="none", markersize=6,
                              label="Median off the scale"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles) if grid.shape[1] >= 3 else 2)
    fig.suptitle(title, fontsize=11, fontweight="semibold")
    fig.draw_without_rendering()  # run the layout, so the labels are spaced on the final axes
    for ax, cells in to_label:
        _label_cells(ax, cells)
    return fig


def plot_reference_scan(scan, configured, title, ylabel="CV RMSE", constant=None):
    """Cross-validated RMSE of the variance model against the reference cycle, a panel per window
    (fewest cycles first).

    `scan` is the table written by scripts/choose_reference.py (window, last, ref, cv_rmse,
    excess_mse, excess_se); `configured` maps window -> the ref in the config. Dots mark the
    refs within one standard error of the lowest (excess_mse <= excess_se), and the chosen ref,
    the earliest of them, is drawn large. The lowest point and the configured ref are marked
    where they differ from the chosen one. `constant`, the CV RMSE of predicting the mean
    (features.constant_cv_rmse), is drawn as a dashed line; the y axis then runs from 0 to a bit
    above it, and refs off that scale are drawn as triangles on the top edge. The scan uses only
    the training cells, so it is drawn in the train gray.
    """
    windows = sorted(dict.fromkeys(scan["window"]))
    color = SPLIT_COLORS["train"]
    fig = Figure(figsize=(2.8 * len(windows), 3.5), layout="constrained")
    axes = fig.subplots(1, len(windows), sharey=True, squeeze=False)[0]
    label = {"fontsize": 7.5, "color": INK_SECONDARY, "ha": "center", "textcoords": "offset points", "zorder": 6,
             "path_effects": [patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]}
    ring = {"s": MARKER_SIZE, "facecolors": SURFACE, "linewidths": 1.2, "zorder": 4}
    lo, hi = scan["cv_rmse"].min(), scan["cv_rmse"].max()
    if constant is None:
        bottom, top = lo - 0.25 * (hi - lo), hi + 0.1 * (hi - lo)  # room for the "ref" label under the lowest points
    else:
        bottom, top = 0, 1.3 * max(constant, lo)
    off_scale = False
    for ax, window in zip(axes, windows):
        d = scan[scan["window"] == window].dropna(subset=["cv_rmse"]).sort_values("ref").set_index("ref")
        ax.plot(d.index, d["cv_rmse"], color=color, lw=1.5, zorder=2)
        if constant is not None:
            ax.axhline(constant, color=INK_MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        above = d.index[d["cv_rmse"] > top]
        if len(above):
            off_scale = True
            ax.scatter(above, np.full(len(above), top), marker="^", s=0.7 * MARKER_SIZE, color=color,
                       edgecolors=SURFACE, linewidths=0.8, clip_on=False, zorder=4)
        within = d["excess_mse"] <= d["excess_se"]
        ax.scatter(d.index[within], d.loc[within, "cv_rmse"], s=12, color=INK_SECONDARY, lw=0, zorder=3)
        lowest, pick = d["cv_rmse"].idxmin(), d.index[within].min()
        if lowest != pick:
            ax.scatter(lowest, d.loc[lowest, "cv_rmse"], edgecolors=INK_SECONDARY, **ring)
        ref = configured.get(window)
        if ref is not None and ref != pick and ref in d.index:
            ax.scatter(ref, d.loc[ref, "cv_rmse"], marker="D", edgecolors=INK, **{**ring, "s": 0.8 * MARKER_SIZE})
            ax.annotate(f"config: {ref}", (ref, d.loc[ref, "cv_rmse"]), xytext=(0, 9), va="bottom", **label)
        ax.scatter(pick, d.loc[pick, "cv_rmse"], s=MARKER_SIZE, color=INK, edgecolors=SURFACE, linewidths=1.0, zorder=5)
        ax.annotate(f"ref {pick}", (pick, d.loc[pick, "cv_rmse"]), xytext=(0, -13), va="top", **label)

        last = int(d["last"].iloc[0]) if "last" in d else window
        ax.set_title(f"First {last} cycles")
        ax.set_xlim(d.index.min() - 0.5, d.index.max() + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_xlabel("Reference cycle")
    axes[0].set_ylim(bottom, top)
    axes[0].set_ylabel(ylabel)

    handles = [
        Line2D([], [], color=color, lw=1.5),
        Line2D([], [], ls="", marker="o", markersize=4, markerfacecolor=INK_SECONDARY, markeredgewidth=0),
        Line2D([], [], ls="", marker="o", markersize=7, markerfacecolor=INK, markeredgecolor=SURFACE),
        Line2D([], [], ls="", marker="o", markersize=7, markerfacecolor=SURFACE, markeredgecolor=INK_SECONDARY),
        Line2D([], [], ls="", marker="D", markersize=6, markerfacecolor=SURFACE, markeredgecolor=INK),
    ]
    labels = ["CV RMSE on the training cells", "Within 1 SE of the lowest", "Chosen: the earliest of those",
              "Lowest CV RMSE", "Reference cycle in the config"]
    if constant is not None:
        handles.append(Line2D([], [], color=INK_MUTED, lw=1.0, ls=(0, (4, 3))))
        labels.append("Predicting the mean (no feature)")
    if off_scale:
        handles.append(Line2D([], [], ls="", marker="^", markersize=6, markerfacecolor=color, markeredgecolor=SURFACE))
        labels.append("Off the scale")
    fig.legend(handles, labels, loc="outside lower center", ncols=4 if len(handles) > 6 else 3)
    fig.suptitle(title, fontsize=11, fontweight="semibold")
    return fig


WINDOW_METHODS = {"elastic_net": "Elastic net", "gp": "GP", "deep_ensemble": "Ensemble"}


def window_label(method, feature_set):
    """Panel title for one method on one feature set: 'Elastic net, full features',
    'GP, full features', 'Ensemble, curves + full'."""
    if method in UNCERTAINTY_METHODS:
        return uncertainty_label(f"{method}_{feature_set}")
    return f"{WINDOW_METHODS.get(method, method)}, {feature_set} features"


def plot_scores_by_window(scores, title, ylabel, reference=None, percent=False, sd_label=None):
    """One score against the number of cycles used: a row per method, a column per feature set,
    a line per split.

    `scores` has columns method, feature_set, window, split and value, plus an optional `sd`
    drawn as error bars (the SD over the deep ensemble's repeats); `sd_label` names them in the
    legend. `reference` draws a horizontal line, labeled with its value (e.g. the nominal
    coverage). The x axis is logarithmic, with a tick at each window.
    """
    methods = list(dict.fromkeys(scores["method"]))
    feature_sets = list(dict.fromkeys(scores["feature_set"]))
    windows = sorted(set(scores["window"]))
    fig = Figure(figsize=(3.0 * len(feature_sets), 2.5 * len(methods) + 0.9), layout="constrained")
    grid = fig.subplots(len(methods), len(feature_sets), sharex=True, sharey=True, squeeze=False)
    for r, method in enumerate(methods):
        for c, fs in enumerate(feature_sets):
            ax = grid[r, c]
            d = scores[(scores["method"] == method) & (scores["feature_set"] == fs)]
            if d.empty:
                ax.set_visible(False)
                continue
            if reference is not None:
                ax.axhline(reference, color=INK_MUTED, lw=0.8, zorder=1)
            for z, split in enumerate(SPLITS):
                s = d[d["split"] == split].sort_values("window")
                if s.empty:
                    continue
                sd = s["sd"].to_numpy() if "sd" in s and s["sd"].notna().all() else None
                ax.errorbar(s["window"], s["value"], yerr=sd, color=SPLIT_COLORS[split], lw=1.5, marker="o",
                            markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.0, elinewidth=1.0, capsize=2.5,
                            zorder=2 + z, clip_on=False)
            ax.set_title(window_label(method, fs))
            ax.set_xscale("log")
            ax.set_xlim(windows[0] / 1.3, windows[-1] * 1.3)
            ax.xaxis.set_major_locator(FixedLocator(windows))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
            if percent:  # ticks on whole percents (steps of 1, 2 or 5 points), so no 97.5% shows as "98%"
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10], min_n_ticks=3))
                ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            elif scores["value"].abs().max() >= 1000:
                ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _label_outer(grid, "Cycles used", ylabel)

    handles = [
        Line2D([], [], color=SPLIT_COLORS[s], lw=1.5, marker="o", markersize=6, markeredgecolor=SURFACE,
               label=SPLIT_LABELS[s])
        for s in SPLITS
    ]
    if reference is not None:
        shown = f"{reference:.0%}" if percent else f"{reference:g}"
        handles.append(Line2D([], [], color=INK_MUTED, lw=0.8, label=f"Nominal {shown}"))
    if sd_label and "sd" in scores and scores["sd"].notna().any():
        handles.append(Line2D([], [], color=INK_SECONDARY, ls="", marker="|", markersize=10, markeredgewidth=1.0,
                              label=sd_label))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    fig.suptitle(title, fontsize=11, fontweight="semibold")
    return fig
