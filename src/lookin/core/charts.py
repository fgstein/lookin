"""Every chart Lookin draws, as a function of the numbers it shows.

The tabs, the exported report and the MCP endpoint all draw through here,
so a chart an agent asks for is the very picture the tab shows -- same
binning, same colours, same captions. Each function takes plain inputs
(the core result objects, a dict of experiment name -> colour) and returns
a matplotlib Figure, never a widget or a file: the caller decides whether
it becomes an <img>, a slide or a PNG on disk (see figure_png).

Experiment groups (core/experiment_groups.py): a chart that draws several
experiments takes `labels`, name -> the name its legend gives it, as
AppState.chart_labels returns it. None -- no experiment drawn as a group --
draws exactly what it always did. A dict changes the names, and the legend
shows each (name, color) once; the data drawn never depends on it. The
legends that print a number per experiment (AUC, AP, AURC) print none
while groups are drawn: one entry stands for several curves, and one
number for all of them would be wrong.

Nothing here computes a metric. What a chart shows is computed in
core/metrics.py, core/calibration.py, core/slices.py and friends; this only
lays it out, which is what makes "the agent's chart and the tab's chart
disagree" impossible rather than unlikely.
"""
from __future__ import annotations

import io

import numpy as np

from lookin.core import class_focus as cf
from lookin.core import slices as sl
from lookin.core.chart_style import (
    GRID_MAJOR, GRID_NONE, layout_with_legends_below, legend_below, legend_name, short_name,
    style_axes, subplots,
)

# One series in a single-series chart (a column histogram).
BAR_COLOR = "#2550C8"
# The wrong predictions and the mean confidence, in every calibration chart.
WRONG_COLOR = "#d62728"

# Per-class metrics that count rows rather than score them: no [0, 1] axis.
COUNT_METRICS = {"support"}

# Past this many distinct values a categorical column is drawn as sorted
# sizes rather than one bar per value; the RANKED_NAMED largest and
# smallest are named under it.
RANKED_CATEGORIES_MIN = 60
RANKED_NAMED = 5
# "Fewer than this many" is the count reported for the long tail.
RANKED_SMALL = 10

# Slices drawn in a slice chart. A hundred-value categorical column is
# legitimate in a table (it scrolls) but unreadable as a chart.
MAX_CHART_SLICES = 30
# The count bars of a slice chart are background, not a series: a neutral
# grey that no experiment color can be confused with, and an axis labelled
# in the same grey so the eye reads it as the context it is.
COUNT_BAR_COLOR = "#ccd1d9"
COUNT_AXIS_COLOR = "#7b828d"

# A confusion matrix is drawn cell by cell, with its counts, up to this
# many classes; past it, the focus classes are, plus the whole-matrix
# overview (class_focus.overview_figure).
CONFUSION_CELLS_MAX = cf.FOCUS_MAX


def figure_png(fig, dpi: int = 130) -> bytes:
    """A figure as PNG bytes, white background (as every chart is shown)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


# ---- per-class metrics ----------------------------------------------------

def class_tick_labels(labels: list, per_class_by_name: dict) -> tuple:
    """"car" -> "car [126]", where 126 is that class's support (ground-truth
    row count) in the first experiment that has it. Also returns the labels
    whose support is not the same number in every experiment, so the caller
    can flag that the single count shown is not universal -- this happens
    when experiments don't share the exact same uuid overlap with the
    dataset."""
    tick_labels = []
    uneven = set()
    for label in labels:
        supports = [
            int(pc.loc[label, "support"])
            for pc in per_class_by_name.values()
            if label in pc.index and pc.loc[label, "support"] == pc.loc[label, "support"]
        ]
        if supports:
            tick_labels.append(f"{label} [{supports[0]}]")
            if len(set(supports)) > 1:
                uneven.add(label)
        else:
            tick_labels.append(label)
    return tick_labels, uneven


def _name_in_legend(name, names: dict | None) -> str:
    return legend_name(names.get(name, name) if names else name)


def per_class_bars(per_class_by_name: dict, metric: str, labels: list, colors: dict,
                   names: dict | None = None, title: str | None = None) -> tuple:
    """(figure, uneven_support): one group of bars per class, one bar per
    experiment. `per_class_by_name` maps an experiment to its per-class
    table indexed by label (ExperimentMetrics.per_class.set_index("label")).
    `labels` are the classes; `names` the experiment groups' names (see the
    module docstring)."""
    n_exp = len(per_class_by_name)
    fig_width = max(6.0, min(18.0, len(labels) * (0.5 + 0.13 * n_exp)))
    fig, ax = subplots(figsize=(fig_width, 4.3))
    width = 0.8 / max(n_exp, 1)
    x = np.arange(len(labels))
    for i, (name, per_class) in enumerate(per_class_by_name.items()):
        values = [per_class[metric].get(label, np.nan) for label in labels]
        offset = (i - (n_exp - 1) / 2) * width
        ax.bar(x + offset, values, width, label=_name_in_legend(name, names), color=colors.get(name))
    ax.set_xticks(x)
    tick_labels, uneven = class_tick_labels(labels, per_class_by_name)
    ax.set_xticklabels(tick_labels, rotation=45, ha="right")
    ax.set_ylabel(metric)
    if metric in COUNT_METRICS:
        ax.set_ylabel(f"{metric} (rows)")
    else:
        ax.set_ylim(0, 1.05)
    ax.set_title(title or f"Per-class {metric} by experiment")
    style_axes(ax, x=GRID_NONE)
    legend_below(ax)
    layout_with_legends_below(fig)
    return fig, uneven


def roc_pr_curves(curves_by_name: dict, target: str, colors: dict, labels: dict | None = None):
    """ROC and Precision-Recall side by side, one line per experiment.
    `curves_by_name` holds drawable CurveData (no disabled_reason). With
    `labels` (experiment groups), the legend has no AUC / AP."""
    n_curves = len(curves_by_name)
    fig, (ax1, ax2) = subplots(1, 2, figsize=(11, 4.4))
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    iso_f1_lines(ax2)
    for name, curve in curves_by_name.items():
        color = colors.get(name)
        shown = _name_in_legend(name, labels)
        ax1.plot(curve.fpr, curve.tpr, color=color,
                 label=shown if labels else f"{shown} (AUC={curve.roc_auc:.3f})")
        ax2.plot(curve.recall, curve.precision, color=color,
                 label=shown if labels else f"{shown} (AP={curve.average_precision:.3f})")
    ax1.set_xlabel("False positive rate")
    ax1.set_ylabel("True positive rate")
    ax1.set_title(f"ROC curve — {target}")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title(f"Precision-Recall curve — {target}")
    # Both are rates: the same square [0, 1] whatever the curves reach, so
    # two charts (or two classes) are compared at a glance.
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    style_axes(ax1)
    style_axes(ax2)
    for ax in (ax1, ax2):
        legend_below(ax, fontsize=7)
    layout_with_legends_below(fig)
    return fig


# The F1 values an iso-F1 line is drawn for, and its grey: light enough to
# read as background behind the experiments' curves.
ISO_F1_VALUES = (0.2, 0.4, 0.6, 0.8)
ISO_F1_COLOR = "#c3c7ce"


def iso_f1_lines(ax) -> None:
    """On a precision-recall Axes, the curves of constant F1: every point
    of the one marked 0.6 has F1 = 0.6, so where an experiment's curve
    crosses them is its best F1 at a glance."""
    for f1 in ISO_F1_VALUES:
        recall = np.linspace(f1 / 2 + 1e-3, 1, 200)
        precision = f1 * recall / (2 * recall - f1)
        keep = precision <= 1.02
        ax.plot(recall[keep], precision[keep], color=ISO_F1_COLOR, linewidth=0.8, zorder=1)
        ax.annotate(f"F1={f1:.1f}", xy=(0.995, precision[-1]), xytext=(-2, 2), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6.5, color="#9aa0aa")


# ---- confusion matrices ---------------------------------------------------

def confusion_matrix(confusion, title: str, focus: list | None = None):
    """The matrix cell by cell with its counts. With `focus`, only those
    classes, plus an "(other)" column counting the crops predicted as any
    class outside them -- the way a many-class matrix is shown."""
    if focus is not None:
        grid, other = cf.focus_matrix(confusion, focus)
        shown = grid.copy()
        shown["(other)"] = other
        n = len(grid)
        counts = shown.to_numpy()
        columns, rows = list(shown.columns), list(shown.index)
        scale = grid.to_numpy().max() or 1
        coloured = np.where(np.arange(n + 1) < n, counts, 0)
    else:
        counts = confusion.to_numpy()
        columns, rows = list(confusion.columns), list(confusion.index)
        scale = counts.max() or 1
        coloured = counts
    side = max(4.0, 0.42 * len(columns) + 2.2)
    fig, ax = subplots(figsize=(side, side * 0.9))
    ax.imshow(coloured, cmap="Blues")
    ax.set_xticks(range(len(columns)), columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    for i in range(len(rows)):
        for j in range(len(columns)):
            value = int(counts[i, j])
            if value:
                dark = coloured[i, j] > scale * 0.55
                ax.text(j, i, str(value), ha="center", va="center", fontsize=7,
                        color="white" if dark else "black")
    fig.tight_layout()
    return fig


def confusion_change(before, after, title: str, focus: list | None = None):
    """after - before, cell by cell, in red where the rule adds crops and
    blue where it removes them -- the Decision Rule tab's "what moved".
    Both matrices are indexed by label; a class missing from one counts 0
    there. With `focus`, only those classes, plus an "(other)" column."""
    labels = list(dict.fromkeys(list(before.index) + list(after.index) + list(before.columns)
                                + list(after.columns)))
    b = before.reindex(index=labels, columns=labels, fill_value=0)
    a = after.reindex(index=labels, columns=labels, fill_value=0)
    if focus is not None:
        shown = [label for label in focus if label in labels]
        rest = [label for label in labels if label not in set(shown)]
        diff = (a - b).loc[shown]
        grid = diff[shown].copy()
        grid["(other)"] = diff[rest].sum(axis=1) if rest else 0
        rows, columns, counts = shown, list(grid.columns), grid.to_numpy()
    else:
        diff = a - b
        rows, columns, counts = labels, labels, diff.to_numpy()
    counts = counts.astype(np.int64)
    scale = max(1, int(np.abs(counts).max()) if counts.size else 1)
    side = max(4.0, 0.42 * len(columns) + 2.2)
    fig, ax = subplots(figsize=(side, side * 0.9))
    ax.imshow(counts, cmap="RdBu_r", vmin=-scale, vmax=scale)
    ax.set_xticks(range(len(columns)), columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    for i in range(len(rows)):
        for j in range(len(columns)):
            value = int(counts[i, j])
            if value:
                strong = abs(value) > scale * 0.55
                ax.text(j, i, f"{value:+d}", ha="center", va="center", fontsize=7,
                        color="white" if strong else "black")
    fig.tight_layout()
    return fig


# ---- decision rule --------------------------------------------------------

# Points drawn per curve of a class's bias sweep: past it the sweep is
# thinned (it has one point per distinct breakpoint, which is up to one per
# row), keeping the current point.
SWEEP_POINTS_MAX = 2500
SWEEP_COLOR = "#2550C8"
OVR_COLOR = "#7b828d"


def _thinned(n: int, keep: int) -> np.ndarray:
    if n <= SWEEP_POINTS_MAX:
        return np.arange(n)
    picked = np.unique(np.r_[np.linspace(0, n - 1, SWEEP_POINTS_MAX).astype(int), keep])
    return picked


def decision_rule_sweep(sweep, objective_label: str = "", ovr=None, plain=None):
    """One class's bias swept with the other biases fixed
    (decision_rule.ClassSweep). Left: the precision-recall curve the
    deployable rule draws -- argmax with this bias -- over the one-vs-rest
    curve of the same class (`ovr`: (recall, precision), the reference that
    no single-label rule can reach), with the current point and the plain
    argmax's (`plain`: (recall, precision)). Right: the class's F1 and the
    objective against its bias."""
    fig, (ax1, ax2) = subplots(1, 2, figsize=(11, 4.4))
    iso_f1_lines(ax1)
    keep = _thinned(len(sweep.bias), sweep.current)
    if ovr is not None:
        recall, precision = ovr
        f1 = np.where(recall + precision > 0, 2 * recall * precision / np.maximum(recall + precision, 1e-12), 0.0)
        ax1.plot(recall, precision, color=OVR_COLOR, linestyle="--", linewidth=1.2,
                 label=f"One-vs-rest on its own score (F1-max={f1.max():.3f})")
    valid = ~np.isnan(sweep.precision[keep]) & ~np.isnan(sweep.recall[keep])
    ax1.plot(sweep.recall[keep][valid], sweep.precision[keep][valid], color=SWEEP_COLOR, linewidth=1.6,
             label=f"Argmax with this class's bias (best F1={np.nanmax(sweep.f1):.3f})")
    if plain is not None and plain[1] == plain[1]:
        ax1.plot([plain[0]], [plain[1]], marker="o", markersize=8, markerfacecolor="white",
                 markeredgecolor="black", linestyle="none", label="Plain argmax (every bias 0)", zorder=5)
    cur = sweep.current
    if sweep.precision[cur] == sweep.precision[cur]:
        ax1.plot([sweep.recall[cur]], [sweep.precision[cur]], marker="o", markersize=8, color=SWEEP_COLOR,
                 linestyle="none", label=f"Current bias ({sweep.current_bias:+.3f})", zorder=6)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.set_title(f"Precision-recall of {sweep.label}", fontsize=10)

    bias = sweep.bias[keep]
    ax2.step(bias, sweep.f1[keep], where="mid", color=SWEEP_COLOR, linewidth=1.4, label=f"F1 of {sweep.label}")
    if objective_label and not np.all(np.isnan(sweep.objective)):
        ax2.step(bias, sweep.objective[keep], where="mid", color="#d62728", linewidth=1.4, label=objective_label)
    ax2.axvline(sweep.current_bias, color="black", linewidth=0.9, linestyle=":")
    ax2.set_xlabel(f"Bias of {sweep.label} (log-score units)")
    ax2.set_ylabel("Score")
    ax2.set_title(f"Against the bias of {sweep.label}, the others fixed", fontsize=10)
    finite = sweep.edges[np.isfinite(sweep.edges)]
    if finite.size:
        lo, hi = np.quantile(finite, [0.01, 0.99])
        pad = max(0.5, 0.1 * (hi - lo))
        ax2.set_xlim(min(lo, sweep.current_bias) - pad, max(hi, sweep.current_bias) + pad)
    for ax in (ax1, ax2):
        style_axes(ax)
        legend_below(ax, fontsize=7)
    layout_with_legends_below(fig)
    return fig


# ---- calibration ----------------------------------------------------------

def reliability_diagram(name: str, data, color: str, label: str | None = None):
    """A bar per confidence bin with its actual accuracy, the mean
    confidence per bin in red, the diagonal for perfect calibration; below,
    the bins' share of all predictions on a log scale (the same binning
    ECE/MCE are computed from). None when the scores are not probabilities
    (data.disabled_reason says why). `label`: what the title calls the
    experiment, its group's name when it is drawn as one."""
    if data.disabled_reason:
        return None
    width = 1.0 / len(data.bin_centers)
    fig, (ax1, ax2) = subplots(2, 1, figsize=(4.6, 5.4),
                               gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="perfect calibration")
    ax1.bar(data.bin_centers, np.nan_to_num(data.bin_accuracy), width=width * 0.9,
            color=color, edgecolor="black", linewidth=0.4, label="accuracy")
    ax1.plot(data.bin_centers, data.bin_confidence, color=WRONG_COLOR, marker="o",
             markersize=3, linewidth=1.2, label="mean confidence")
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("accuracy")
    ax1.set_title(f"{short_name(label or name)} — ECE={data.ece:.3f} · MCE={data.mce:.3f}", fontsize=11)
    ax1.legend(fontsize=7, loc="upper left")

    ax2.bar(data.bin_centers, data.bin_fraction, width=width * 0.9, color=color)
    ax2.set_yscale("log")
    ax2.set_xlabel("predicted confidence")
    ax2.set_ylabel("fraction\n(log)", fontsize=9)
    ax2.set_xlim(0, 1)
    style_axes(ax1)
    style_axes(ax2)
    fig.tight_layout()
    return fig


def confidence_split_histogram(name: str, hist, color: str, label: str | None = None):
    """Where the correct and the wrong predictions sit on the confidence
    axis: two separated humps mean an operating point exists. `label` as
    in reliability_diagram."""
    centers = (hist.edges[:-1] + hist.edges[1:]) / 2
    width = (hist.edges[1] - hist.edges[0]) * 0.9
    fig, ax = subplots(figsize=(4.6, 3.4))
    ax.bar(centers, hist.correct, width=width, color=color, label="correct")
    ax.bar(centers, hist.wrong, width=width, bottom=hist.correct, color=WRONG_COLOR, label="wrong")
    ax.set_yscale("log")
    ax.set_xlabel("predicted confidence")
    ax.set_ylabel("crops (log)")
    ax.set_title(f"{short_name(label or name)} — confidence of right vs. wrong", fontsize=10)
    style_axes(ax)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def risk_coverage(curves_by_name: dict, colors: dict, labels: dict | None = None):
    """Risk-coverage, one line per experiment (calibration.RiskCoverage).
    With `labels` (experiment groups), the legend has no AURC."""
    fig, ax = subplots(figsize=(7.4, 4.4))
    for name, curve in curves_by_name.items():
        if not len(curve.coverage):
            continue
        shown = _name_in_legend(name, labels)
        ax.plot(curve.coverage, curve.risk, color=colors.get(name),
                label=shown if labels else f"{shown} (AURC={curve.aurc:.4f})")
    ax.set_xlabel("Coverage -- share of crops the model is allowed to decide")
    ax.set_ylabel("Selective risk -- error rate among those")
    ax.set_title("Risk-coverage: what abstaining buys")
    ax.set_xlim(0, 1)
    style_axes(ax)
    # One entry per experiment, under the plot: the interesting part of a
    # risk-coverage curve is its right-hand end.
    legend_below(ax)
    layout_with_legends_below(fig)
    return fig


# ---- dataset columns ------------------------------------------------------

def column_chart(column: str, series, is_numeric: bool) -> tuple:
    """(figure, notes) for one dataset column: a histogram for a numeric
    column, a bar per value for a categorical one, and past
    RANKED_CATEGORIES_MIN values the sorted sizes on a log scale with the
    extremes named in the notes."""
    fig, ax = subplots(figsize=(9.5, 3.2))
    notes = []
    if is_numeric:
        # An inf has no bin: numpy refuses the whole histogram. Drawn
        # without, and said so.
        finite = series[np.isfinite(series.to_numpy(dtype=float))]
        if len(finite) < len(series):
            notes.append(f"{len(series) - len(finite):,} infinite value(s) not drawn.")
        ax.hist(finite, bins=40, color=BAR_COLOR, edgecolor="white")
        ax.set_title(f"{column}", fontsize=12)
        ax.set_ylabel("count", fontsize=10)
        style_axes(ax)
    elif series.nunique() > RANKED_CATEGORIES_MIN:
        counts = series.value_counts().sort_values(ascending=False)
        ranks = np.arange(1, len(counts) + 1)
        ax.fill_between(ranks, counts.values, step="mid", color=BAR_COLOR, alpha=0.35)
        ax.step(ranks, counts.values, where="mid", color=BAR_COLOR)
        ax.set_yscale("log")
        ax.set_xlim(0.5, len(counts) + 0.5)
        ax.set_title(f"{column} -- {len(counts):,} values, largest first", fontsize=12)
        ax.set_xlabel("rank", fontsize=10)
        ax.set_ylabel("count (log scale)", fontsize=10)
        style_axes(ax)

        def named(part) -> str:
            return ", ".join(f"{label} ({int(n):,})" for label, n in part.items())

        notes = [f"Largest: {named(counts.head(RANKED_NAMED))}",
                 f"Smallest: {named(counts.tail(RANKED_NAMED)[::-1])}",
                 f"Median {int(counts.median()):,} per value; "
                 f"{int((counts < RANKED_SMALL).sum()):,} value(s) with fewer than {RANKED_SMALL}."]
    else:
        counts = series.value_counts().sort_values(ascending=False)
        ax.bar(counts.index.astype(str), counts.values, color=BAR_COLOR)
        ax.set_title(f"{column}", fontsize=12)
        ax.set_ylabel("count", fontsize=10)
        for label in ax.get_xticklabels():
            label.set_fontsize(9)
            if len(counts) > 12:
                label.set_rotation(45)
                label.set_ha("right")
        style_axes(ax, x=GRID_NONE)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    return fig, notes


# ---- slices ---------------------------------------------------------------

def _counts_agree(rows_by_name: dict, names: list, values: list) -> bool:
    """Whether every experiment holds the same number of crops in every
    slice, which is the normal case -- n comes from the dataset, not from
    the model. They only diverge when the experiments join different
    subsets of it (partial uuid overlap)."""
    if not values:
        return True
    return all(len({rows_by_name[name][v].n for name in names}) == 1 for v in values)


def slice_chart(ordered_values: list, reports: dict, metric: str, metric_label: str, column: str,
                colors: dict, class_label=None, labels: dict | None = None) -> tuple:
    """(figure, notes): a metric per slice of `column`, one marked line per
    experiment (with its interval), over grey bars counting the crops in
    each slice -- reading a 0.42 without seeing that it rests on nine crops
    is the mistake this arrangement makes hard. `reports` maps an
    experiment to its slices.SliceReport; `labels` are the experiment
    groups' names (see the module docstring)."""
    values = ordered_values[:MAX_CHART_SLICES]
    names = list(reports)
    rows_by_name = {name: {row.value: row for row in report.rows} for name, report in reports.items()}
    n_exp = len(names)
    fig_width = max(6.0, min(18.0, len(values) * (0.5 + 0.06 * n_exp)))
    counts_agree = _counts_agree(rows_by_name, names, values)
    fig, ax_counts = subplots(figsize=(fig_width, 4.8))
    ax_metric = ax_counts.twinx()
    ax_metric.yaxis.tick_left()
    ax_metric.yaxis.set_label_position("left")
    ax_counts.yaxis.tick_right()
    ax_counts.yaxis.set_label_position("right")
    x = np.arange(len(values))
    if counts_agree:
        ax_counts.bar(x, [rows_by_name[names[0]][v].n for v in values], width=0.68, color=COUNT_BAR_COLOR,
                      label="crops in slice")
    else:
        bar_width = 0.68 / max(n_exp, 1)
        for i, name in enumerate(names):
            ax_counts.bar(x + (i - (n_exp - 1) / 2) * bar_width, [rows_by_name[name][v].n for v in values],
                          bar_width, color=colors.get(name), alpha=0.28,
                          label=f"crops in slice ({_name_in_legend(name, labels)})")
    ax_counts.set_ylabel("crops in slice", color=COUNT_AXIS_COLOR, fontsize=9)
    ax_counts.tick_params(axis="y", colors=COUNT_AXIS_COLOR, labelsize=8)
    ax_counts.set_ylim(0, max([rows_by_name[name][v].n for name in names for v in values] or [1]) * 1.15)
    for name in names:
        rows = [rows_by_name[name][v] for v in values]
        heights = [sl.metric_value(row, metric, class_label) for row in rows]
        color = colors.get(name)
        intervals = [sl.metric_interval(row, metric, class_label) for row in rows]
        if any(low == low for low, _ in intervals):
            lows = [max(0.0, hh - low) if low == low else 0.0 for hh, (low, _) in zip(heights, intervals)]
            highs = [max(0.0, high - hh) if high == high else 0.0 for hh, (_, high) in zip(heights, intervals)]
            ax_metric.errorbar(x, heights, yerr=[lows, highs], label=_name_in_legend(name, labels), color=color, marker="o",
                               markersize=5, linewidth=1.8, capsize=3, elinewidth=0.9, ecolor=color, alpha=0.95)
        else:
            ax_metric.plot(x, heights, label=_name_in_legend(name, labels), color=color, marker="o", markersize=5,
                           linewidth=1.8)
        overall = sl.metric_value(reports[name].overall, metric, class_label)
        if overall == overall:
            ax_metric.axhline(overall, color=color, linestyle="--", linewidth=1, alpha=0.6)
    ax_metric.set_ylabel(metric_label)
    if metric in sl.SIGNED_METRICS:
        ax_metric.set_ylim(-1.05, 1.05)
    elif metric not in sl.COUNT_METRICS and metric not in sl.UNBOUNDED_METRICS \
            and metric != sl.METRIC_MEAN_CONFIDENCE:
        ax_metric.set_ylim(0, 1.05)
    ax_counts.set_xticks(x)
    ax_counts.set_xticklabels(values, rotation=45, ha="right", fontsize=8)
    ax_counts.set_xlim(-0.7, len(values) - 0.3)
    ax_metric.set_title(f"{metric_label} by {column} (dashed line: all rows)")
    style_axes(ax_counts, x=GRID_MAJOR, y=GRID_NONE)
    style_axes(ax_metric, x=GRID_NONE)
    handles = ax_metric.get_legend_handles_labels()[0] + ax_counts.get_legend_handles_labels()[0]
    labels = ax_metric.get_legend_handles_labels()[1] + ax_counts.get_legend_handles_labels()[1]
    legend_below(ax_metric, handles, labels)
    layout_with_legends_below(fig)
    notes = ["Bars are the number of crops in each slice (right axis); the marked lines are the "
             "metric (left axis). The line follows the order chosen, so it traces a real trend "
             "only when the slices are ordered by value."]
    if not counts_agree:
        notes.append("The experiments do not cover the same rows, so each gets its own count bars.")
    if len(ordered_values) > MAX_CHART_SLICES:
        notes.append(f"Chart shows the first {MAX_CHART_SLICES} slices in this order, of "
                     f"{len(ordered_values)}.")
    return fig, notes


# ---- uncertainty -----------------------------------------------------------

def metric_intervals(intervals_by_name: dict, metric_label: str, colors: dict,
                     names: dict | None = None, row_intervals_by_name: dict | None = None):
    """A forest plot: one row per experiment, its value as a dot and its
    bootstrap interval as a bar (core/uncertainty.py). `intervals_by_name`
    maps an experiment to an uncertainty.Interval; with
    `row_intervals_by_name` (a cluster bootstrap), the row-by-row interval
    is drawn thin under the clustered one. Two experiments whose bars
    overlap widely are not told apart by these rows."""
    items = list(intervals_by_name.items())
    fig, ax = subplots(figsize=(7.5, max(1.6, 0.42 * len(items) + 1.1)))
    y = np.arange(len(items))[::-1]
    for yy, (name, iv) in zip(y, items):
        color = colors.get(name)
        if row_intervals_by_name and name in row_intervals_by_name:
            r = row_intervals_by_name[name]
            if r.low == r.low:
                ax.plot([r.low, r.high], [yy - 0.18, yy - 0.18], color=color, linewidth=1.2, alpha=0.5)
        if iv.low == iv.low:
            ax.plot([iv.low, iv.high], [yy, yy], color=color, linewidth=3.2, solid_capstyle="round")
        ax.plot([iv.value], [yy], marker="o", markersize=7, color=color, markeredgecolor="white")
    ax.set_yticks(y)
    ax.set_yticklabels([short_name(_name_in_legend(name, names)) for name, _ in items], fontsize=9)
    ax.set_xlabel(metric_label)
    ax.set_title(f"{metric_label}: value and 95% bootstrap interval")
    style_axes(ax, y=GRID_NONE)
    fig.tight_layout()
    return fig


# ---- embeddings -----------------------------------------------------------

def projection_scatter(coords, groups, title: str, colors_by_group: dict | None = None,
                       prototypes=None, max_legend: int = 20):
    """A 2D projection as a scatter, one colour per group (the class, or
    any column). `prototypes` is an optional (coords, groups) pair drawn as
    stars over the cloud. Past `max_legend` groups the legend is left out:
    a legend of a thousand classes is a wall, not a key."""
    from lookin.core.point_coloring import categorical_colors

    coords = np.asarray(coords, dtype=float)
    groups = np.asarray([str(g) for g in groups])
    names = sorted(set(groups.tolist()))
    colors = dict(colors_by_group or {})
    missing = [n for n in names if n not in colors]
    colors.update(zip(missing, categorical_colors(len(missing))))
    fig, ax = subplots(figsize=(7.2, 6.6))
    size = max(2.0, min(14.0, 6000.0 / max(len(coords), 1)))
    for name in names:
        mask = groups == name
        ax.scatter(coords[mask, 0], coords[mask, 1], s=size, color=colors[name], label=name,
                   alpha=0.8, linewidths=0)
    if prototypes is not None:
        p_coords, p_groups = prototypes
        p_coords = np.asarray(p_coords, dtype=float)
        for (px, py), g in zip(p_coords, p_groups):
            ax.scatter([px], [py], marker="*", s=180, color=colors.get(str(g), "#333333"),
                       edgecolors="black", linewidths=0.8, zorder=5)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    if len(names) <= max_legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False, markerscale=2.5)
    fig.tight_layout()
    return fig


# ---- one model, several datasets (core/embedding_compare.py) -----------------

# One marker per compared experiment, so its points stay its own whatever
# they are colored by.
COMPARISON_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h")


def _comparison_points(members, cmap, color_by, colors):
    from lookin.core import embedding_compare as ec

    out = []
    for i, (member, rows, pts) in enumerate(zip(members, cmap.rows, cmap.points)):
        groups = ec.point_groups(member, rows, color_by)
        out.append((member, np.asarray(pts, dtype=float), [colors.get(g, "#555555") for g in groups], groups,
                    COMPARISON_MARKERS[i % len(COMPARISON_MARKERS)]))
    return out


def _comparison_legend(ax, members, color_by, colors, max_legend: int = 20):
    from matplotlib.lines import Line2D

    from lookin.core import embedding_compare as ec

    handles = []
    for i, member in enumerate(members):
        color = colors.get(member.name, "#555555") if color_by == ec.COLOR_MEMBER else "#555555"
        handles.append(Line2D([], [], linestyle="", marker=COMPARISON_MARKERS[i % len(COMPARISON_MARKERS)],
                              color=color, label=legend_name(member.name)))
    if color_by != ec.COLOR_MEMBER and len(colors) <= max_legend:
        handles += [Line2D([], [], linestyle="", marker="o", color=c, label=str(g)) for g, c in colors.items()]
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False)


def _comparison_prototypes(ax, cmap, colors, color_by) -> None:
    from lookin.core import embedding_compare as ec

    if cmap.proto_points is None:
        return
    for (px, py), label in zip(np.asarray(cmap.proto_points, dtype=float), cmap.proto_labels):
        color = colors.get(label, "#333333") if color_by == ec.COLOR_CLASS else "#333333"
        ax.scatter([px], [py], marker="*", s=170, color=color, edgecolors="black", linewidths=0.8, zorder=5)


def embedding_comparison_overlay(members, cmap, color_by: str, colors: dict, title: str):
    """Every compared experiment's points on one map, one marker each; the
    model's prototypes (shared, once the comparison is allowed) as stars."""
    fig, ax = subplots(figsize=(7.6, 6.6))
    drawn = _comparison_points(members, cmap, color_by, colors)
    n = sum(len(d[1]) for d in drawn)
    size = max(3.0, min(16.0, 7000.0 / max(n, 1)))
    for member, pts, point_colors, _, marker in drawn:
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=size, c=point_colors, marker=marker, alpha=0.75, linewidths=0)
    _comparison_prototypes(ax, cmap, colors, color_by)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
    _comparison_legend(ax, members, color_by, colors)
    fig.tight_layout()
    return fig


def embedding_comparison_panels(members, cmap, color_by: str, colors: dict, title: str):
    """One panel per compared experiment, side by side on the same axes:
    the experiment's own points in color over every other experiment's in
    light grey, so where a base sits -- and where it does not -- reads at a
    glance."""
    drawn = _comparison_points(members, cmap, color_by, colors)
    count = len(drawn)
    ncols = min(count, 3)
    nrows = int(np.ceil(count / ncols))
    fig, axes = subplots(nrows, ncols, figsize=(4.2 * ncols, 4.2 * nrows + 0.4), squeeze=False)
    every = np.concatenate([d[1] for d in drawn]) if drawn else np.zeros((0, 2))
    if len(every):
        lo, hi = every.min(axis=0), every.max(axis=0)
        pad = (hi - lo) * 0.04 + 1e-9
    size = max(3.0, min(16.0, 3500.0 / max(max((len(d[1]) for d in drawn), default=1), 1)))
    for i, ax in enumerate(axes.ravel()):
        if i >= count:
            ax.axis("off")
            continue
        member, pts, point_colors, _, marker = drawn[i]
        others = [d[1] for j, d in enumerate(drawn) if j != i and len(d[1])]
        if others:
            rest = np.concatenate(others)
            ax.scatter(rest[:, 0], rest[:, 1], s=size * 0.7, color="#d5d9e0", linewidths=0, alpha=0.6)
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=size, c=point_colors, marker=marker, alpha=0.8, linewidths=0)
        _comparison_prototypes(ax, cmap, colors, color_by)
        if len(every):
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_title(short_name(member.name, 48), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    from lookin.core import embedding_compare as ec

    if color_by != ec.COLOR_MEMBER and count:
        _comparison_legend(axes.ravel()[min(count, ncols) - 1], [], color_by, colors)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig
