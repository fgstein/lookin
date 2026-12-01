"""One look for every chart the app draws: the style, the helpers that put
it on an Axes, and the colors that stand for an experiment or a value.

In core because three things draw charts -- the tabs, the exported report
(core/report_builder.py) and the MCP endpoint -- and all three have to agree
on what a Lookin chart looks like: a style that only applied to the charts
on screen would give the exported report a different typeface from the tab
it was exported from.

Nothing here is fetched: see CHART_SERIF_FONTS below, and CLAUDE.md for why
that matters.
"""
from __future__ import annotations

import threading

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import AutoMinorLocator, NullLocator

from lookin.core.point_coloring import QUALITATIVE


def subplots(nrows: int = 1, ncols: int = 1, *, figsize=None, dpi=None, **kwargs):
    """``plt.subplots`` without pyplot's global figure registry.

    Every browser tab is a session in the same server process, and requests
    run on a thread pool -- so two tabs (or an MCP call and a tab) can draw
    at the same moment. pyplot keeps every figure in one global registry
    that is not safe to touch from two threads at once, which is why the
    heavy rebuilds queue behind HEAVY_WORK_LOCK. A figure made here never
    enters that registry, so it can be drawn from any thread without that
    queue.

    The figure is otherwise identical: rcParams (the app style below) are
    read at creation as with pyplot, and plt.close() on it is a harmless
    no-op, so existing callers need no other change.
    """
    figure = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(figure)
    axes = figure.subplots(nrows, ncols, **kwargs)
    return figure, axes


# ---- one look for every chart in the app --------------------------------
# Every figure this app draws goes out as a PNG that ends up in a report, a
# slide or a paper, so they are typeset rather than merely plotted: a serif
# face and a grid dense enough to read a value off the axes.
#
# The font list is bounded by the offline rule (see CLAUDE.md): STIXGeneral
# and DejaVu Serif are both shipped *inside* matplotlib, so this resolves
# with no font on the machine and nothing fetched. STIXGeneral first because
# it is the Times-like face the scientific publishing world (and LaTeX's
# newtx/mathptmx) uses, which is what "looks like LaTeX" means here;
# matching mathtext to it keeps a $\mu$ in an axis label in the same
# typeface as the words beside it. Computer Modern (cmr10) would be the
# literal LaTeX face and is bundled too, but it has no minus sign glyph, so
# every negative tick label renders as a box.
CHART_SERIF_FONTS = ["STIXGeneral", "DejaVu Serif", "serif"]

# The two grid weights. Major is what values are read off; minor is there to
# subdivide it, so it has to be visible without competing with the data --
# hence the much lighter grey rather than a lower alpha, which would make a
# line under a filled bar change color with what is behind it.
GRID_MAJOR_STYLE = {"color": "#b4b9c2", "linewidth": 0.7, "linestyle": "-"}
GRID_MINOR_STYLE = {"color": "#dde0e6", "linewidth": 0.5, "linestyle": "-"}

# Which grid an axis gets. Keys, compared in code.
GRID_BOTH = "both"     # major and minor
GRID_MAJOR = "major"   # major only -- what a categorical axis gets, since
                       # there is nothing between two categories to subdivide
GRID_NONE = "none"


def apply_chart_style() -> None:
    """Set the rcParams every figure in the app inherits. Called once at
    import: the alternative, a style passed per figure, is the one that
    eventually gets forgotten on the chart nobody re-reads."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": CHART_SERIF_FONTS,
        "mathtext.fontset": "stix",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.axisbelow": True,   # data over the grid, never under it
        "axes.edgecolor": "#9aa0aa",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "legend.frameon": False,
        "legend.fontsize": 8,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": "#3c4148",
        "ytick.color": "#3c4148",
    })


apply_chart_style()


def style_axes(ax, x: str = GRID_BOTH, y: str = GRID_BOTH) -> None:
    """Put the app's grid on one Axes.

    Per axis rather than per figure because the two sides rarely want the
    same thing: a bar chart's x axis carries categories, where a minor tick
    halfway between "north" and "south" divides nothing, while its y axis is
    a scale where the minor lines are the point.

    Minor ticks are only *added* where there are none: a log axis already
    has its own decade subdivisions, and replacing those with evenly spaced
    ones would draw a grid that lies about the scale.
    """
    ax.set_axisbelow(True)
    for name, which in (("x", x), ("y", y)):
        axis = ax.xaxis if name == "x" else ax.yaxis
        if which == GRID_NONE:
            ax.grid(False, which="both", axis=name)
            continue
        ax.grid(True, which="major", axis=name, **GRID_MAJOR_STYLE)
        if which != GRID_BOTH:
            ax.grid(False, which="minor", axis=name)
            continue
        if isinstance(axis.get_minor_locator(), NullLocator) and axis.get_scale() == "linear":
            axis.set_minor_locator(AutoMinorLocator())
        ax.grid(True, which="minor", axis=name, **GRID_MINOR_STYLE)


# ---- legends outside the axes -------------------------------------------
# A legend in the corner of a plot covers data whenever there is enough of
# it to need a legend at all, and on a chart comparing experiments there
# always is. Every multi-series chart therefore puts it under the axes.
#
# Two calls, and in this order:
#
#     legend_below(ax)                 # draws the legend
#     layout_with_legends_below(fig)   # ...then makes room for it
#
# The legend is placed at the *figure's* bottom edge, not at the axes':
# anchoring it to the axes puts it on top of the rotated tick labels hanging
# below them. A figure legend is invisible to tight_layout(), so the room
# for it is taken out of tight_layout's `rect` -- which is what guarantees
# no overlap, since tight_layout fits the axes *and every label around
# them* inside what is left.
#
# That room is *measured* on the drawn legend, never estimated from its
# number of entries: an entry wrapped onto two lines, a title, a larger
# font all make the estimate short, and a short estimate is a legend
# printed over the plot. The figure grows by the legend's height instead
# of the axes shrinking to make room, so the plot keeps the size its
# chart asked for however many experiments are compared.

# An experiment name drawn in a chart title is cut past this many
# characters: a figure cannot show a tooltip, and a long name makes the
# figure as wide as the name, which shrinks the plot to fit the page.
CHART_NAME_MAX = 40
# A legend entry is never cut -- the legend is where a reader finds out
# which line is which experiment, and two names cut to the same prefix are
# indistinguishable. Past this many characters it wraps onto a second line.
LEGEND_NAME_WRAP = 100

# Space between the lowest tick label and the top of the legend.
LEGEND_GAP_INCHES = 0.15
# Space between two legends side by side (ROC and PR), and around a legend
# wider than its figure once the figure has been widened for it.
LEGEND_SIDE_GAP_INCHES = 0.3


def short_name(name, limit: int = CHART_NAME_MAX) -> str:
    """`name` cut to `limit` characters with an ellipsis, for chart text.
    The full name is in the page around the chart."""
    text = str(name)
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def legend_name(name, width: int = LEGEND_NAME_WRAP) -> str:
    """`name` whole, for a legend entry: wrapped (on separators where it
    can) rather than cut, so every experiment stays told apart."""
    text = str(name)
    if len(text) <= width:
        return text
    lines, rest = [], text
    while len(rest) > width:
        cut = max(rest.rfind(sep, 0, width + 1) for sep in (" ", "_", "-", "/", "."))
        cut = cut + 1 if cut > width // 2 else width
        lines.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    lines.append(rest)
    return "\n".join(lines)


def _handle_color(handle) -> str:
    """The color a legend handle is drawn in, as "#rrggbbaa" -- a line, a
    bar container, an errorbar container or a patch -- or "" when it has
    none matplotlib can tell."""
    from matplotlib.colors import to_hex

    inner = handle
    if hasattr(handle, "patches") and getattr(handle, "patches", None):
        inner = handle.patches[0]
    elif hasattr(handle, "lines") and getattr(handle, "lines", None):
        inner = handle.lines[0]
    for getter in ("get_color", "get_facecolor"):
        fn = getattr(inner, getter, None)
        if fn is None:
            continue
        try:
            return to_hex(fn(), keep_alpha=True)
        except (TypeError, ValueError):
            continue
    return ""


def unique_legend_entries(handles, labels) -> tuple:
    """(handles, labels) with each (label, color) pair once, first one kept.

    Experiment names are unique, so this changes nothing until experiments
    are drawn as a group (core/experiment_groups.py): the members of one
    group share its name and its color, and the legend then has one entry
    for the group. Same name and a *different* color stays two entries --
    two things drawn differently must never read as one."""
    seen = set()
    out_h, out_l = [], []
    for handle, label in zip(handles, labels):
        key = (label, _handle_color(handle))
        if key in seen:
            continue
        seen.add(key)
        out_h.append(handle)
        out_l.append(label)
    return out_h, out_l


def legend_below(ax, handles=None, labels=None, ncol: int = 1, fontsize: int = 8,
                 title: str | None = None):
    """Draw a legend at the bottom of the figure, to sit centred under `ax`.

    Centred under the axes rather than under the figure so that a figure
    holding two plots side by side (ROC and PR) gets one legend under each,
    each one under what it describes. One entry per line by default: the
    entries are experiment names, and side by side they would have to be
    cut to fit the width of the figure.

    Call layout_with_legends_below() once every legend is drawn: it is what
    makes the room and puts each legend under its axes.

    An entry repeated with the same color (the members of an experiment
    group) is shown once, see unique_legend_entries.
    """
    figure = ax.get_figure()
    if handles is None or labels is None:
        handles, labels = ax.get_legend_handles_labels()
    handles, labels = unique_legend_entries(handles, labels)
    if not handles:
        return None
    kwargs = {
        "loc": "lower center", "bbox_to_anchor": (0.5, 0.0),
        "bbox_transform": figure.transFigure, "ncol": max(1, ncol), "fontsize": fontsize,
        "frameon": False, "handlelength": 1.6, "columnspacing": 1.4,
    }
    if title:
        kwargs["title"] = title
        kwargs["title_fontsize"] = fontsize
    legend = figure.legend(handles, labels, **kwargs)
    legend.lookin_under = ax
    return legend


def _legends_below(fig) -> list:
    return [legend for legend in fig.legends if getattr(legend, "lookin_under", None) is not None]


def _anchor_legends(fig, legends) -> None:
    for legend in legends:
        position = legend.lookin_under.get_position()
        legend.set_bbox_to_anchor(((position.x0 + position.x1) / 2, 0.0), transform=fig.transFigure)


def _legend_extents_inches(fig, legends) -> list:
    """(x0, x1, height) of each legend, in inches, as currently drawn."""
    renderer = fig.canvas.get_renderer()
    extents = []
    for legend in legends:
        box = legend.get_window_extent(renderer)
        extents.append((box.x0 / fig.dpi, box.x1 / fig.dpi, box.height / fig.dpi))
    return extents


def _extra_width_inches(fig_width: float, extents: list) -> float:
    """How much wider the figure has to be for no legend to run off its
    edges or into its neighbour; 0.0 when they already fit."""
    if not extents:
        return 0.0
    ordered = sorted(extents)
    widest = max(x1 - x0 for x0, x1, _ in ordered)
    needed = widest + 2 * LEGEND_SIDE_GAP_INCHES - fig_width
    for (_, left_x1, _), (right_x0, _, _) in zip(ordered, ordered[1:]):
        overlap = left_x1 + LEGEND_SIDE_GAP_INCHES - right_x0
        # Two legends centred under two halves: widening the figure by w
        # moves their centres apart by about w / 2.
        needed = max(needed, 2 * overlap)
    return max(0.0, needed)


def layout_with_legends_below(fig) -> None:
    """Lay `fig` out with the legends of legend_below() under its axes.

    Replaces the fig.tight_layout() a chart would otherwise end with -- it
    *is* that call, with a strip along the bottom edge taken out of the
    rectangle the axes are fitted into. The strip is as tall as the tallest
    legend actually is, and the figure is grown by it, so the figure's
    height as created stays the plot's own. The figure is widened too when
    a legend is wider than it, or two legends side by side would touch.
    """
    legends = _legends_below(fig)
    if not legends:
        fig.tight_layout()
        return
    width, plot_height = (float(v) for v in fig.get_size_inches())
    # Twice at most: widening re-wraps nothing, so the second measure is
    # the last one that can change anything.
    for _ in range(2):
        strip = max(height for _, _, height in _legend_extents_inches(fig, legends)) + LEGEND_GAP_INCHES
        fig.set_size_inches(width, plot_height + strip)
        fig.tight_layout(rect=(0, strip / (plot_height + strip), 1, 1))
        _anchor_legends(fig, legends)
        extra = _extra_width_inches(width, _legend_extents_inches(fig, legends))
        if not extra:
            return
        width += extra


# Only one expensive rebuild runs at a time, process-wide.
#
# Two reasons, and either one alone would be enough. matplotlib's pyplot
# keeps a *global* figure registry, so two threads calling plt.subplots()
# concurrently can corrupt it -- and every heavy rebuild in this app ends in
# matplotlib. And these jobs are CPU-bound to begin with: running three at
# once would not finish any of them sooner, it would just make all three
# slower and the machine less responsive.
#
# Reentrant, because a rebuild already holding it can reach code that takes
# it again (a chart drawn inside another view's rebuild).
HEAVY_WORK_LOCK = threading.RLock()

# The resolution a chart is drawn at where it sits in the page.
INLINE_DPI = 110

# The app's accent, for the few charts that draw one series.
ACCENT = "#6C5CE7"


def blues_color(fraction: float) -> str:
    """Interpolate from a light to a dark blue, like matplotlib's Blues cmap."""
    fraction = max(0.0, min(1.0, fraction))
    r0, g0, b0 = 224, 231, 255
    r1, g1, b1 = 30, 58, 138
    r = int(r0 + (r1 - r0) * fraction)
    g = int(g0 + (g1 - g0) * fraction)
    b = int(b0 + (b1 - b0) * fraction)
    return f"#{r:02x}{g:02x}{b:02x}"


def diverging_color(improvement: float, max_abs: float) -> str:
    """Green for better, red for worse, neutral in the middle.

    Takes an *improvement*, not a raw difference: on a difference matrix's
    diagonal more is better and everywhere else more is worse, so the sign
    of the count change is not the sign of the news (see
    core.comparison.cell_improvement). Callers convert first; this only
    picks the color.
    """
    if not max_abs:
        return "#2a2a30"
    fraction = max(-1.0, min(1.0, improvement / max_abs))
    neutral = (42, 42, 48)
    target = (34, 139, 87) if fraction >= 0 else (190, 60, 60)  # sea green / brick
    weight = abs(fraction)
    r, g, b = (int(n + (t - n) * weight) for n, t in zip(neutral, target))
    return f"#{r:02x}{g:02x}{b:02x}"


def color_for_experiment(name: str, slots) -> str:
    """One color per experiment, from its palette slot.

    `slots` is AppState.color_slots (name -> slot): a slot is given when the
    experiment is loaded and kept while it stays loaded, so reordering the
    experiments (the Metrics tab lets that order be dragged around) leaves
    every color where it was. A plain list of names is still accepted and
    reads the slot from the position, for callers with no AppState.
    """
    if isinstance(slots, dict):
        idx = slots.get(name, len(slots))
        if isinstance(idx, str):
            return idx          # the user's own choice (AppState.set_experiment_color)
    else:
        names = list(slots)
        idx = names.index(name) if name in names else len(names)
    # QUALITATIVE opens with exactly the ten tab10 colors this used to be
    # limited to, then keeps going -- so the first ten experiments look
    # unchanged, and an eleventh no longer silently reuses the first one's
    # color in every legend and confusion-matrix header.
    r, g, b = QUALITATIVE[idx % len(QUALITATIVE)]
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


# The ten an experiment's color menu offers first (the palette's own first
# ten, so picking one of them is picking what an experiment could have been
# given anyway); "Other color..." opens the full picker.
EXPERIMENT_PRESET_COLORS = [f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}" for r, g, b in QUALITATIVE[:10]]


def lighter(color: str, amount: float = 0.5) -> str:
    """`color` ("#rrggbb") mixed with white: the same hue, paler -- how an
    experiment's plain-argmax series is drawn beside its decision rule's."""
    text = str(color or "").lstrip("#")
    if len(text) != 6:
        return color
    try:
        r, g, b = (int(text[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return color
    mix = lambda v: int(round(v + (255 - v) * amount))  # noqa: E731
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"
