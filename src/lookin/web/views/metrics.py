"""Metrics: classification metrics per loaded experiment, overlaid on the
same charts.

* the experiment picker is the order every table, legend and chart reads
  (the arrows move a row); the order lives on AppState.experiments, so
  it is the same in every tab -- the colors do not follow it;
* results are cached per experiment (and per experiment + curve target):
  ticking an experiment, picking another metric or curve class only draws;
* a data change marks the tab stale, and it recomputes everything when
  it is next shown (views.base.StaleTracking);
* a confusion cell (or a confused pair) opens its crops in the carousel,
  with "Open in Gallery" for the same filter there;
* past FOCUS_MAX classes, 'Classes shown' picks which ones the grids and
  bars show; the whole matrix is a picture beside each grid;
* the per-slice breakdown (slice_panel.py) and the report export.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path


from lookin.core import charts
from lookin.core import class_focus as cf
from lookin.core import experiment_groups as eg
from lookin.core import library
from lookin.core.metrics import MACRO_AVERAGE, compute_curves, compute_metrics
from lookin.core.report import Report
from lookin.core.report_builder import build_report, default_report_name
from lookin.core.report_md import MarkdownReport
from lookin.core.report_pptx import PptxReport
from lookin.core.notes import has_content
from lookin.core.chart_style import blues_color, color_for_experiment, lighter
from lookin.web import html as h
from lookin.web.views.base import RebuildView
from lookin.web.views.carousel import CarouselDialog
from lookin.web.views.common import (
    PAIRS_SHOWN, confused_pairs_table, matrix_cell_size, matrix_label_chars, matrix_text_size,
    diagnostics_warnings, grouped_warnings, overlap_warnings, overview_image, overview_zoom,
    saved_path_message, short_column_labels, status_line,
)
from lookin.web.views.files import FileBrowserDialog
from lookin.web.views.media import fig_html
from lookin.web.views.slice_panel import SlicePanel
from lookin.web.views.uncertainty_panel import UncertaintyPanel
from lookin.web.views.widgets import (
    ClassFocus, GroupActions, class_select, experiment_dot, group_color_menu, groups_switch, rule_tag,
)


# Every per-class column compute_metrics() produces, so the chart below can
# show any of them -- "support" included, which is a count rather than a
# rate and so is the one that needs its own y-axis (see _render_perclass_bars).
METRIC_OPTIONS = ["f1", "precision", "recall", "specificity", "roc_auc", "average_precision", "f1_max", "support"]
# Export destinations -- keys, compared in code.
REPORT_TO_BROWSER = "browser"
REPORT_TO_SERVER = "server"
REPORT_TARGETS = ((REPORT_TO_BROWSER, "This computer (download)"), (REPORT_TO_SERVER, "A folder on the server"))
# The report writers, by the format a button asks for.
REPORT_WRITERS = {"html": Report, "pptx": PptxReport, "md": MarkdownReport}
CELL_SIZE = 34
# How an experiment with a decision rule applied is read -- keys, compared
# in code and kept in snapshots.
RULES_APPLIED = "applied"
RULES_PLAIN = "plain"
RULES_BOTH = "both"
RULE_MODES = ((RULES_APPLIED, "As applied"), (RULES_PLAIN, "Plain argmax"), (RULES_BOTH, "Both"))
# What the plain-argmax series of an experiment with a rule is called.
PLAIN_SUFFIX = " · plain argmax"
# Confusion matrices are shown open up to this many; past it the section
# starts folded, since it is a screenful per experiment.
CONFUSION_OPEN_MAX = 2
LABEL_COL_WIDTH = 96
OVERVIEW_SIZE = 420


PERCLASS_MANUAL_PAGES = {
    "f1": "f1",
    "precision": "precision-recall",
    "recall": "precision-recall",
    "specificity": "precision-recall",
    "roc_auc": "roc-auc",
    "average_precision": "pr-auc",
    "f1_max": "f1-max",
    "support": "support-and-imbalance",
}
SUMMARY_HEADERS = [
    "Experiment", "N", "Accuracy", "Balanced Acc", "Macro F1", "Weighted F1",
    "MCC", "Cohen's kappa", "Macro ROC-AUC", "Weighted ROC-AUC",
    "Macro AP", "Weighted AP", "Macro F1-max", "Weighted F1-max", "Log loss", "Brier",
    "Brier reliability", "Brier resolution", "Brier uncertainty", "ECE", "MCE",
]


def _log(msg: str) -> None:
    print(f"[lookin] {msg}", flush=True)


class MetricsView(GroupActions, RebuildView):
    name = "metrics"
    title = "Metrics"

    def __init__(self, session):
        super().__init__(session)
        self.checked: dict = {}                 # experiment name -> shown
        self.folded_groups: set = set()         # experiment group ids folded in the picker
        self._metrics_cache: dict = {}
        self._curves_cache: dict = {}
        self._overlap_cache: dict = {}
        self._overview_cache: dict = {}
        self.metric = "f1"
        self.curve_target = MACRO_AVERAGE
        # Decision rules: read as applied, with the scores as read, or both
        # side by side (see _series).
        self.rule_mode = RULES_APPLIED
        self._series_map: dict = {}         # series key -> (experiment, raw)
        self.class_focus = ClassFocus(self.name, "focus", cf.FOCUS_CRITERIA, self._on_focus_change,
                                      what="the confusion grids and the per-class chart",
                                      support_criteria=(cf.FOCUS_WORST_F1,))
        self._focus: list = []
        self._many_classes = False
        self._render_inputs = None
        self.slice_panel = SlicePanel(self, session)
        self.unc_panel = UncertaintyPanel(self, session)
        # What the last render pass produced, drawn by render().
        self.out = {"warnings": {}, "summary": "", "perclass": "", "curves": "", "confusion": "", "message": ""}
        self.built = False
        # Folded by default: the numbers are what the tab is for. Confusion
        # matrices: None until the user chooses, then open below
        # CONFUSION_OPEN_MAX matrices, folded above.
        self.warnings_open = False
        self.confusion_open = None
        # report export
        self.report_dir = ""
        self.report_name = ""
        self.report_per_class = True
        self.report_charts = True
        self.report_confusion = True
        self.report_notes = True
        self.report_busy = False
        self.report_status = ("", "")
        # Where an export goes: the browser's downloads (the computer the
        # user sits at), or a folder on the machine running Lookin.
        self.report_target = REPORT_TO_BROWSER
        self.report_link = ""        # the last download, to fetch it again

    # ---- experiment picker ----

    def _sync_checks(self) -> None:
        existing = dict(self.checked)
        self.checked = {name: existing.get(name, True) for name in self.state.experiments}
        dataset = self.state.dataset
        options = [MACRO_AVERAGE] + (list(dataset.labels()) if dataset is not None else [])
        if self.curve_target not in options:
            self.curve_target = MACRO_AVERAGE

    def _selected_names(self) -> list:
        return [name for name in self.state.experiments if self.checked.get(name, True)]

    def _picker_html(self) -> str:
        """The experiments, a row each -- and, once there are experiment
        groups, a row per group above its members: the group's arrows move
        it as a block, its box ticks or unticks all its members, its
        members' arrows move them within it (experiment_groups.units)."""
        state = self.state
        names = list(state.experiments)
        total = len(names)
        selected = len(self._selected_names())
        summary = (f"{selected} of {total} experiment(s) shown -- the arrows set the order used by "
                   f"every table, legend and chart below, a dot its color.")
        unit_list = eg.units(names, state.groups)
        n_units = len(unit_list)
        any_group = any(group is not None for group, _ in unit_list)
        rows = []
        for position, (group, members) in enumerate(unit_list):
            first, last = position == 0, position == n_units - 1
            if group is None:
                rows.append(self._experiment_row(members[0], first, last, indent=any_group))
                continue
            rows.append(self._group_row(group, members, first, last))
            if group.id not in self.folded_groups:
                for i, name in enumerate(members):
                    rows.append(self._experiment_row(name, i == 0, i == len(members) - 1, member=True))
        head = (f'<div class="row"><span class="muted small grow">{h.e(summary)}</span>'
                f'{h.button("Select all", act_attr=self.a("select_all"), small=True, kind="ghost", icon_name="check")}'
                f'{h.button("Select none", act_attr=self.a("select_none"), small=True, kind="ghost", icon_name="x")}'
                f'{h.button("Sort A-Z", act_attr=self.a("sort_az"), small=True, kind="ghost", icon_name="list")}'
                f'{self._fold_all_button(unit_list)}'
                f'{groups_switch(self.target, state)}</div>')
        if self._has_rules():
            head += (f'<div class="row-wrap"><span class="small muted">Decision rules</span>'
                     f'{h.segmented(RULE_MODES, self.rule_mode, act_for=lambda k: self.a("rule_mode", value=k))}'
                     f'{h.info_btn("decision-rule-many")}'
                     f'<span class="small muted">{"Each experiment with a rule appears twice: its plain argmax in a lighter shade." if self.rule_mode == RULES_BOTH else ""}</span></div>')
        return f'<section class="card"><div class="card-b">{head}<div class="mx-list">{"".join(rows)}</div></div></section>'

    def _fold_all_button(self, unit_list: list) -> str:
        """One button for every experiment group of the picker: collapse
        them all while any is open, else expand them all."""
        ids = {group.id for group, _ in unit_list if group is not None}
        if not ids:
            return ""
        if ids <= self.folded_groups:
            return h.button("Expand groups", act_attr=self.a("unfold_all"), small=True, kind="ghost",
                            icon_name="chev-down", title="Show the experiments of every group")
        return h.button("Collapse groups", act_attr=self.a("fold_all"), small=True, kind="ghost",
                        icon_name="chev-up", title="Fold every group to its one row")

    @staticmethod
    def _arrows(act_up: str, act_down: str, first: bool, last: bool, suffix: str = "") -> str:
        return (h.button(icon_name="chev-up", act_attr=act_up, small=True, kind="ghost", title=f"Move up{suffix}",
                         disabled=first)
                + h.button(icon_name="chev-down", act_attr=act_down, small=True, kind="ghost",
                           title=f"Move down{suffix}", disabled=last))

    def _experiment_row(self, name: str, first: bool, last: bool, member: bool = False, indent: bool = False) -> str:
        """`indent`: a spacer the width of a group's fold arrow, so an
        experiment in no group lines up with the groups around it."""
        arrows = self._arrows(self.a("move", name=name, delta=-1), self.a("move", name=name, delta=1),
                              first, last, " within its group" if member else "")
        spacer = '<span class="mx-fold-spacer"></span>' if indent else ""
        return (f'<div class="mx-row{" mx-member" if member else ""}" data-key="mx-{h.e(name)}">'
                f'{spacer}{arrows}'
                f'{experiment_dot(self.target, self.state, name)}'
                f'{h.checkbox(name, self.checked.get(name, True), change=self.c("check", name=name), cls="grow", ellipsis=True)}'
                f'{rule_tag(self.state, name)}</div>')

    def _group_row(self, group, members: list, first: bool, last: bool) -> str:
        state = self.state
        ticked = [self.checked.get(n, True) for n in members]
        folded = group.id in self.folded_groups
        color = color_for_experiment(members[0], state.colors_with_groups(True))
        hidden = "" if state.groups.shown else " -- not drawn: experiment groups are hidden"
        chev = (f'<button type="button" class="chev"{self.a("fold_group", group=group.id)} '
                f'aria-expanded="{"false" if folded else "true"}" aria-label="Show its experiments" '
                f'style="font-size:9px">{"▶" if folded else "▼"}</button>')
        return (f'<div class="mx-row mx-group" data-key="mxg-{h.e(group.id)}">{chev}'
                f'{self._arrows(self.a("move_group", group=group.id, delta=-1), self.a("move_group", group=group.id, delta=1), first, last, " -- the whole group")}'
                f'{group_color_menu(self.target, group, color)}'
                f'{h.checkbox(group.name, all(ticked), change=self.c("check_group", group=group.id), cls="grow", ellipsis=True, indeterminate=any(ticked) and not all(ticked), title=f"Experiment group {group.name}: tick or untick all its experiments{hidden}")}'
                f'<span class="small muted nowrap">{sum(ticked)} of {len(members)} shown</span>'
                f'</div>')

    def _apply_order(self, names: list) -> None:
        self.state.reorder_experiments(names)
        self._redraw()

    def on_color(self, name: str = "", value: str = "", **_):
        if self.state.set_experiment_color(name, value):
            self.s.notify_colors()

    def on_colors_changed(self) -> None:
        if self.built:
            self._redraw()

    def on_check(self, name: str = "", value=False, **_):
        if name in self.state.experiments:
            self.checked[name] = bool(value)
            self._redraw()

    def on_move(self, name: str = "", delta: int = 0, **_):
        """An experiment in no group moves among the groups and the other
        experiments; a group's member, within its group."""
        names = list(self.state.experiments)
        if name not in names:
            return
        order = eg.move_member(names, self.state.groups, name, int(delta))
        if order != names:
            self._apply_order(order)

    def on_move_group(self, group: str = "", delta: int = 0, **_):
        names = list(self.state.experiments)
        order = eg.move_unit(names, self.state.groups, int(delta), group=group)
        if order != names:
            self._apply_order(order)

    def on_check_group(self, group: str = "", value=False, **_):
        members = self.state.groups.members(group, self.state.experiments)
        if members:
            for name in members:
                self.checked[name] = bool(value)
            self._redraw()

    def on_fold_group(self, group: str = "", **_):
        self.folded_groups ^= {group}
        self.refresh()

    def on_fold_all(self, **_):
        self.folded_groups = {g.id for g, _ in eg.units(list(self.state.experiments), self.state.groups)
                              if g is not None}
        self.refresh()

    def on_unfold_all(self, **_):
        self.folded_groups = set()
        self.refresh()

    def on_select_all(self, **_):
        self.checked = {n: True for n in self.state.experiments}
        self._redraw()

    def on_select_none(self, **_):
        self.checked = {n: False for n in self.state.experiments}
        self._redraw()

    def on_sort_az(self, **_):
        self._apply_order(eg.sort_units(self.state.experiments, self.state.groups))

    def on_rule_mode(self, value: str = "", **_):
        if value in dict(RULE_MODES) and value != self.rule_mode:
            self.rule_mode = value
            self._redraw()

    def on_metric(self, value: str = "", **_):
        if value in METRIC_OPTIONS:
            self.metric = value
            self._redraw_part("perclass")

    def on_curve_target(self, value: str = "", **_):
        dataset = self.state.dataset
        known = [MACRO_AVERAGE] + ([str(l) for l in dataset.labels()] if dataset is not None else [])
        if str(value) in known:
            self.curve_target = value
            self._redraw_part("curves")

    def _redraw(self) -> None:
        """A UI change: draw again from the caches (computing only what is
        not cached yet -- a newly ticked experiment), off the request
        thread. The stale banner stays as it is."""
        self.rebuild(self._render_pass, clear_stale=False)

    def _redraw_part(self, part: str) -> None:
        """A dropdown that changes one chart: draw that one again and leave
        the rest of the page as it is (the whole pass otherwise)."""
        if self._render_inputs is None or not self.out.get(part):
            self._redraw()
            return
        metrics_by_name, all_names = self._render_inputs
        selected = list(metrics_by_name)

        def work():
            if part == "perclass":
                html = self._perclass_html(metrics_by_name, all_names)
            else:
                html = self._curves_html(selected, all_names, {})
            self.out = {**self.out, part: html}
        self.rebuild(work, clear_stale=False)

    # ---- computation ----

    # ---- series: an experiment, or its plain argmax beside its rule ----

    def _has_rules(self) -> bool:
        return any(getattr(e, "decision_rule", None) for e in self.state.experiments.values())

    def _series(self, names: list) -> list:
        """[(key, experiment, raw)] in display order. `raw`: read with the
        scores as in the results CSV, whatever decision rule is applied.
        An experiment with no rule is one series whatever the mode; one
        with a rule is its rule's, its plain argmax's (keyed with
        PLAIN_SUFFIX), or both, one after the other."""
        out = []
        mode = self.rule_mode if self._has_rules() else RULES_APPLIED
        for name in names:
            ruled = bool(getattr(self.state.experiments.get(name), "decision_rule", None))
            if not ruled or mode == RULES_APPLIED:
                out.append((name, name, False))
            elif mode == RULES_PLAIN:
                out.append((name + PLAIN_SUFFIX, name, True))
            else:
                out.append((name, name, False))
                out.append((name + PLAIN_SUFFIX, name, True))
        self._series_map = {key: (name, raw) for key, name, raw in out}
        return out

    def _source(self, key: str) -> tuple:
        return self._series_map.get(key, (key, False))

    def _color(self, key: str) -> str:
        name, raw = self._source(key)
        color = color_for_experiment(name, self.state.color_slots)
        return lighter(color, 0.55) if raw else color

    def _tag(self, key: str) -> str:
        name, raw = self._source(key)
        return "" if raw else rule_tag(self.state, name)

    def _chart_labels(self, keys) -> dict | None:
        """What a chart calls each series: its group's name when groups are
        drawn, with the plain-argmax suffix where it is one."""
        keys = list(keys)
        names = [self._source(k)[0] for k in keys]
        groups = self.state.chart_labels(names)
        if groups is None and all(k == self._source(k)[0] for k in keys):
            return None
        out = {}
        for key in keys:
            name, raw = self._source(key)
            base = groups.get(name, name) if groups else name
            out[key] = base + PLAIN_SUFFIX if raw else base
        return out

    def _get_merged(self, merged_cache: dict, key: str):
        if key not in merged_cache:
            name, raw = self._source(key)
            merged_cache[key] = self.state.raw_merged(name) if raw else self.state.merged(name)
        return merged_cache[key]

    def _get_metrics(self, key: str, merged_cache: dict):
        if key not in self._metrics_cache:
            state = self.state
            name, _raw = self._source(key)
            exp = state.experiments[name]
            merged = self._get_merged(merged_cache, key)
            _log(f"computing metrics for '{key}' ({len(merged):,} merged rows)...")
            t0 = time.monotonic()
            self._metrics_cache[key] = compute_metrics(key, merged, state.dataset.columns.label_col,
                                                       exp.score_cols, exp.class_labels)
            _log(f"metrics for '{key}' done in {time.monotonic() - t0:.1f}s")
        return self._metrics_cache[key]

    def _get_curves(self, series: str, target: str, merged_cache: dict):
        key = (series, target)
        if key not in self._curves_cache:
            state = self.state
            name, _raw = self._source(series)
            exp = state.experiments[name]
            merged = self._get_merged(merged_cache, series)
            _log(f"computing ROC/PR curves for '{name}' / target={target!r} ({len(merged):,} merged rows)...")
            t0 = time.monotonic()
            self._curves_cache[key] = compute_curves(merged, state.dataset.columns.label_col, exp.score_cols,
                                                     exp.class_labels, target)
            _log(f"curves for '{series}' / {target!r} done in {time.monotonic() - t0:.1f}s")
        return self._curves_cache[key]

    def _clear_out(self, message: str = "") -> None:
        self.out = {"warnings": {}, "summary": "", "perclass": "", "curves": "", "confusion": "", "message": message}
        self.class_focus.hide()

    def _render_pass(self) -> None:
        state = self.state
        self._sync_checks()
        if state.dataset is None or not state.experiments:
            self._clear_out("Load a dataset and at least one experiment (results CSV) in the 'Sources' tab first.")
            self.slice_panel.set_experiments([])
            return
        selected = self._selected_names()
        if not selected:
            self._clear_out("Select at least one experiment above to see metrics.")
            self.slice_panel.set_experiments([])
            return
        warnings = {}
        for name in selected:
            if name not in self._overlap_cache:
                self._overlap_cache[name] = state.uuid_overlap(name)
            warnings[name] = overlap_warnings(self._overlap_cache[name])
        try:
            merged_cache: dict = {}
            metrics_by_name = {}
            series = self._series(selected)
            for i, (key, _name, _raw) in enumerate(series):
                if key not in self._metrics_cache:
                    self.set_progress(f"Computing metrics -- {key} ({i + 1}/{len(series)})")
                metrics_by_name[key] = self._get_metrics(key, merged_cache)
            all_names = list(state.experiments.keys())
            for key, m in metrics_by_name.items():
                name, raw = self._source(key)
                if not raw:
                    warnings[name] = warnings.get(name, []) + diagnostics_warnings(m.score_diagnostics)
            out = {"warnings": warnings, "message": ""}
            self.set_progress("Building the summary table...")
            out["summary"] = self._summary_html(metrics_by_name, all_names)
            self._render_inputs = (metrics_by_name, all_names)
            self._resolve_focus(metrics_by_name)
            self.set_progress("Drawing per-class metrics...")
            out["perclass"] = self._perclass_html(metrics_by_name, all_names)
            self.set_progress(f"Computing ROC / PR curves ({len(selected)} experiment(s))...")
            out["curves"] = self._curves_html(list(metrics_by_name), all_names, merged_cache)
            self.set_progress("Drawing confusion matrices...")
            out["confusion"] = self._confusion_html(metrics_by_name, all_names)
            self.out = out
            self.slice_panel.set_experiments(selected)
        except Exception as ex:  # noqa: BLE001
            _log(f"error computing metrics: {ex}")
            traceback.print_exc()
            self.out = {"warnings": warnings, "summary": "", "perclass": "", "curves": "",
                        "confusion": "", "message": ""}
            self.out["perclass"] = h.banner(f"Error computing metrics: {ex}", "error")
            self.class_focus.hide()

    def _summary_html(self, metrics_by_name, all_names) -> str:
        head = "".join(f"<th{' class=num' if i else ''}>{h.e(c)}</th>" for i, c in enumerate(SUMMARY_HEADERS))
        rows = []
        for name, m in metrics_by_name.items():
            values = [m.accuracy, m.balanced_accuracy, m.macro_f1, m.weighted_f1, m.mcc, m.cohen_kappa,
                      m.macro_roc_auc, m.weighted_roc_auc, m.macro_avg_precision, m.weighted_avg_precision,
                      m.macro_f1_max, m.weighted_f1_max,
                      m.log_loss, m.brier_score, m.brier_reliability, m.brier_resolution, m.brier_uncertainty,
                      m.ece, m.mce]
            cells = "".join(f"<td class=num>{f'{v:.3f}' if v == v else '—'}</td>" for v in values)
            rows.append(f'<tr><td><span class="row-nw">{h.dot(self._color(name), size=10)}'
                        f'{h.name(name)}{self._tag(name)}</span></td><td class=num>{m.n_samples:,}</td>{cells}</tr>')
        table = (f'<div class="tbl-wrap"><table class="tbl compact"><thead><tr>{head}</tr></thead>'
                 f'<tbody>{"".join(rows)}</tbody></table></div>')
        return h.section("Summary", table, manual="summary-table")

    def _perclass_html(self, metrics_by_name, all_names) -> str:
        metric_key = self.metric
        per_class_by_name = {name: m.per_class.set_index("label") for name, m in metrics_by_name.items()}
        labels_union = sorted(set().union(*[set(pc.index) for pc in per_class_by_name.values()]))
        n_all_classes = len(labels_union)
        if self._many_classes:
            labels_union = [l for l in self._focus if l in set(labels_union)]
        colors = {name: self._color(name) for name in metrics_by_name}
        fig, uneven_support = charts.per_class_bars(per_class_by_name, metric_key, labels_union, colors,
                                                    names=self._chart_labels(per_class_by_name))
        notes = ["[n] under each class name is its support -- the number of ground-truth examples used to compute that class's metrics."]
        if self._many_classes:
            notes.insert(0, f"{len(labels_union)} of {n_all_classes:,} classes -- the ones picked under "
                            f"'Classes shown' above.")
        if uneven_support:
            first_name = next(iter(per_class_by_name))
            notes.append(
                f"Support differs across the selected experiments for: {', '.join(sorted(uneven_support))} "
                f"(the uuid overlap with the dataset differs by experiment); the count shown is {first_name}'s.")
        img = fig_html(self.s, fig, f"Per-class {metric_key} by experiment")
        return img + "".join(f'<div class="muted small"><i>{h.e(n)}</i></div>' for n in notes)

    def _curves_html(self, selected, all_names, merged_cache) -> str:
        target = self.curve_target or MACRO_AVERAGE
        curves_by_name = {}
        for i, name in enumerate(selected):
            if (name, target) not in self._curves_cache:
                self.set_progress(f"Computing ROC / PR curves -- {name} ({i + 1}/{len(selected)})")
            curves_by_name[name] = self._get_curves(name, target, merged_cache)
        drawable = {n: c for n, c in curves_by_name.items() if c.disabled_reason is None}
        if not drawable:
            reason = next(iter(curves_by_name.values())).disabled_reason
            return h.banner(
                f"ROC and Precision-Recall curves are disabled for {target}: {reason}. "
                f"The decision-level metrics for this class (precision, recall, F1, and its "
                f"confusion matrix row) are unaffected and shown above.", "info", icon_name="list")
        notes = []
        skipped = [n for n in curves_by_name if n not in drawable]
        if skipped:
            notes.append(f"Not shown: {', '.join(skipped)} ({curves_by_name[skipped[0]].disabled_reason}).")
        excluded = sorted({l for c in drawable.values() for l in c.excluded_labels})
        if excluded:
            notes.append(f"Macro-average taken over the classes whose score column varies; "
                         f"excluded: {', '.join(excluded)}.")
        colors = {name: self._color(name) for name in drawable}
        labels = self._chart_labels(drawable)
        if labels and self.state.chart_labels([self._source(k)[0] for k in drawable]):
            notes.append("AUC and AP are left out of the legend while experiment groups are shown: "
                         "one entry stands for several curves. The table above has each experiment's.")
        fig = charts.roc_pr_curves(drawable, target, colors, labels)
        return (fig_html(self.s, fig, f"ROC & Precision-Recall — {target}")
                + "".join(f'<div class="muted small"><i>{h.e(n)}</i></div>' for n in notes))

    # ---- focus set ----

    def _resolve_focus(self, metrics_by_name) -> None:
        confusions = [m.confusion for m in metrics_by_name.values()]
        per_class = [m.per_class for m in metrics_by_name.values()]
        self._focus = self.class_focus.resolve(
            cf.all_labels(confusions),
            lambda criterion: cf.rank_classes(criterion, confusions, per_class,
                                              min_support=self.class_focus.min_support_for(criterion)))
        self._many_classes = self.class_focus.many

    def _on_focus_change(self) -> None:
        if self._render_inputs is None:
            return

        def work():
            metrics_by_name, all_names = self._render_inputs
            self._resolve_focus(metrics_by_name)
            self.out = {**self.out, "perclass": self._perclass_html(metrics_by_name, all_names),
                        "confusion": self._confusion_html(metrics_by_name, all_names)}
        self.rebuild(work, clear_stale=False)

    def on_focus(self, op: str = "", **args):
        self.class_focus.handle(op, args)

    # ---- confusion grids ----

    def _confusion_html(self, metrics_by_name, all_names) -> str:
        return "".join(self._grid_html(name, m, all_names, self._focus, self._many_classes)
                       for name, m in metrics_by_name.items())

    def _grid_html(self, name, m, all_names, focus: list, many: bool) -> str:
        cm = m.confusion
        if many:
            grid, other = cf.focus_matrix(cm, focus)
        else:
            grid, other = cm, None
        row_labels = list(grid.index)
        col_labels = list(grid.columns)
        counts = grid.to_numpy()
        max_val = int(counts.max()) if counts.size else 1
        other_counts = other.to_numpy() if other is not None else None
        n_columns = len(col_labels) + (1 if many else 0)
        cell = matrix_cell_size(n_columns, CELL_SIZE)
        count_size = matrix_text_size(cell, CELL_SIZE, 10)
        header_size = matrix_text_size(cell, CELL_SIZE, 9, cap=14)
        header_chars = matrix_label_chars(cell, CELL_SIZE, 4)
        row_label_size = matrix_text_size(cell, CELL_SIZE, 10, cap=14)
        short_labels, dropped_prefix = short_column_labels(col_labels, 2 * header_chars)
        cols_css = f"{LABEL_COL_WIDTH}px repeat({n_columns}, {cell}px)"
        cells = ['<span></span>']
        for short, pl in zip(short_labels, col_labels):
            cells.append(f'<span class="cm-h" style="font-size:{header_size}px" title="{h.e(pl)}">{h.e(short)}</span>')
        if many:
            cells.append(f'<span class="cm-h" style="font-size:{header_size}px" title="Predicted as any class not shown in this grid"><i>other</i></span>')
        for i, tl in enumerate(row_labels):
            cells.append(f'<span class="cm-r" style="font-size:{row_label_size}px" title="{h.e(tl)}">{h.e(tl)}</span>')
            for j, pl in enumerate(col_labels):
                count = int(counts[i, j])
                fraction = count / max_val if max_val else 0.0
                bg = blues_color(fraction)
                fg = "#ffffff" if fraction > 0.55 else "#111111"
                cells.append(
                    f'<button type="button" class="cm-c" style="height:{cell}px;background:{bg};color:{fg};font-size:{count_size}px" '
                    f'title="true = {h.e(tl)}&#10;predicted = {h.e(pl)}&#10;n = {count}"'
                    f'{self.a("cell", experiment=name, true=str(tl), pred=str(pl))}>{count}</button>')
            if many:
                count = int(other_counts[i])
                act = self.a("other", experiment=name, true=str(tl)) if count else ""
                cells.append(
                    f'<button type="button" class="cm-c cm-o" style="height:{cell}px;font-size:{count_size}px"'
                    f' title="true = {h.e(tl)}&#10;predicted = any class not in this grid&#10;n = {count}"'
                    f'{act}{"" if count else " disabled"}><i>{count}</i></button>')
        grid_html = f'<div class="cm-grid" style="grid-template-columns:{cols_css}">{"".join(cells)}</div>'
        color = self._color(name)
        pairs = cf.top_confused_pairs(cm)
        pairs_table = confused_pairs_table(
            pairs.head(PAIRS_SHOWN), len(pairs),
            act_for=lambda tl, pl: self.a("cell", experiment=name, true=str(tl), pred=str(pl)))
        extras = [f'<div class="cm-pairs">{pairs_table}</div>']
        if many:
            extras.append(
                f'<div><div class="small"><b>All {len(cm.index):,} classes -- click to enlarge and zoom</b></div>'
                f'{overview_image(self.s, cm, f"{name} -- full confusion matrix", OVERVIEW_SIZE, self._overview_cache, self.a("overview", experiment=name))}</div>')
        hint = ("Click a cell or a pair to preview those images right here"
                + (f" -- column headers leave out the shared prefix '{dropped_prefix}'" if dropped_prefix else ""))
        return (f'<section class="card cm-card" data-key="cm-{h.e(name)}"><div class="card-h">{h.dot(color, size=10)}'
                f'<h2 class="ell">{h.name(name)}{self._tag(name)}<span class="nowrap">— accuracy {m.accuracy:.3f}</span></h2></div><div class="card-b">'
                f'<div class="cm-scroll">{grid_html}</div>'
                f'<div class="muted small"><i>{h.e(hint)}</i></div>'
                f'<div class="row-wrap" style="align-items:flex-start;gap:16px">{"".join(extras)}</div></div></section>')

    def _merged_of(self, series: str):
        """The rows behind one series of the page (see _series), or None."""
        name, raw = self._source(series)
        if name not in self.state.experiments:
            return None, name
        return (self.state.raw_merged(name) if raw else self.state.merged(name)), name

    def on_cell(self, experiment: str = "", true="", pred="", **_):
        state = self.state
        merged, name = self._merged_of(experiment)
        if merged is None:
            return
        experiment_name = experiment
        experiment = name
        cols = state.dataset.columns
        true_label = self._label_value(merged[cols.label_col], true)
        pred_label = self._label_value(merged["predicted_label"], pred)
        subset = merged[(merged[cols.label_col] == true_label) & (merged["predicted_label"] == pred_label)]
        self._open_confusion_carousel(experiment_name, subset, f"{true_label} -> {pred_label}",
                                      gallery_nav=(experiment, true_label, pred_label)
                                      if experiment_name == experiment else None)

    def on_other(self, experiment: str = "", true="", **_):
        state = self.state
        merged, _name = self._merged_of(experiment)
        if merged is None:
            return
        cols = state.dataset.columns
        true_label = self._label_value(merged[cols.label_col], true)
        subset = merged[(merged[cols.label_col] == true_label) & ~merged["predicted_label"].isin(self._focus)]
        self._open_confusion_carousel(experiment, subset, f"{true_label} -> other classes", gallery_nav=None)

    @staticmethod
    def _label_value(series, text):
        """The label as the frame holds it (a CSV label can be read back as
        a number): the action carries its text."""
        for value in series.dropna().unique():
            if str(value) == str(text):
                return value
        return text

    def on_overview(self, experiment: str = "", **_):
        m = self._metrics_cache.get(experiment)
        if m is not None:
            overview_zoom(self.s, m.confusion, self._focus if self._many_classes else [],
                          f"{experiment} -- full confusion matrix")

    def _open_confusion_carousel(self, experiment_name: str, subset, what: str, gallery_nav) -> None:
        state = self.state
        # Most confident first: in an off-diagonal cell, the surest errors
        # (a mislabel, or a real blind spot) are the ones worth a look.
        subset = subset.sort_values("predicted_score", ascending=False, kind="stable")
        what = f"{what}  ·  most confident first"
        cols = state.dataset.columns
        header = ""
        dialog = CarouselDialog(
            self.s, f"{what}  ·  {experiment_name}  ·  {len(subset):,} image(s)", state.dataset, len(subset),
            lambda start, end: subset.iloc[start:end].to_dict("records"), cols.crop_col, cols.uuid_col,
            review_source="confusion_matrix",
            suggestions={str(u): str(p) for u, p in zip(subset[cols.uuid_col], subset["predicted_label"])},
            label_col=cols.label_col)
        if gallery_nav is not None:
            dialog.gallery_nav = gallery_nav
            dialog.footer = lambda: (h.button("Open in Gallery", act_attr=h.act(self.name, "open_gallery", dialog=dialog.id),
                                              icon_name="grid") + h.button("Close", act_attr=dialog.a("close")))
        self.s.open_dialog(dialog)

    def on_open_gallery(self, dialog: str = "", **_):
        d = self.s.dialog(dialog)
        nav = getattr(d, "gallery_nav", None) if d is not None else None
        if d is not None:
            d.close()
        if nav:
            gallery = self.s.view("gallery")
            self.s.goto("gallery")
            gallery.apply_external_filter(*nav)

    # ---- rendering ----

    def render(self) -> str:
        state = self.state
        self.on_shown()
        parts = [self.stale_html()]
        if state.dataset is not None and state.experiments:
            self._sync_checks()
            parts.append(self._picker_html())
        out = self.out
        if out.get("message"):
            parts.append(h.banner(out["message"], "info"))
        parts.append(grouped_warnings(out.get("warnings") or {}, self.warnings_open, self.a("toggle_warnings")))
        progress = self.progress_html()
        if progress and out.get("summary"):
            # A redraw of what is already on the page: the progress floats
            # over it instead of pushing everything below down by a line
            # and back up again -- the page must not move when a dropdown
            # changes.
            progress = f'<div class="mx-progress"><div>{progress}</div></div>'
        parts.append(progress)
        parts.append(out.get("summary", ""))
        if out.get("summary"):
            parts.append(self.unc_panel.render())
        parts.append(self.class_focus.render())
        if out.get("confusion"):
            n_matrices = len(self._selected_names())
            is_open = self._confusion_is_open(n_matrices)
            chev = (f'<button type="button" class="chev"{self.a("toggle_confusion")} '
                    f'aria-expanded="{"true" if is_open else "false"}" aria-label="Show or hide the confusion matrices">'
                    f'{h.icon("chev-down" if is_open else "chev-right", 14)}</button>')
            folded = ("" if is_open else
                      f'<span class="muted small">{n_matrices} matrices, folded -- '
                      f'{h.button("show them", act_attr=self.a("toggle_confusion"), kind="link", small=True)}</span>')
            parts.append(f'<div class="sec-t">{chev}<h2>Confusion matrices</h2>{h.info_btn("confusion-matrix")}{folded}</div>'
                         + (f'<div class="cm-area">{out["confusion"]}</div>' if is_open else ""))
        if out.get("perclass"):
            metric_sel = h.select([(m, m) for m in METRIC_OPTIONS], self.metric, change=self.c("metric"),
                                  label="Per-class metric")
            parts.append(h.section("Per-class metric comparison", f'<div class="row">{metric_sel}</div>{out["perclass"]}',
                                   manual=PERCLASS_MANUAL_PAGES.get(self.metric, "f1")))
        if out.get("curves"):
            labels = [MACRO_AVERAGE] + ([str(l) for l in state.dataset.labels()] if state.dataset is not None else [])
            target_sel = class_select(labels, self.curve_target, self.c("curve_target"), label="Class for ROC / PR curves")
            parts.append(h.section("ROC & Precision-Recall curves", f'<div class="row">{target_sel}</div>{out["curves"]}',
                                   manual="roc-auc"))
        if state.dataset is not None and state.experiments and self._selected_names():
            parts.append(self.slice_panel.render())
        if state.dataset is not None:
            parts.append(self._report_html())
        head = (f'<div class="sec-t"><h2>Compare experiments</h2>{h.info_btn("metric-levels")}</div>')
        return f'<div class="stack">{head}{"".join(p for p in parts if p)}</div>'

    # ---- report export ----

    def _prepare_report_fields(self) -> None:
        state = self.state
        if not self.report_name and state.dataset is not None:
            self.report_name = default_report_name(state, workspace=self.s.current_workspace)
        if not self.report_dir and state.dataset is not None and state.dataset.csv_path:
            self.report_dir = str(Path(state.dataset.csv_path).parent)

    def _notes_text(self) -> str:
        return self.s.view("notes").current_text()

    def _report_html(self) -> str:
        self._prepare_report_fields()
        text, kind = self.report_status
        has_notes = has_content(self._notes_text())
        notes_label = "Notes (from the Notes tab)" if has_notes else "Notes (none written yet)"
        target = h.segmented(REPORT_TARGETS, self.report_target, label="Save to",
                             act_for=lambda k: self.a("report_target", dest=k))
        folder = ""
        if self.report_target == REPORT_TO_SERVER:
            folder = (f'<div class="row">{h.text_input(self.report_dir, label="Destination folder", change=self.c("report_dir"), cls="grow", mono=True, extra=" data-force=1")}'
                      f'{h.button(icon_name="folder", act_attr=self.a("report_browse"), title="Browse")}</div>')
        again = ""
        if self.report_link and kind == "success" and self.report_target == REPORT_TO_BROWSER:
            again = f'<a class="btn btn-link btn-sm" href="{h.e(self.report_link)}" download>Download it again</a>'
        body = (f'<div class="row"><span class="small muted">Save to</span>{target}</div>'
                f'{folder}'
                f'<div class="row-wrap">{h.text_input(self.report_name, label="File name", change=self.c("report_name"), width=300, extra=" data-force=1")}'
                f'</div><div class="row-wrap"><span class="small muted">Contents</span>'
                f'{h.checkbox(notes_label, self.report_notes and has_notes, change=self.c("report_opt", which="notes"), disabled=not has_notes)}'
                f'{h.checkbox("Per-class charts", self.report_charts, change=self.c("report_opt", which="charts"))}'
                f'{h.checkbox("Per-class tables", self.report_per_class, change=self.c("report_opt", which="per_class"))}'
                f'{h.checkbox("Confusion matrices", self.report_confusion, change=self.c("report_opt", which="confusion"))}</div>'
                f'<div class="row">{h.button("Export HTML report", act_attr=self.a("export", kind="html"), kind="primary", icon_name="file", disabled=self.report_busy)}'
                f'{h.button("Export PowerPoint", act_attr=self.a("export", kind="pptx"), kind="primary", icon_name="layers", disabled=self.report_busy)}'
                f'{h.button("Export Markdown", act_attr=self.a("export", kind="md"), kind="primary", icon_name="code", disabled=self.report_busy)}</div>'
                f'{h.spinner("Building the report...") if self.report_busy else ""}'
                f'{f"<div class=row>{status_line(text, kind)}{again}</div>" if text else ""}')
        return h.section("Export a report", body, manual="report-export",
                         sub="one self-contained file: an HTML page, a PowerPoint deck or a Markdown document")

    def on_report_target(self, dest: str = "", **_):
        if dest in dict(REPORT_TARGETS):
            self.report_target = dest
            self.report_status = ("", "")

    def _confusion_is_open(self, n_matrices: int) -> bool:
        return self.confusion_open if self.confusion_open is not None else n_matrices <= CONFUSION_OPEN_MAX

    def on_toggle_confusion(self, **_):
        self.confusion_open = not self._confusion_is_open(len(self._selected_names()))

    def on_toggle_warnings(self, **_):
        self.warnings_open = not self.warnings_open

    def on_report_dir(self, value: str = "", **_):
        self.report_dir = str(value or "")

    def on_report_name(self, value: str = "", **_):
        self.report_name = str(value or "")

    def on_report_opt(self, which: str = "", value=False, **_):
        if which == "per_class":
            self.report_per_class = bool(value)
        elif which == "charts":
            self.report_charts = bool(value)
        elif which == "confusion":
            self.report_confusion = bool(value)
        elif which == "notes":
            self.report_notes = bool(value)

    def on_report_browse(self, **_):
        def picked(path):
            self.report_dir = path
            self.refresh()
        self.s.open_dialog(FileBrowserDialog(picked, start_path=self.report_dir, dirs_only=True,
                                             title="Where to write the report"))

    def on_export(self, kind: str = "html", **_):
        report_cls = REPORT_WRITERS.get(kind, Report)
        extension = report_cls.extension
        selected = self._selected_names()
        if not selected:
            self.report_status = ("Select at least one experiment above to report on.", "error")
            return
        self._prepare_report_fields()
        directory = (self.report_dir or "").strip()
        if self.report_target == REPORT_TO_SERVER and not directory:
            self.report_status = ("Pick a destination folder.", "error")
            return
        self.report_busy = True
        self.report_status = ("", "")

        def failed(ex):
            self.report_busy = False
            self.report_status = (f"Export failed: {ex}", "error")
            self.refresh()

        self.s.job("Report").run(lambda: self._write_report(selected, directory, report_cls, extension), on_error=failed)

    def _report_file_name(self, extension: str) -> str:
        typed = (self.report_name or "").strip()
        if not typed:
            return default_report_name(self.state, extension, workspace=self.s.current_workspace)
        for known in tuple(f".{w.extension}" for w in REPORT_WRITERS.values()):
            if typed.lower().endswith(known):
                typed = typed[:-len(known)]
                break
        return f"{typed}.{extension}"

    def _write_report(self, selected: list, directory: str, report_cls: type, extension: str) -> None:
        try:
            name = self._report_file_name(extension)
            pair = tuple(selected[:2]) if len(selected) == 2 else None
            report = build_report(
                self.state, selected,
                include_per_class=bool(self.report_per_class), include_confusion=bool(self.report_confusion),
                comparison_pair=pair, snapshot_id=self._bookmark_for_report(name), report_cls=report_cls,
                focus=self._focus if self._many_classes else None,
                include_per_class_charts=bool(self.report_charts),
                notes=self._notes_text() if self.report_notes else "")
            if self.report_target == REPORT_TO_BROWSER:
                data = report.to_bytes()
                key = self.s.put_download(data, name, report.mime)
                self.report_link = f"dl/{self.s.sid}/{key}"
                self.s.cmd(download=self.report_link, filename=name)
                _log(f"report: {name} sent to the browser ({len(data) / 1024:,.0f} KB)")
                self.report_status = (f"Downloaded {name} ({len(data) / 1024:,.0f} KB) -- self-contained, "
                                      f"opens with no network.", "success")
                return
            dest = report.write(Path(directory) / name)
            size_kb = dest.stat().st_size / 1024
            _log(f"report: wrote {dest} ({size_kb:,.0f} KB)")
            self.report_status = (f"Wrote {saved_path_message(self.s, dest)} ({size_kb:,.0f} KB) -- self-contained, "
                                  f"opens with no network.", "success")
        finally:
            self.report_busy = False
            self.refresh()

    def _bookmark_for_report(self, report_name: str) -> str:
        workspace = getattr(self.s, "current_workspace", None)
        if workspace is None or not workspace.exists():
            return ""
        try:
            snapshot = library.create_snapshot(
                workspace, self.s.view_state.capture(), name=f"Report: {report_name}",
                description="Saved automatically when this report was exported.")
        except Exception as ex:  # noqa: BLE001
            _log(f"report: could not bookmark the view ({ex})")
            return ""
        return snapshot.id if snapshot else ""

    # ---- lifecycle ----

    def on_shown(self) -> None:
        if not self.built and self.state.dataset is not None and self.state.experiments:
            self.built = True
            self.rebuild(self._refresh_now)

    def can_update(self) -> bool:
        return self.built and self.state.dataset is not None and bool(self.state.experiments)

    def on_update(self, **_):
        self._metrics_cache.clear()
        self._curves_cache.clear()
        self._overlap_cache.clear()
        self._overview_cache.clear()
        self.slice_panel.invalidate()
        self.unc_panel.invalidate()
        self.built = True
        self.set_progress("Computing metrics...")
        self.rebuild(self._refresh_now)

    def _refresh_now(self) -> None:
        self._sync_checks()
        self._render_pass()

    def recompute_after_restore(self) -> None:
        if self.state.dataset is None or not self._selected_names():
            return
        self.on_update()

    def on_slice(self, op: str = "", **args):
        self.slice_panel.handle(op, args)

    def on_unc(self, op: str = "", **args):
        self.unc_panel.handle(op, args)

    def rename_experiment(self, old_name: str, new_name: str) -> None:
        self._metrics_cache.pop(old_name + PLAIN_SUFFIX, None)
        for key in [k for k in self._curves_cache if k[0] == old_name + PLAIN_SUFFIX]:
            self._curves_cache.pop(key)
        if old_name in self._metrics_cache:
            metrics = self._metrics_cache.pop(old_name)
            metrics.name = new_name
            self._metrics_cache[new_name] = metrics
        if old_name in self._overlap_cache:
            self._overlap_cache[new_name] = self._overlap_cache.pop(old_name)
        for key in [k for k in self._curves_cache if k[0] == old_name]:
            self._curves_cache[(new_name, key[1])] = self._curves_cache.pop(key)
        self.slice_panel.rename_experiment(old_name, new_name)
        self.unc_panel.rename_experiment(old_name, new_name)
        if old_name in self.checked:
            self.checked[new_name] = self.checked.pop(old_name)
        self._sync_checks()
        if not self.dirty and self.built:
            self.rebuild(self._render_pass, clear_stale=False)
        self.refresh()

    # ---- snapshots (see core/view_state.py) ----

    def view_state(self) -> dict:
        return {
            "metric": self.metric or "",
            "curve_target": self.curve_target or MACRO_AVERAGE,
            "selected": self._selected_names(),
            "order": list(self.state.experiments),
            "focus": self.class_focus.view_state(),
            "rules": self.rule_mode,
            "folded_groups": sorted(self.folded_groups),
        }

    def restore_view_state(self, state: dict) -> list:
        warnings = []
        loaded = set(self.state.experiments)
        order = [n for n in state.get("order", []) or [] if n in loaded]
        if order:
            self.state.reorder_experiments(order)
        self._sync_checks()
        selected = state.get("selected")
        if isinstance(selected, list):
            wanted = {n for n in selected if isinstance(n, str)}
            gone = sorted(wanted - loaded)
            if gone:
                warnings.append(f"Metrics: experiment(s) {', '.join(gone)} are not loaded.")
            self.checked = {name: name in wanted for name in self.state.experiments}
        metric = state.get("metric")
        if metric in METRIC_OPTIONS:
            self.metric = metric
        if state.get("rules") in dict(RULE_MODES):
            self.rule_mode = state["rules"]
        folded = state.get("folded_groups")
        if isinstance(folded, list):
            self.folded_groups = {g for g in folded if isinstance(g, str)}
        target = state.get("curve_target")
        if isinstance(target, str) and target:
            dataset = self.state.dataset
            known = [MACRO_AVERAGE] + (list(dataset.labels()) if dataset is not None else [])
            if target in known:
                self.curve_target = target
            else:
                warnings.append(f"Metrics: class '{target}' is not in this dataset -- curves show the macro average.")
        self.class_focus.restore_view_state(state.get("focus"))
        self.built = True
        self.refresh()
        return warnings
