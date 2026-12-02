"""Export to Scope: one experiment's decisions written back into the
detection files Scope reads (core/detection_export.py).

Top to bottom: the experiment and the rule it is read with; the detections
to transform (the pool CSV that joins each crop to its line, and the tree of
prediction files when there is one); the classes -- which ones are
background, and what each model class is written as; the mode, with what
the score then means; where it goes. "Check" plans the export and writes
nothing: what would block it, the warnings, the counts, and the decisions
Lookin makes beside the ones Scope will read. "Write" is offered once a
check of the same settings found nothing blocking.
"""
from __future__ import annotations

import re
from typing import Optional

from lookin.core import decision_rule as dr
from lookin.core import detection_export as de
from lookin.web import html as h
from lookin.web.views.base import RebuildView
from lookin.web.views.files import FileBrowserDialog
from lookin.web.views.widgets import experiment_options, rule_tag

DASH = "—"


def _fmt(value) -> str:
    return DASH if value is None or value != value else f"{value:.3f}"


def _safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("._") or "export"


class ScopeExportView(RebuildView):
    name = "scope"
    title = "Export to Scope"
    stale_message = "Data has changed -- check the export again before writing it."

    def __init__(self, session):
        super().__init__(session)
        self.experiment: Optional[str] = None
        self.pool_path = ""
        self.tree_path = ""
        self.extension = de.DEFAULT_EXTENSION
        self.id_column = "uuid"
        self.split_column = ""
        self.split_value = ""
        self.mode = de.MODE_CLASSES_ONLY
        self.background: set = set()
        self.targets: dict = {}          # model class -> output class, when not its own name
        self.background_chosen = False   # the user set the background: no longer follows the rule
        self.out_root = ""
        self.export_name = ""
        self.decimals = str(de.DEFAULT_DECIMALS)
        self.abspaths_prefix = ""
        self.plan: Optional[de.ExportPlan] = None
        self.plan_key = None             # the settings the plan was made with
        self.result: Optional[de.ExportResult] = None
        self.message = ""

    # ---- state ----------------------------------------------------------

    def _labels(self) -> list:
        exp = self.state.experiments.get(self.experiment or "")
        return [str(l) for l in exp.class_labels[: len(exp.score_cols)]] if exp is not None else []

    def _sync(self) -> None:
        names = list(self.state.experiments)
        if self.experiment not in names:
            self._select(names[0] if names else None)
        elif not self.background_chosen:
            # Until the user ticks a box, the background follows the classes
            # the applied rule keeps out of the decision.
            follow = self._rule_out()
            if follow != self.background:
                self.background = follow
                self._invalidate()

    def on_shown(self) -> None:
        self._sync()

    def _rule_out(self) -> set:
        exp = self.state.experiments.get(self.experiment or "")
        if exp is None:
            return set()
        return set(dr.record_out_labels(exp.decision_rule)) & set(self._labels())

    def _select(self, name: Optional[str]) -> None:
        self.experiment = name
        labels = set(self._labels())
        # The classes the applied rule keeps out of the decision are the
        # natural background: the user ticks or unticks them below.
        self.background = (self.background & labels) if self.background_chosen else self._rule_out()
        self.targets = {k: v for k, v in self.targets.items() if k in labels}
        if name and not self.export_name:
            self.export_name = _safe_name(name)
        self._invalidate()

    def _spec(self) -> de.ExportSpec:
        try:
            decimals = int(self.decimals)
        except ValueError:
            decimals = -1
        return de.ExportSpec(
            pool_path=self.pool_path.strip(), out_root=self.out_root.strip(), name=self.export_name.strip(),
            tree_path=self.tree_path.strip(), extension=self.extension.strip() or de.DEFAULT_EXTENSION,
            id_column=self.id_column.strip() or "uuid", split_column=self.split_column.strip(),
            split_value=self.split_value.strip(), mode=self.mode, background=tuple(sorted(self.background)),
            targets=dict(self.targets), decimals=decimals, abspaths_prefix=self.abspaths_prefix.strip())

    def _key(self) -> tuple:
        exp = self.state.experiments.get(self.experiment or "")
        rule = exp.decision_rule.get("created") if exp is not None and exp.decision_rule else None
        spec = self._spec()
        return (self.experiment, rule, repr(spec))

    def _invalidate(self) -> None:
        self.plan = None
        self.plan_key = None

    def on_data_change(self) -> None:
        # Nothing is recomputed by itself: the plan is dropped, so nothing
        # is written from a check of other data.
        if self.plan is not None:
            self.message = "The data changed since the last check: check the export again."
        self._invalidate()

    def can_update(self) -> bool:
        return False

    # ---- computing --------------------------------------------------------

    def _check(self, write: bool) -> None:
        if not self.experiment:
            return
        key = self._key()
        self.set_progress("Checking the export...")
        plan, result = de.export_experiment(self.state, self.experiment, self._spec(), write=False,
                                            progress=self.set_progress)
        self.plan, self.plan_key = plan, key
        if write and plan.ok:
            self.set_progress(f"Writing {plan.counts.get('files', 0):,} file(s)...")
            try:
                result = de.write_export(plan)
            except (ValueError, OSError) as ex:
                self.message = f"Nothing was written: {ex}"
                return
            self.result = result
            # A written export is never written again: the next one needs
            # another name (check_output refuses the same one).
            self.plan_key = None
            if result.verified:
                self.s.toast(f"Exported {result.files:,} file(s) to {result.folder}.", "ok")
            else:
                self.s.toast("Exported, but the check after writing found problems: see below.", "warn")

    def on_check(self, **_):
        self.message = ""
        self.result = None
        if not self.experiment:
            return
        problem = self._missing()
        if problem:
            self.message = problem
            self.refresh()
            return
        self.rebuild(lambda: self._check(write=False), clear_stale=False)

    def on_write(self, **_):
        self.message = ""
        if self.plan is None or not self.plan.ok or self.plan_key != self._key():
            self.message = "Check the export with these settings first."
            self.refresh()
            return
        self.result = None
        self.rebuild(lambda: self._check(write=True), clear_stale=False)

    def _missing(self) -> str:
        if not self.pool_path.strip():
            return "Give the pool CSV: it is what joins each crop of the experiment to its detection."
        if not self.out_root.strip():
            return "Give the folder the export is written under."
        if not self.export_name.strip():
            return "Give the export a name: it is the name of its folder."
        return ""

    # ---- actions ----------------------------------------------------------

    def _set(self, attr: str, value) -> None:
        setattr(self, attr, str(value or ""))
        self._invalidate()
        self.message = ""
        self.refresh()

    def on_experiment(self, value="", **_):
        if value in self.state.experiments:
            self.export_name = ""
            self._select(value)
            self.result = None
            self.refresh()

    def on_field(self, which="", value="", **_):
        if which in ("pool_path", "tree_path", "extension", "id_column", "split_column", "split_value",
                     "out_root", "export_name", "decimals", "abspaths_prefix"):
            self._set(which, value)

    def on_mode(self, value="", **_):
        if value in dict(de.MODES):
            self.mode = value
            self._invalidate()
            self.refresh()

    def on_background(self, label="", value=False, **_):
        label = str(label)
        if label not in self._labels():
            return
        if value:
            self.background.add(label)
        else:
            self.background.discard(label)
        self.background_chosen = True
        self._invalidate()
        self.refresh()

    def on_target(self, label="", value="", **_):
        label, value = str(label), str(value or "").strip()
        if label not in self._labels():
            return
        if value and value != label:
            self.targets[label] = value
        else:
            self.targets.pop(label, None)
        self._invalidate()
        self.refresh()

    def on_rule_background(self, **_):
        exp = self.state.experiments.get(self.experiment or "")
        if exp is not None:
            self.background = self._rule_out()
            self.background_chosen = False
            self._invalidate()
            self.refresh()

    def on_reset_mapping(self, **_):
        self.targets = {}
        self.background = set()
        self.background_chosen = True
        self._invalidate()
        self.refresh()

    def _browse(self, attr: str, title: str, extensions=None, dirs_only: bool = False) -> None:
        def picked(path: str) -> None:
            self._set(attr, path)
            self.s.mark("dialogs")

        self.s.open_dialog(FileBrowserDialog(picked, getattr(self, attr), extensions, dirs_only=dirs_only,
                                             title=title))

    def on_browse(self, which="", **_):
        if which == "pool":
            self._browse("pool_path", "Which pool CSV?", {".csv"})
        elif which == "tree_dir":
            self._browse("tree_path", "Which folder of prediction files?", dirs_only=True)
        elif which == "tree_list":
            self._browse("tree_path", "Which list of prediction files?")
        elif which == "out":
            self._browse("out_root", "Write the export under which folder?", dirs_only=True)
        elif which == "mapping":
            def picked(path: str) -> None:
                self._load_mapping(path)
                self.s.mark("dialogs")

            self.s.open_dialog(FileBrowserDialog(picked, self.pool_path, {".csv"}, title="Which class mapping CSV?"))

    def _load_mapping(self, path: str) -> None:
        labels = self._labels()
        try:
            targets, background = de.read_mapping_csv(path)
        except ValueError as ex:
            self.message = str(ex)
            self.refresh()
            return
        unknown = sorted((set(targets) | set(background)) - set(labels))
        missing = [l for l in labels if l not in targets and l not in background]
        self.targets = {k: v for k, v in targets.items() if k in labels and v != k}
        self.background = set(background) & set(labels)
        self.background_chosen = True
        self._invalidate()
        notes = []
        if unknown:
            notes.append(f"{len(unknown)} class(es) of the file are not classes of {self.experiment} and were "
                         f"ignored: {', '.join(unknown[:8])}.")
        if missing:
            notes.append(f"{len(missing)} class(es) of {self.experiment} are not in the file and keep their own "
                         f"name: {', '.join(missing[:8])}.")
        self.message = " ".join(notes)
        self.s.toast("Class mapping loaded.", "ok")
        self.refresh()

    def on_download_mapping(self, **_):
        labels = self._labels()
        try:
            mapping = de.build_mapping(labels, self.background, self.targets)
        except ValueError as ex:
            self.message = f"The mapping cannot be saved: {ex}."
            self.refresh()
            return
        filename = f"{_safe_name(self.experiment or 'classes')}_class_mapping.csv"
        key = self.s.put_download(de.mapping_csv(mapping, labels).encode("utf-8"), filename, "text/csv")
        self.s.cmd(download=f"/dl/{self.s.sid}/{key}", filename=filename)

    # ---- rendering ----------------------------------------------------------

    def render(self) -> str:
        self._sync()
        state = self.state
        parts = []
        if not state.experiments:
            parts.append(h.banner("Load at least one experiment (results CSV) in the 'Sources' tab first.", "info"))
            return f'<div class="stack">{"".join(parts)}</div>'
        parts.append(self._head_html())
        parts.append(self._detections_html())
        parts.append(self._classes_html())
        parts.append(self._mode_html())
        parts.append(self._output_html())
        if self.progress_text or self.error:
            parts.append(self.progress_html())
        if self.plan is not None:
            parts.append(self._plan_html(self.plan))
        if self.result is not None:
            parts.append(self._result_html(self.result))
        return f'<div class="stack">{"".join(parts)}</div>'

    def _head_html(self) -> str:
        state = self.state
        picker = h.select(experiment_options(state, list(state.experiments)), self.experiment or "",
                          change=self.c("experiment"), label="Experiment")
        exp = state.experiments.get(self.experiment or "")
        if exp is not None and exp.decision_rule:
            rule = exp.decision_rule
            out = dr.record_out_labels(rule)
            status = h.banner(
                f"Written as every tab reads {self.experiment}: with its decision rule, {dr.describe_rule(rule)} "
                f"({rule.get('created', '')})"
                f"{', ' + ', '.join(out) + ' out of the decision' if out else ''}.",
                "warn" if dr.is_tuned_on_evaluation(rule) else "info")
        else:
            status = h.banner(f"No decision rule is applied to {self.experiment}: its scores are written as read. "
                              f"Apply one in the Decision Rule tab to deliver its decisions.", "info")
        body = f'<div class="row-wrap">{picker}{rule_tag(state, self.experiment) if self.experiment else ""}</div>{status}'
        return h.section("Export to Scope", body, manual="scope-export",
                         sub="The detector's files, with this experiment's classes in place of theirs.")

    def _path_row(self, label: str, attr: str, browse: str, title: str, extra_button: str = "") -> str:
        field = h.text_input(getattr(self, attr), label=label, change=self.c("field", which=attr), width=640,
                             mono=True, extra=" data-force=1")
        return (f'<div class="row">{field}{h.button(icon_name="folder", act_attr=self.a("browse", which=browse), title=title)}'
                f'{extra_button}</div>')

    def _detections_html(self) -> str:
        pool = self._path_row("Pool CSV", "pool_path", "pool", "Browse for the pool CSV")
        tree = self._path_row("Prediction files (folder or list)", "tree_path", "tree_dir", "Browse for a folder",
                              h.button(icon_name="file", act_attr=self.a("browse", which="tree_list"),
                                       title="Browse for a text list of files"))
        small = (f'<div class="row-wrap">'
                 f'{h.text_input(self.extension, label="Extension", width=80, change=self.c("field", which="extension"), mono=True)}'
                 f'{h.text_input(self.id_column, label="Id column", width=110, change=self.c("field", which="id_column"), mono=True)}'
                 f'{h.text_input(self.split_column, label="Keep pool rows where column", width=140, change=self.c("field", which="split_column"), placeholder="(every row)")}'
                 f'{h.text_input(self.split_value, label="is", width=100, change=self.c("field", which="split_value"))}'
                 f'</div>')
        note = ('<div class="muted small"><i>Without prediction files, one file per image of the pool is rebuilt '
                'from it.</i></div>')
        return h.section("Detections", pool + tree + small + note, manual="scope-export-inputs",
                         sub="The pool joins each crop to its line; the files are the product to transform.")

    def _classes_html(self) -> str:
        labels = self._labels()
        if not labels:
            return ""
        rows = []
        for label in labels:
            bg = label in self.background
            target = "" if bg else self.targets.get(label, label)
            rows.append(
                f'<tr><td><b>{h.e(label)}</b></td>'
                f'<td>{h.checkbox("", bg, change=self.c("background", label=label), title="Nothing here: never written as a column")}</td>'
                f'<td>{h.text_input(target, width=180, change=self.c("target", label=label), disabled=bg, mono=True, placeholder="background" if bg else label)}</td></tr>')
        table = ('<div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>Model class</th>'
                 '<th title="A class that means there is no object">Background</th>'
                 '<th title="The class column it is written in; classes sharing one are summed">Written as</th>'
                 f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
        outputs = []
        error = ""
        try:
            mapping = de.build_mapping(labels, self.background, self.targets)
            outputs = mapping.outputs(labels)
        except ValueError as ex:
            error = h.banner(f"This mapping cannot be written: {ex}.", "error")
        summary = (f'<div class="small">Written columns: <b>{h.e(", ".join(outputs))}</b>'
                   f'{" -- background: " + h.e(", ".join(sorted(self.background))) if self.background else " -- no background class"}'
                   f'</div>') if outputs else ""
        exp = self.state.experiments.get(self.experiment or "")
        rule_out = dr.record_out_labels(exp.decision_rule) if exp is not None else []
        actions = (h.button("Load a mapping CSV", act_attr=self.a("browse", which="mapping"), small=True,
                            icon_name="folder")
                   + h.button("Download this mapping", act_attr=self.a("download_mapping"), small=True,
                              icon_name="download", kind="ghost")
                   + (h.button("Background = the rule's classes out of the decision",
                               act_attr=self.a("rule_background"), small=True, kind="ghost") if rule_out else "")
                   + h.button("Reset", act_attr=self.a("reset_mapping"), small=True, kind="ghost"))
        return h.section("Classes", f'<div class="row-wrap">{actions}</div>{table}{summary}{error}',
                         manual="scope-export-classes",
                         sub="Tick the background classes; give each other class the column it is written in.")

    def _mode_html(self) -> str:
        pick = h.segmented(de.MODES, self.mode, act_for=lambda k: self.a("mode", value=k), label="Mode")
        meaning = h.banner(de.score_meaning(self.mode), "warn" if self.mode == de.MODE_REJECT else "info")
        no_bg = ""
        if not self.background:
            no_bg = h.banner("No class is ticked as background: in both modes the score stays the detector's and "
                             "nothing can be rejected.", "warn")
        return h.section("Mode", f'<div class="row-wrap">{pick}</div>{meaning}{no_bg}', manual="scope-export-modes",
                         sub="Whether the classifier may say there is no object.")

    def _output_html(self) -> str:
        root = self._path_row("Write under the folder", "out_root", "out", "Browse for the output folder")
        small = (f'<div class="row-wrap">'
                 f'{h.text_input(self.export_name, label="Export name", width=220, change=self.c("field", which="export_name"), mono=True)}'
                 f'{h.text_input(self.decimals, label="Decimals", width=60, change=self.c("field", which="decimals"))}'
                 f'{h.text_input(self.abspaths_prefix, label="Root written in the file list", width=220, change=self.c("field", which="abspaths_prefix"), mono=True, placeholder="(the folder above)", title="For a consumer that mounts the same data under another root")}'
                 f'</div>')
        current = self.plan is not None and self.plan_key == self._key()
        can_write = current and self.plan.ok and not self.running
        buttons = (h.button("Check", act_attr=self.a("check"), kind="primary" if not can_write else "",
                            icon_name="check", disabled=self.running,
                            title="Read and join everything, and say what would be written -- writes nothing")
                   + h.button("Write the export", act_attr=self.a("write"), kind="primary", icon_name="download",
                              disabled=not can_write,
                              title="Offered once a check of these very settings found nothing blocking"))
        message = h.banner(self.message, "warn") if self.message else ""
        where = ""
        if self.out_root.strip() and self.export_name.strip():
            where = (f'<div class="muted small"><i>Writes the folder '
                     f'{h.e(self.out_root.rstrip("/"))}/{h.e(self.export_name)}, the list '
                     f'abspaths_{h.e(self.export_name)}.txt beside it, a SOURCE.md and the class mapping inside it. '
                     f'An existing folder of that name is never overwritten.</i></div>')
        return h.section("Output", root + small + where + f'<div class="row-wrap">{buttons}</div>' + message,
                         manual="scope-export")

    def _plan_html(self, plan: de.ExportPlan) -> str:
        parts = []
        stale = self.result is None and self.plan_key != self._key()
        if stale:
            parts.append(h.banner("The settings changed since this check: check again before writing.", "stale"))
        if plan.blocking:
            parts.append(h.banner("The export cannot be written:", "error", lines=plan.blocking))
        for warning in plan.warnings:
            parts.append(h.banner(warning, "warn"))
        if plan.notes:
            parts.append(h.banner("", "info", lines=plan.notes))
        if plan.counts:
            rows = "".join(f'<tr><td>{h.e(k)}</td><td class="num">{v:,}</td></tr>' for k, v in plan.counts.items())
            parts.append(f'<div class="tbl-wrap"><table class="tbl compact"><tbody>{rows}</tbody></table></div>')
        if plan.summary is not None:
            parts.append(self._summary_html(plan.summary))
        title = "Ready to write" if plan.ok and not stale and self.result is None else "Check"
        return h.section(title, "".join(parts), manual="scope-export",
                         sub=f"{plan.counts.get('files', 0):,} file(s), {plan.counts.get('lines', 0):,} line(s)"
                         if plan.counts else "")

    def _summary_html(self, s: de.DecisionSummary) -> str:
        rows = (f'<tr><td>Accuracy</td><td class="num">{_fmt(s.accuracy_lookin)}</td>'
                f'<td class="num"><b>{_fmt(s.accuracy_delivered)}</b></td></tr>'
                f'<tr><td>Macro F1</td><td class="num">{_fmt(s.macro_f1_lookin)}</td>'
                f'<td class="num"><b>{_fmt(s.macro_f1_delivered)}</b></td></tr>')
        table = ('<div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>On the written classes</th>'
                 '<th class="num">As the rule decides</th><th class="num">As Scope will read it</th></tr></thead>'
                 f'<tbody>{rows}</tbody></table></div>')
        return (f'<div class="small"><b>Decisions</b>, on the {s.rows:,} labelled detection(s) of the dataset that '
                f'are in this export</div>{table}<div class="muted small"><i>{h.e(s.note)}</i></div>')

    def _result_html(self, result: de.ExportResult) -> str:
        lines = [f"Folder: {result.folder}", f"File list: {result.list_path}",
                 f"{result.files:,} file(s), {result.lines:,} line(s)."]
        parts = []
        if result.verified:
            parts.append(h.banner("Written and read back: every file has the same header, the lines of their "
                                  "source in the same order, the same boxes, and the class Scope reads is the one "
                                  "planned.", "ok", lines=lines))
        else:
            parts.append(h.banner("Written, but reading it back found problems:", "error",
                                  lines=result.problems + lines))
        if result.rounding_ties:
            parts.append(h.banner(f"{result.rounding_ties:,} line(s) have two class columns equal once rounded: "
                                  f"Scope takes the first. Export again with more decimals to separate them.",
                                  "warn"))
        return h.section("Written", "".join(parts), manual="scope-export")
