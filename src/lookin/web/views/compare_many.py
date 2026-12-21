"""Compare tab, "Several experiments": what N experiments share, where they part.

A panel of the Compare tab (web/views/compare.py), which owns it and routes
its actions here. The numbers come from core/multi_comparison.py, computed
in the tab's background job; render() only draws them:

1. which experiments, and a Compare click;
2. four tiles -- every crop right everywhere, right in some only, wrong
   everywhere the same way (the likeliest labelling errors), wrong
   everywhere in different ways -- each opening its crops;
3. one row per experiment: accuracy, what only it gets right, what only it
   gets wrong, and the ceiling of the set (at least one right) beside the
   plurality vote;
4. the patterns -- a dot per experiment, filled when right -- most
   frequent first, each opening its crops (an UpSet plot as a table);
5. shared errors, experiment by experiment, and the classes every
   experiment gets wrong most often.
"""
from __future__ import annotations

from lookin.core import multi_comparison as mc
from lookin.core.chart_style import color_for_experiment
from lookin.web import html as h
from lookin.web.views.carousel import CarouselDialog
from lookin.web.views.common import status_line

# Labels of core.multi_comparison's group keys (compared in code, see CLAUDE.md).
GROUP_LABELS = {
    mc.GROUP_ALL_RIGHT: "Right in all",
    mc.GROUP_MIXED: "Right in some",
    mc.GROUP_ALL_WRONG_SAME: "Wrong in all, same class",
    mc.GROUP_ALL_WRONG_SPLIT: "Wrong in all, different classes",
}
GROUP_COLORS = {
    mc.GROUP_ALL_RIGHT: "var(--muted)",
    mc.GROUP_MIXED: "#3B78D8",
    mc.GROUP_ALL_WRONG_SAME: "#E53935",
    mc.GROUP_ALL_WRONG_SPLIT: "#EF8A00",
}
PATTERNS_SHOWN = 24
CLASSES_SHOWN = 15
RIGHT_COLOR = "#2E9E4F"
WRONG_COLOR = "#E53935"
STALE_DATA = "Data has changed -- this comparison is out of date."
STALE_PICK = "Experiments changed -- click Compare to update."


class ManyCompare:
    def __init__(self, view):
        self.v = view
        self.picked = None          # experiment names, in the workspace's order; None = the default
        self.baseline = None        # what the others are measured against; None = the first picked
        self.joined = None
        self.diff = None
        self.compared = None        # the names the shown results are for
        self.stale_text = ""
        self.error = ""

    # ---- which experiments ---------------------------------------------------

    @property
    def state(self):
        return self.v.state

    def names(self) -> list:
        """The picked experiments that are loaded, in the workspace's order;
        by default its first MAX_EXPERIMENTS."""
        loaded = list(self.state.experiments)
        if self.picked is None:
            return loaded[:mc.MAX_EXPERIMENTS]
        chosen = set(self.picked)
        return [n for n in loaded if n in chosen]

    def baseline_name(self) -> str | None:
        names = self.names()
        return self.baseline if self.baseline in names else (names[0] if names else None)

    def set_baseline(self, name: str) -> None:
        if name in self.names():
            self.baseline = name

    def can_compare(self) -> bool:
        return self.state.dataset is not None and mc.MIN_EXPERIMENTS <= len(self.names()) <= mc.MAX_EXPERIMENTS

    def check(self, name: str, value: bool) -> None:
        names = set(self.names())
        if value:
            names.add(name)
        else:
            names.discard(name)
        self.picked = [n for n in self.state.experiments if n in names]
        self._mark_if_changed()

    def pick_all(self, value: bool) -> None:
        self.picked = list(self.state.experiments)[:mc.MAX_EXPERIMENTS] if value else []
        self._mark_if_changed()

    def _mark_if_changed(self) -> None:
        if self.compared is not None and (self.compared != self.names() or (
                self.diff is not None and self.diff.against is not None
                and self.diff.against["baseline"] != self.baseline_name())):
            self.stale_text = STALE_PICK

    def on_data_change(self) -> None:
        if self.diff is not None:
            self.stale_text = STALE_DATA

    def rename_experiment(self, old: str, new: str) -> None:
        if self.baseline == old:
            self.baseline = new
        if self.diff is not None and self.diff.against is not None:
            a = self.diff.against
            if a["baseline"] == old:
                a["baseline"] = new
            for key in ("candidates", "best_share"):
                if old in a[key]:
                    a[key][new] = a[key].pop(old)
        if self.picked is not None:
            self.picked = [new if n == old else n for n in self.picked]
        if self.compared is not None:
            self.compared = [new if n == old else n for n in self.compared]
        if self.diff is not None:
            self.diff.experiments = [new if n == old else n for n in self.diff.experiments]
            for d in (self.diff.accuracy, self.diff.only_right, self.diff.only_wrong):
                if old in d:
                    d[new] = d.pop(old)
            self.diff.shared_errors = self.diff.shared_errors.rename(index={old: new}, columns={old: new})

    # ---- computing (the tab's background job) --------------------------------

    def compute(self) -> None:
        names = self.names()
        try:
            self.v.set_progress(f"Joining {len(names)} experiments...")
            joined = mc.build(self.state, names)
            self.v.set_progress("Counting the patterns...")
            diff = mc.compare(self.state, names, joined=joined)
            self.v.set_progress("Resampling the crops against the baseline...")
            diff.against = mc.against_baseline(joined, names, self.baseline_name())
        except Exception as ex:
            self.error = f"Error comparing experiments: {ex}"
            raise
        print(f"[lookin] compare: {len(names)} experiments -- {diff.n_common:,} common crops, "
              f"{diff.groups[mc.GROUP_ALL_WRONG_SAME] + diff.groups[mc.GROUP_ALL_WRONG_SPLIT]:,} wrong in all",
              flush=True)
        self.joined, self.diff, self.compared = joined, diff, names
        self.stale_text = self.error = ""

    # ---- rendering -----------------------------------------------------------

    def render(self) -> str:
        return self._head_html() + self._results_html()

    def stale_html(self) -> str:
        if not self.stale_text or self.diff is None or self.v.running:
            return ""
        return h.banner(self.stale_text, "stale",
                        actions=h.button("Update now", act_attr=self.v.a("many_compare"), icon_name="refresh", small=True))

    def _head_html(self) -> str:
        v, state = self.v, self.state
        loaded = list(state.experiments)
        picked = set(self.names())
        boxes = []
        for name in loaded:
            on = name in picked
            disabled = not on and len(picked) >= mc.MAX_EXPERIMENTS
            boxes.append(f'<span class="row-nw" style="gap:4px">{h.dot(color_for_experiment(name, state.color_slots), size=8)}'
                         f'{h.checkbox(name, on, change=v.c("many_check", name=name), disabled=disabled, ellipsis=True, title=name)}</span>')
        picker = (f'<div class="row-wrap" style="gap:6px 14px">{"".join(boxes)}</div>'
                  f'<div class="row" style="margin-top:6px"><span class="small muted grow">'
                  f'{len(picked)} of {len(loaded)} picked -- from {mc.MIN_EXPERIMENTS} to {mc.MAX_EXPERIMENTS}.</span>'
                  f'{h.button("First " + str(mc.MAX_EXPERIMENTS) if len(loaded) > mc.MAX_EXPERIMENTS else "All", act_attr=v.a("many_all", value=True), small=True, kind="ghost")}'
                  f'{h.button("None", act_attr=v.a("many_all", value=False), small=True, kind="ghost")}'
                  f'{h.select([(n, n) for n in self.names()], self.baseline_name() or "", change=v.c("many_baseline"), label="Baseline", title="The experiment every other is measured against, with intervals") if self.names() else ""}'
                  f'{h.button("Compare", act_attr=v.a("many_compare"), kind="primary", icon_name="refresh", disabled=not self.can_compare())}'
                  f'</div>')
        progress = v.progress_html() if v.progress_text else ""
        return h.section("Compare several experiments", picker + progress + self._summary_html(),
                         manual="several-experiments")

    def _summary_html(self) -> str:
        if self.error and self.diff is None:
            return f'<div class="cmp-gap">{h.banner(self.error, "error")}</div>'
        if self.diff is None:
            message = ("Load a dataset and at least two experiments in the 'Sources' tab."
                       if self.state.dataset is None or len(self.state.experiments) < 2
                       else "Tick the experiments to compare, then click Compare.")
            return f'<div class="cmp-gap">{h.banner(message, "info")}</div>'
        diff = self.diff
        tiles = "".join(self._tile(g, diff.groups[g], diff.n_common) for g in mc.GROUPS)
        notes = []
        if diff.n_excluded:
            notes.append(status_line(
                f"Compared on the {diff.n_common:,} crop(s) every experiment covers; {diff.n_excluded:,} covered "
                f"by some only are left out, since counts over different row sets cannot be compared.", "warning"))
        if diff.n_duplicates:
            notes.append(status_line(
                f"{diff.n_duplicates:,} row(s) repeat a uuid within an experiment: each crop counts once, with its "
                f"first row.", "warning"))
        if self.state.use_reviewed_labels:
            notes.append(status_line("Every model is judged against the reviewed labels (the overlay is on).",
                                     "neutral"))
        ceiling = (f"At least one right (the ceiling of a perfect pick among them): "
                   f"{_pct(diff.oracle_accuracy)} · plurality vote: {_pct(diff.majority_accuracy)} · "
                   f"best alone: {_pct(max(diff.accuracy.values()))}")
        return (f'<div class="cmp-sum"><div class="cmp-headline">{diff.n_common:,} crops, '
                f'{len(diff.experiments)} experiments</div><div class="muted">{h.e(ceiling)}</div>'
                f'<div class="cmp-tiles">{tiles}</div>{"".join(notes)}</div>')

    def _tile(self, group: str, count: int, total: int) -> str:
        share = f"{100 * count / total:.1f}%" if total else "--"
        color = GROUP_COLORS[group]
        act_attr = self.v.a("many_group", group=group) if count else ""
        return (f'<button type="button" class="cmp-tile" style="border-color:{color}"{act_attr}'
                f'{h.attrs(disabled=not count, title="Open these crops in the carousel" if count else None)}>'
                f'<span class="cmp-tile-h" style="color:{color}"><span>{h.e(GROUP_LABELS[group])}</span></span>'
                f'<span class="cmp-tile-n">{count:,}</span><span class="muted small">{h.e(share)}</span></button>')

    def _results_html(self) -> str:
        if self.diff is None:
            return ""
        return (self._against_section() + self._experiments_section() + self._patterns_section()
                + self._shared_section() + self._classes_section())

    def _against_section(self) -> str:
        a = self.diff.against if self.diff is not None else None
        if not a:
            return ""
        base = a["baseline"]

        def delta(d) -> str:
            if d is None or d.get("value") is None or d["value"] != d["value"]:
                return "--"
            low, high = d.get("low"), d.get("high")
            sure = low is not None and high is not None and (low > 0 or high < 0)
            color = (RIGHT_COLOR if d["value"] > 0 else WRONG_COLOR) if sure else "var(--muted)"
            span = (f'<span class="muted small"> [{100 * low:+.1f}, {100 * high:+.1f}]</span>'
                    if low is not None and high is not None else "")
            return f'<span style="color:{color}">{100 * d["value"]:+.1f}</span>{span}'
        rows = []
        for name in self.diff.experiments:
            best = a["best_share"].get(name)
            best_txt = f"{100 * best:.0f}%" if best is not None and best == best else "--"
            if name == base:
                rows.append(f'<tr><td>{self._name_cell(name)} <span class="muted small">baseline</span></td>'
                            f'<td class="num muted">--</td><td class="num muted">--</td><td class="num muted">--</td>'
                            f'<td class="num muted">--</td><td class="num">{best_txt}</td></tr>')
                continue
            c = a["candidates"][name]
            not_better = c["macro_f1"].get("p_not_positive")
            rows.append(f'<tr><td>{self._name_cell(name)}</td><td class="num">{delta(c["accuracy"])}</td>'
                        f'<td class="num">{delta(c["macro_f1"])}</td><td class="num">{delta(c["balanced_accuracy"])}</td>'
                        f'<td class="num">{"--" if not_better is None or not_better != not_better else f"{100 * not_better:.0f}%"}</td>'
                        f'<td class="num">{best_txt}</td></tr>')
        table = (f'<table class="tbl compact"><thead><tr><th>Experiment</th><th class="num">Accuracy (pts)</th>'
                 f'<th class="num">Macro F1 (pts)</th><th class="num">Balanced acc. (pts)</th>'
                 f'<th class="num" title="Share of resamples where its macro F1 is not above the baseline\'s">Not better</th>'
                 f'<th class="num" title="Share of resamples where it has the highest macro F1 of all">Best</th>'
                 f'</tr></thead><tbody>{"".join(rows)}</tbody></table>')
        return h.section(f"Against {base}", table, manual="several-experiments",
                         sub=f"Changes in points with 95% intervals, every experiment on the same {a['resamples']} "
                             f"resamples of the crops; colored when the interval excludes 0.")

    def _count_link(self, count: int, act_attr: str) -> str:
        if not count:
            return '<span class="muted">0</span>'
        return (f'<button type="button" class="btn-link mono" style="border:0;background:none;padding:0;cursor:pointer"'
                f'{act_attr} title="Open these crops">{count:,}</button>')

    def _name_cell(self, name: str) -> str:
        return (f'<span class="row-nw">{h.dot(color_for_experiment(name, self.state.color_slots), size=8)}'
                f'<span class="ell" title="{h.e(name)}" style="max-width:320px">{h.e(name)}</span></span>')

    def _experiments_section(self) -> str:
        diff, v = self.diff, self.v
        rows = []
        for i, name in enumerate(diff.experiments):
            rows.append(f'<tr><td>{self._name_cell(name)}</td><td class="num">{_pct(diff.accuracy[name])}</td>'
                        f'<td class="num">{self._count_link(diff.only_right[name], v.a("many_only", index=i, right=True))}</td>'
                        f'<td class="num">{self._count_link(diff.only_wrong[name], v.a("many_only", index=i, right=False))}</td></tr>')
        table = (f'<table class="tbl compact"><thead><tr><th>Experiment</th><th class="num">Accuracy</th>'
                 f'<th class="num">Only it right</th><th class="num">Only it wrong</th></tr></thead>'
                 f'<tbody>{"".join(rows)}</tbody></table>')
        return h.section("Each experiment against the others", table,
                         sub="What only one experiment gets right is what it brings; what only it gets wrong, "
                             "what it costs.")

    def _dots(self, pattern: str) -> str:
        cells = []
        for ch in pattern:
            right = ch == "1"
            cells.append(f'<td style="text-align:center;width:22px"><span title="{"right" if right else "wrong"}" '
                         f'style="display:inline-block;width:10px;height:10px;border-radius:50%;'
                         f'{"background:" + RIGHT_COLOR if right else "border:1.5px solid " + WRONG_COLOR}"></span></td>')
        return "".join(cells)

    def _patterns_section(self) -> str:
        diff, v = self.diff, self.v
        patterns = diff.patterns
        top = int(patterns["count"].max()) if len(patterns) else 0
        heads = "".join(f'<th style="text-align:center;width:22px" title="{h.e(n)}">{h.dot(color_for_experiment(n, self.state.color_slots), size=8)}</th>'
                        for n in diff.experiments)
        rows = []
        for _, row in patterns.head(PATTERNS_SHOWN).iterrows():
            count = int(row["count"])
            width = 100 * count / top if top else 0
            rows.append(f'<tr>{self._dots(row["pattern"])}'
                        f'<td class="num">{self._count_link(count, v.a("many_pattern", pattern=row["pattern"]))}</td>'
                        f'<td style="width:45%"><div style="height:10px;background:var(--acc);opacity:.55;width:{width:.1f}%"></div></td>'
                        f'<td class="num small muted">{100 * row["share"]:.1f}%</td></tr>')
        more = ""
        if len(patterns) > PATTERNS_SHOWN:
            more = f'<div class="lst-foot">{PATTERNS_SHOWN} most frequent of {len(patterns)} patterns.</div>'
        legend = "".join(f'<span class="row-nw small">{h.dot(color_for_experiment(n, self.state.color_slots), size=8)}{h.e(n)}</span>'
                         for n in diff.experiments)
        table = (f'<div class="row-wrap" style="gap:4px 12px;margin-bottom:6px">{legend}</div>'
                 f'<table class="tbl compact"><thead><tr>{heads}<th class="num">Crops</th><th></th><th class="num">Share</th>'
                 f'</tr></thead><tbody>{"".join(rows)}</tbody></table>{more}')
        return h.section("Patterns: who gets each crop right", table,
                         sub="One column per experiment, in the order above: a filled dot is right, a ring wrong.")

    def _shared_section(self) -> str:
        diff, v = self.diff, self.v
        m = diff.shared_errors
        names = diff.experiments
        heads = "".join(f'<th class="num" title="{h.e(n)}">{h.dot(color_for_experiment(n, self.state.color_slots), size=8)}</th>'
                        for n in names)
        rows = []
        for i, a in enumerate(names):
            errors_a = int(m.iloc[i, i])
            cells = []
            for j, _ in enumerate(names):
                value = int(m.iloc[i, j])
                share = value / errors_a if errors_a else 0.0
                shade = f"background:rgba(229,57,53,{0.05 + 0.25 * share:.2f})" if value else ""
                bold = "font-weight:600;" if i == j else ""
                cells.append(f'<td class="num" style="{bold}{shade}" title="{share:.0%} of the row\'s errors">'
                             f'{self._count_link(value, v.a("many_shared", i=i, j=j))}</td>')
            rows.append(f'<tr><td>{self._name_cell(a)}</td>{"".join(cells)}</tr>')
        table = (f'<table class="tbl compact"><thead><tr><th>Errors of</th>{heads}</tr></thead>'
                 f'<tbody>{"".join(rows)}</tbody></table>')
        return h.section("Shared errors", table,
                         sub="Crops both experiments get wrong; the diagonal is each one's own errors. "
                             "Shaded by the share of the row's errors.")

    def _classes_section(self) -> str:
        per = self.diff.per_class
        if per is None or per.empty:
            return ""
        rows = []
        for _, r in per.head(CLASSES_SHOWN).iterrows():
            rows.append(f'<tr><td>{h.e(str(r["label"]))}</td><td class="num">{int(r["n"]):,}</td>'
                        f'<td class="num">{int(r["all_right"]):,}</td><td class="num">{int(r["mixed"]):,}</td>'
                        f'<td class="num">{int(r["all_wrong"]):,}</td><td class="num">{_pct(r["oracle"])}</td></tr>')
        more = (f'<div class="lst-foot">{CLASSES_SHOWN} of {len(per)} classes, the most often wrong in all first.</div>'
                if len(per) > CLASSES_SHOWN else "")
        table = (f'<table class="tbl compact"><thead><tr><th>True class</th><th class="num">Crops</th>'
                 f'<th class="num">Right in all</th><th class="num">Right in some</th><th class="num">Wrong in all</th>'
                 f'<th class="num">At least one right</th></tr></thead><tbody>{"".join(rows)}</tbody></table>{more}')
        return h.section("By class", table)

    # ---- opening crops ---------------------------------------------------------

    def open_group(self, group: str) -> None:
        if self.joined is not None and group in mc.GROUPS:
            self._open(mc.rows_for_group(self.joined, group), GROUP_LABELS[group])

    def open_pattern(self, pattern: str) -> None:
        if self.joined is None or self.diff is None:
            return
        right = [n for n, ch in zip(self.diff.experiments, pattern) if ch == "1"]
        title = f"Right in {', '.join(right)} only" if right else "Wrong in all"
        if len(right) == len(self.diff.experiments):
            title = "Right in all"
        self._open(mc.rows_for_pattern(self.joined, pattern), title)

    def open_only(self, index: int, right: bool) -> None:
        if self.diff is None or not 0 <= index < len(self.diff.experiments):
            return
        name = self.diff.experiments[index]
        self._open(mc.rows_for_pattern(self.joined, self.diff.only_pattern(index, right)),
                   f"Only {name} {'right' if right else 'wrong'}")

    def open_shared(self, i: int, j: int) -> None:
        if self.diff is None:
            return
        names = self.diff.experiments
        if not (0 <= i < len(names) and 0 <= j < len(names)):
            return
        title = f"Errors of {names[i]}" if i == j else f"Wrong in both {names[i]} and {names[j]}"
        self._open(mc.rows_shared_errors(self.joined, i, j), title)

    def _open(self, rows, title: str) -> None:
        if rows is None or not len(rows):
            return
        state = self.state
        cols = state.dataset.columns
        names = self.diff.experiments
        suggestions = {str(u): str(p) for u, p in zip(rows[cols.uuid_col], rows[mc.COL_MAJORITY])}

        def page(start, end):
            # The carousel lists a record's fields under each crop: the
            # label, then each experiment's verdict under its own name --
            # not the positional columns the join is keyed by.
            out = []
            for r in rows.iloc[start:end].to_dict("records"):
                rec = {cols.uuid_col: r[cols.uuid_col], cols.crop_col: r[cols.crop_col], mc.COL_TRUE: r[mc.COL_TRUE]}
                for i, name in enumerate(names):
                    mark = "right" if r[mc.right_col(i)] else "wrong"
                    rec[name] = f"{r[mc.pred_col(i)]} ({float(r[mc.score_col(i)]):.2f}, {mark})"
                rec["plurality vote"] = r[mc.COL_MAJORITY]
                out.append(rec)
            return out
        dialog = CarouselDialog(
            self.v.s, f"{title}  ·  {len(rows):,} image(s)", state.dataset, len(rows), page,
            cols.crop_col, cols.uuid_col, review_source="compare", suggestions=suggestions,
            label_col=mc.COL_TRUE)
        self.v.s.open_dialog(dialog)

    # ---- snapshots -----------------------------------------------------------------

    def view_state(self) -> dict:
        return {"picked": list(self.picked) if self.picked is not None else None, "baseline": self.baseline}

    def restore_view_state(self, state: dict) -> list:
        loaded = set(self.state.experiments)
        if isinstance(state.get("baseline"), str) and state["baseline"] in loaded:
            self.baseline = state["baseline"]
        picked = state.get("picked")
        if not isinstance(picked, list):
            return []
        gone = [n for n in picked if isinstance(n, str) and n not in loaded]
        self.picked = [n for n in picked if isinstance(n, str) and n in loaded]
        return [f"Compare: experiment(s) {', '.join(gone)} are not loaded."] if gone else []


def _pct(value) -> str:
    return "--" if value is None or value != value else f"{100 * value:.1f}%"
