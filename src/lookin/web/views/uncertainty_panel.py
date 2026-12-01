"""The Metrics tab's Uncertainty section (core/uncertainty.py): how far each
metric would move on another draw of the evaluation rows, and where that
noise comes from -- which classes, which crops, which values of a column.

Nothing is computed until Compute is pressed (a bootstrap is a few hundred
passes over the rows); the experiment, metric and column picked below the
table only redraw, except the column split, which runs one bootstrap per
value. A component of MetricsView: its controls are `metrics:unc` actions
with an `op`.
"""
from __future__ import annotations

import traceback

import numpy as np

from lookin.core import charts
from lookin.core import uncertainty as un
from lookin.web import html as h
from lookin.web.views.carousel import CarouselDialog
from lookin.web.views.media import fig_html

# Labels of the metrics (keys are core/uncertainty.py's).
METRIC_LABELS = {
    un.M_ACCURACY: "Accuracy",
    un.M_BALANCED_ACCURACY: "Balanced accuracy",
    un.M_MACRO_F1: "Macro F1",
    un.M_WEIGHTED_F1: "Weighted F1",
    un.M_MCC: "MCC",
    un.M_MACRO_AP: "Macro AP",
    un.M_MACRO_ROC_AUC: "Macro ROC-AUC",
}
DECOMPOSE_LABELS = tuple((m, METRIC_LABELS[m]) for m in un.DECOMPOSABLE)
NO_COLUMN = ""
CLASSES_SHOWN = 12
CROPS_SHOWN = 15


def _fmt(value, digits: int = 3) -> str:
    return f"{value:.{digits}f}" if value is not None and value == value else "—"


def _log(msg: str) -> None:
    print(f"[lookin] {msg}", flush=True)


class UncertaintyPanel:
    def __init__(self, owner, session, action: str = "unc"):
        self.owner = owner
        self.s = session
        self.action = action
        self.resamples = str(un.DEFAULT_RESAMPLES)
        self.cluster_col = NO_COLUMN
        self.with_ranking = False
        self.chart_metric = un.M_MACRO_F1
        self.focus = ""                     # the series whose noise is split
        self.focus_metric = un.M_MACRO_F1
        self.split_col = NO_COLUMN
        self.busy = ""
        self.error = ""
        self.results: dict = {}             # series key -> (Problem, Bootstrap)
        self._column_cache: dict = {}       # (series, column, metric) -> DataFrame

    # ---- lifecycle ----

    def invalidate(self) -> None:
        self.results.clear()
        self._column_cache.clear()

    def rename_experiment(self, old: str, new: str) -> None:
        self.invalidate()

    def _columns(self) -> list:
        dataset = self.s.state.dataset
        if dataset is None:
            return []
        cols = dataset.columns
        skip = {cols.label_col, cols.crop_col}
        return [c for c in dataset.df.columns if c not in skip]

    # ---- computing ----

    def _merged(self, key: str):
        merged, name = self.owner._merged_of(key)
        return merged, name

    def _compute(self) -> None:
        state = self.s.state
        keys = [k for k, _n, _r in self.owner._series(self.owner._selected_names())]
        try:
            resamples = int(str(self.resamples).strip())
        except ValueError:
            resamples = un.DEFAULT_RESAMPLES
        resamples = max(un.MIN_RESAMPLES, min(un.MAX_RESAMPLES, resamples))
        self.resamples = str(resamples)
        results = {}
        cols = state.dataset.columns
        for i, key in enumerate(keys):
            merged, name = self._merged(key)
            if merged is None:
                continue
            exp = state.experiments[name]
            self.busy = f"Resampling {key} ({i + 1} of {len(keys)})..."
            self.owner.refresh()
            problem = un.prepare(merged, cols.label_col, list(exp.score_cols),
                                 list(exp.class_labels[: len(exp.score_cols)]), uuid_col=cols.uuid_col or "",
                                 with_scores=self.with_ranking)
            clusters = merged[self.cluster_col].to_numpy() if self.cluster_col and self.cluster_col in merged else None
            results[key] = (problem, un.bootstrap(problem, resamples, clusters=clusters,
                                                  cluster_col=self.cluster_col if clusters is not None else "",
                                                  with_ranking=self.with_ranking))
        self.results = results
        self._column_cache.clear()
        if self.focus not in results:
            self.focus = next(iter(results), "")
        if self.split_col:
            self._split()

    def _split(self) -> None:
        key = (self.focus, self.split_col, self.focus_metric)
        if not self.focus or not self.split_col or key in self._column_cache or self.focus not in self.results:
            return
        merged, _name = self._merged(self.focus)
        if merged is None or self.split_col not in merged:
            return
        problem, boot = self.results[self.focus]
        self.busy = f"Splitting the variance by {self.split_col}..."
        self.owner.refresh()
        self._column_cache[key] = un.column_shares(problem, merged[self.split_col].to_numpy(), self.focus_metric,
                                                   resamples=max(un.MIN_RESAMPLES, boot.resamples // 2))

    def _run(self, work) -> None:
        self.error = ""

        def run():
            try:
                work()
            except Exception as ex:  # noqa: BLE001
                traceback.print_exc()
                self.error = f"Could not compute: {ex}"
            finally:
                self.busy = ""
                self.owner.refresh()

        self.busy = self.busy or "Computing..."
        self.s.job("Uncertainty").run(run)

    # ---- rendering ----

    def render(self) -> str:
        c = lambda op: h.on_change(self.owner.target, self.action, op=op)   # noqa: E731
        a = lambda op, **kw: h.act(self.owner.target, self.action, op=op, **kw)   # noqa: E731
        columns = self._columns()
        controls = (
            f'<div class="row-wrap">'
            f'{h.text_input(self.resamples, label="Resamples", width=70, change=c("resamples"))}'
            f'{h.select([(NO_COLUMN, "Rows one by one")] + [(col, f"Whole groups of {col}") for col in columns], self.cluster_col, change=c("cluster"), label="Resample", title="Crops of one image, sequence or site succeed and fail together: resample whole groups of them (a cluster bootstrap)")}'
            f'{h.checkbox("AP and ROC-AUC too (slower)", self.with_ranking, change=c("ranking"))}'
            f'{h.button("Compute", act_attr=a("compute"), kind="primary", icon_name="chart", disabled=bool(self.busy))}'
            f'</div>')
        parts = [controls]
        if self.busy:
            parts.append(h.spinner(self.busy))
        if self.error:
            parts.append(h.banner(self.error, "error"))
        if self.results:
            parts.append(self._table())
            parts.append(self._chart(c))
            parts.append(self._noise(c, a, columns))
        return h.section("Uncertainty", "".join(parts), manual="bootstrap-uncertainty",
                         sub="how far each metric would move on another draw of the evaluated rows")

    def _table(self) -> str:
        first = next(iter(self.results.values()))[1]
        metrics = [m for m in un.ALL_METRICS if m in first.intervals]
        clustered = bool(first.cluster_col)
        head = "<th>Experiment</th><th class=num>Rows</th>" + "".join(
            f"<th class=num>{h.e(METRIC_LABELS[m])}</th>" for m in metrics)
        if clustered:
            head += "<th class=num title=\"Variance of macro F1 with whole groups resampled, over its variance with rows resampled one by one\">Design effect</th>"
        rows = []
        for key, (_problem, boot) in self.results.items():
            cells = "".join(
                f'<td class="num"><b>{_fmt(boot.intervals[m].value)}</b>'
                f'<div class="small muted">[{_fmt(boot.intervals[m].low)}, {_fmt(boot.intervals[m].high)}]</div></td>'
                for m in metrics)
            if clustered:
                cells += f'<td class="num">{_fmt(boot.design_effect(un.M_MACRO_F1), 2)}</td>'
            rows.append(f'<tr><td><span class="row-nw">{h.dot(self.owner._color(key), size=10)}{h.name(key)}</span></td>'
                        f'<td class="num">{boot.n_rows:,}</td>{cells}</tr>')
        note = (f"95% percentile intervals from {first.resamples} resamples"
                + (f" of whole groups of {first.cluster_col} ({first.n_clusters:,} groups)" if clustered else
                   " of the rows") + ".")
        return (f'<div class="tbl-wrap"><table class="tbl compact"><thead><tr>{head}</tr></thead>'
                f'<tbody>{"".join(rows)}</tbody></table></div><div class="muted small"><i>{h.e(note)}</i></div>')

    def _chart(self, c) -> str:
        first = next(iter(self.results.values()))[1]
        options = [(m, METRIC_LABELS[m]) for m in un.ALL_METRICS if m in first.intervals]
        if self.chart_metric not in dict(options):
            self.chart_metric = un.M_MACRO_F1
        intervals = {k: b.intervals[self.chart_metric] for k, (_p, b) in self.results.items()}
        rows = ({k: b.row_intervals[self.chart_metric] for k, (_p, b) in self.results.items()
                 if self.chart_metric in b.row_intervals} or None)
        colors = {k: self.owner._color(k) for k in intervals}
        fig = charts.metric_intervals(intervals, METRIC_LABELS[self.chart_metric], colors,
                                      names=self.owner._chart_labels(intervals), row_intervals_by_name=rows)
        picker = h.select(options, self.chart_metric, change=c("chart_metric"), label="Metric")
        return f'<div class="row">{picker}</div>' + fig_html(self.s, fig, f"{METRIC_LABELS[self.chart_metric]} intervals")

    def _noise(self, c, a, columns) -> str:
        if self.focus not in self.results:
            return ""
        problem, boot = self.results[self.focus]
        metric = self.focus_metric
        label = METRIC_LABELS[metric]
        controls = (f'<div class="row-wrap">'
                    f'{h.select([(k, k) for k in self.results], self.focus, change=c("focus"), label="Experiment")}'
                    f'{h.select(list(DECOMPOSE_LABELS), metric, change=c("focus_metric"), label="Metric")}'
                    f'{h.select([(NO_COLUMN, "No column")] + [(col, col) for col in columns], self.split_col, change=c("split"), label="Split by column")}'
                    f'</div>')
        # classes
        shares = un.class_shares(problem, boot, metric).head(CLASSES_SHOWN)
        class_rows = "".join(
            f'<tr><td>{h.e(str(r.label))}</td><td class="num">{int(r.support):,}</td><td class="num">{_fmt(r.f1)}</td>'
            f'<td class="num">{_fmt(r.f1_se)}</td><td class="num"><b>{r.share:.0%}</b></td></tr>'
            for r in shares.itertuples())
        classes = (f'<div style="flex:1 1 360px"><div class="subhead">Classes that make it noisy</div>'
                   f'<div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>Class</th><th class=num>Support</th>'
                   f'<th class=num>F1</th><th class=num>F1 spread</th><th class=num>Share of variance</th></tr></thead>'
                   f'<tbody>{class_rows}</tbody></table></div></div>')
        # crops
        infl = un.influence(problem, metric)
        order = np.argsort(-np.abs(infl), kind="stable")[:CROPS_SHOWN]
        crop_rows = []
        for i in order:
            uuid = str(problem.uuids[i]) if problem.uuids is not None else str(i)
            t = problem.labels[problem.t[i]] if problem.t[i] >= 0 else "—"
            p = problem.labels[problem.p[i]] if problem.p[i] >= 0 else "—"
            crop_rows.append(f'<tr><td class="mono small">{h.e(uuid)}</td><td>{h.e(str(t))}</td>'
                             f'<td class="{"" if t == p else "c-err"}">{h.e(str(p))}</td>'
                             f'<td class="num">{infl[i] * 1000:+.2f}</td></tr>')
        crops = (f'<div style="flex:1 1 360px"><div class="row-nw"><span class="subhead grow">Crops it leans on most</span>'
                 f'{h.button("View them", act_attr=a("crops"), icon_name="image", small=True, disabled=problem.uuids is None)}</div>'
                 f'<div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>uuid</th><th>True</th><th>Predicted</th>'
                 f'<th class=num title="{h.e(label)} with this crop minus without it, in thousandths">Effect (‰)</th></tr></thead>'
                 f'<tbody>{"".join(crop_rows)}</tbody></table></div></div>')
        body = [controls, f'<div class="row-wrap" style="align-items:flex-start;gap:18px">{classes}{crops}</div>']
        # column
        split = self._column_cache.get((self.focus, self.split_col, metric))
        if self.split_col and split is not None:
            rows = "".join(
                f'<tr><td>{h.e(str(r.value))}</td><td class="num">{int(r.rows):,}</td><td class="num">{_fmt(r.metric)}</td>'
                f'<td class="num"><b>{r.share:.0%}</b></td></tr>' for r in split.head(20).itertuples())
            skipped = split.attrs.get("not_measured", 0)
            body.append(f'<div class="subhead">By {h.e(self.split_col)}</div><div class="tbl-wrap"><table class="tbl compact">'
                        f'<thead><tr><th>Value</th><th class=num>Rows</th><th class=num>{h.e(label)}</th>'
                        f'<th class=num>Share of variance</th></tr></thead><tbody>{rows}</tbody></table></div>'
                        + (f'<div class="muted small"><i>{skipped} rarer value(s) not measured.</i></div>' if skipped else ""))
        # replicates
        values = {k: {m: iv.value for m, iv in b.intervals.items()} for k, (_p, b) in self.results.items()}
        spread = un.replicate_spread(values, self.s.state.groups)
        if spread:
            rows = []
            for item in spread:
                st = item["metrics"].get(metric)
                if st is None:
                    continue
                boot_se = np.mean([self.results[n][1].intervals[metric].se for n in item["members"]])
                rows.append(f'<tr><td>{h.e(item["group"])}</td><td class="num">{len(item["members"])}</td>'
                            f'<td class="num">{_fmt(st["mean"])}</td><td class="num">{_fmt(st["sd"])}</td>'
                            f'<td class="num">{_fmt(boot_se)}</td></tr>')
            if rows:
                body.append(f'<div class="subhead">Across the runs of each experiment group</div>'
                            f'<div class="tbl-wrap"><table class="tbl compact"><thead><tr><th>Group</th><th class=num>Runs</th>'
                            f'<th class=num>Mean</th><th class=num>Spread across runs</th><th class=num>Spread from resampling</th>'
                            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
        return f'<div class="subhead" style="margin-top:8px">Where the noise comes from</div>{"".join(body)}'

    # ---- actions ----

    def handle(self, op: str, args: dict) -> None:
        value = args.get("value")
        if op == "resamples":
            self.resamples = str(value or "")
        elif op == "cluster":
            self.cluster_col = str(value or "")
        elif op == "ranking":
            self.with_ranking = bool(value)
        elif op == "compute":
            if self.s.state.dataset is not None and not self.busy:
                self._run(self._compute)
        elif op == "chart_metric" and value in METRIC_LABELS:
            self.chart_metric = value
        elif op == "focus" and value in self.results:
            self.focus = value
            self._run(self._split)
        elif op == "focus_metric" and value in un.DECOMPOSABLE:
            self.focus_metric = value
            self._run(self._split)
        elif op == "split":
            self.split_col = str(value or "")
            self._run(self._split)
        elif op == "crops":
            self._open_crops()

    def _open_crops(self) -> None:
        if self.focus not in self.results:
            return
        problem, _boot = self.results[self.focus]
        merged, name = self._merged(self.focus)
        state = self.s.state
        if merged is None or problem.uuids is None:
            return
        infl = un.influence(problem, self.focus_metric)
        order = np.argsort(-np.abs(infl), kind="stable")[:200]
        subset = merged.iloc[order]
        cols = state.dataset.columns
        self.s.open_dialog(CarouselDialog(
            self.s, f"{self.focus}  ·  the crops {METRIC_LABELS[self.focus_metric]} leans on most  ·  {len(subset):,}",
            state.dataset, len(subset), lambda start, end: subset.iloc[start:end].to_dict("records"),
            cols.crop_col, cols.uuid_col, review_source="uncertainty",
            suggestions={str(u): str(p) for u, p in zip(subset[cols.uuid_col], subset["predicted_label"])},
            label_col=cols.label_col, outcome_borders=True))
