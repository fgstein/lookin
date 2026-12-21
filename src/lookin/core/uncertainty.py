"""How much a metric would move on another draw of the evaluation rows, and
where that noise comes from.

A metric measured on N crops is an estimate: another set of N crops from the
same distribution would give another number. How far it would move is what
says whether 0.874 versus 0.869 is a difference or a coin toss.

The bootstrap (Efron 1979) answers it without a formula per metric: draw N
rows *with replacement* from the N evaluated ones, compute the metric, repeat
a few hundred times; the spread of those values estimates the sampling
spread, and their 2.5th and 97.5th percentiles are a 95% interval (the
percentile interval; Efron & Tibshirani 1993). It applies to any metric --
macro F1, MCC, AP -- where a closed form (Wilson for a proportion, DeLong for
an AUC) exists only for some.

It assumes the rows are independent. Crops of one image, one sequence or
one site are not: they succeed and fail together, and resampling them one by
one makes the interval too narrow. Naming such a column resamples whole
groups instead -- the cluster (block) bootstrap (Davison & Hinkley 1997,
ch. 3.8) -- and the ratio of the two variances, the design effect, says how
much the independence assumption was overstating the precision.

What this does not measure: the spread from training again (another seed,
another data order). On a test set of a few thousand crops the sampling
spread is often the larger of the two (Bouthillier et al. 2021), but only
repeated runs measure the other one; experiments of one experiment group
are read as such replicates (replicate_spread).

Where the noise comes from
--------------------------
* classes: macro F1 is a mean of per-class F1s, so its variance is the sum
  of each class's covariance with it -- class_shares splits it exactly,
  and rare classes, whose F1 rests on a handful of crops, dominate;
* crops: the leave-one-out change of the metric (the jackknife influence,
  Quenouille 1949; Efron & Stein 1981) is computed exactly from the counts
  for every crop: the crops whose single answer moves macro F1 the most --
  the errors and successes of the smallest classes -- are the ones whose
  label or prediction is worth checking first;
* metadata: resampling the rows of one value of a column while every other
  row stays put isolates that value's part of the variance
  (column_shares) -- a sensor whose few crops carry half the variance.

Everything resamples integer codes with weighted bincounts: the
prediction-based metrics cost a few passes over the rows per resample. The
ranking metrics (AP, ROC-AUC) sort every score column on every resample and
are only computed when asked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from lookin.core.metrics import ovr_ranking

# Metrics that come from the predictions alone. Keys are ExperimentMetrics
# attribute names (and MCP arguments): never renamed.
M_ACCURACY = "accuracy"
M_BALANCED_ACCURACY = "balanced_accuracy"
M_MACRO_F1 = "macro_f1"
M_WEIGHTED_F1 = "weighted_f1"
M_MCC = "mcc"
COUNT_METRICS = (M_ACCURACY, M_BALANCED_ACCURACY, M_MACRO_F1, M_WEIGHTED_F1, M_MCC)
# ...and the ones that need the scores (and a sort per class per resample).
M_MACRO_AP = "macro_avg_precision"
M_MACRO_ROC_AUC = "macro_roc_auc"
RANKING_METRICS = (M_MACRO_AP, M_MACRO_ROC_AUC)
ALL_METRICS = COUNT_METRICS + RANKING_METRICS
# The metrics whose variance can be split by class and by crop.
DECOMPOSABLE = (M_ACCURACY, M_MACRO_F1, M_BALANCED_ACCURACY)

DEFAULT_RESAMPLES = 200
MAX_RESAMPLES = 5000
MIN_RESAMPLES = 20
DEFAULT_LEVEL = 0.95
DEFAULT_SEED = 0
# Most values of a column whose share of the variance is computed (the rest
# are listed as not measured): each costs one bootstrap of its own.
MAX_COLUMN_VALUES = 40


def _codes(values, index: dict) -> np.ndarray:
    series = pd.Series(values, dtype=object)
    out = series.map(index)
    missing = out.isna() & series.notna()
    if missing.any():
        by_text = {str(k): v for k, v in index.items()}
        out[missing] = series[missing].astype(str).map(by_text)
    return out.fillna(-1).to_numpy(np.int64)


@dataclass
class Problem:
    """One experiment's evaluated rows as integer codes."""
    labels: list            # every class that is a true or a predicted label
    t: np.ndarray           # (n,) true class code
    p: np.ndarray           # (n,) predicted class code, -1 for none
    # (k,) whether a class counts in the per-class means: the experiment
    # scores it (compute_metrics leaves a true label with no score column
    # out of macro F1, and counts it in accuracy and MCC).
    scored: Optional[np.ndarray] = None
    scores: Optional[np.ndarray] = None    # (n, n_cols) for the ranking metrics
    col_of_label: Optional[np.ndarray] = None  # (k,) score column of each label, -1 for none
    uuids: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.scored is None:
            self.scored = np.ones(len(self.labels), dtype=bool)

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def k(self) -> int:
        return len(self.labels)


def prepare(merged: pd.DataFrame, label_col: str, score_cols: Optional[list] = None,
            labels_for_cols: Optional[list] = None, uuid_col: str = "", with_scores: bool = False) -> Problem:
    """The codes of AppState.merged's rows: its label and predicted_label
    columns, and (with_scores) the score matrix for the ranking metrics.
    `labels_for_cols`: the experiment's class of each score column -- the
    classes the per-class means run over, as in compute_metrics."""
    y_true = merged[label_col].to_numpy()
    y_pred = merged["predicted_label"].to_numpy()
    present = [v for v in pd.unique(pd.Series(np.concatenate([y_true, y_pred]), dtype=object)) if not pd.isna(v)]
    labels_for_cols = list(labels_for_cols or [])[: len(score_cols or labels_for_cols or [])]
    present_set = set(present) | {str(v) for v in present}
    scored_labels = [l for l in dict.fromkeys(labels_for_cols) if l in present_set or str(l) in present_set]
    if not scored_labels:
        scored_labels = list(dict.fromkeys(present))
    known = set(scored_labels) | {str(l) for l in scored_labels}
    labels = scored_labels + [v for v in dict.fromkeys(present) if v not in known and str(v) not in known]
    index = {l: i for i, l in enumerate(labels)}
    t, p = _codes(y_true, index), _codes(y_pred, index)
    scored = np.arange(len(labels)) < len(scored_labels)
    problem = Problem(labels, t, p, scored=scored,
                      uuids=merged[uuid_col].to_numpy() if uuid_col and uuid_col in merged else None)
    if score_cols and with_scores:
        problem.scores = merged[score_cols].to_numpy(dtype=np.float64)
        col = np.full(len(labels), -1, dtype=np.int64)
        for j, lab in enumerate(labels_for_cols):
            i = index.get(lab, index.get(str(lab)))
            if i is not None and col[i] < 0:
                col[i] = j
        problem.col_of_label = col
    return problem


# ---- metrics from (weighted) counts -------------------------------------------------

@dataclass
class Counts:
    tp: np.ndarray       # (k,) weighted
    true: np.ndarray     # (k,)
    pred: np.ndarray     # (k,)
    total: float
    scored: Optional[np.ndarray] = None


def counts(problem: Problem, w: Optional[np.ndarray] = None) -> Counts:
    k, t, p = problem.k, problem.t, problem.p
    w = np.ones(problem.n) if w is None else w
    has_t, has_p = t >= 0, p >= 0
    true = np.bincount(t[has_t], weights=w[has_t], minlength=k)
    pred = np.bincount(p[has_p], weights=w[has_p], minlength=k)
    hit = has_t & (t == p)
    tp = np.bincount(t[hit], weights=w[hit], minlength=k)
    return Counts(tp, true, pred, float(w.sum()), problem.scored)


def per_class_f1(c: Counts) -> np.ndarray:
    """F1 per class, NaN for a class with neither a true nor a predicted row
    (not counted in the macro mean, as compute_metrics leaves it out)."""
    scored = c.scored if c.scored is not None else np.ones(len(c.tp), dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((c.true + c.pred > 0) & scored, 2 * c.tp / (c.true + c.pred), np.nan)


def from_counts(c: Counts) -> dict:
    """The COUNT_METRICS from one set of counts -- the same definitions as
    metrics.compute_metrics (zero_division=0 over the classes present)."""
    nan = float("nan")
    if c.total <= 0:
        return {m: nan for m in COUNT_METRICS}
    f1 = per_class_f1(c)
    present = ~np.isnan(f1)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(c.true > 0, c.tp / c.true, 0.0)
    acc = float(c.tp.sum() / c.total)
    macro = float(np.nanmean(f1)) if present.any() else nan
    balanced = float(recall[present].mean()) if present.any() else nan
    weighted = (float((np.nan_to_num(f1) * c.true)[present].sum() / c.true[present].sum())
                if c.true[present].sum() > 0 else nan)
    s, correct = c.total, c.tp.sum()
    cov_ytyp = correct * s - float((c.pred * c.true).sum())
    cov_ypyp = s * s - float((c.pred ** 2).sum())
    cov_ytyt = s * s - float((c.true ** 2).sum())
    mcc = 0.0 if cov_ypyp * cov_ytyt == 0 else float(cov_ytyp / np.sqrt(cov_ytyt * cov_ypyp))
    return {M_ACCURACY: acc, M_BALANCED_ACCURACY: balanced, M_MACRO_F1: macro, M_WEIGHTED_F1: weighted,
            M_MCC: mcc}


def ranking(problem: Problem, rows: Optional[np.ndarray] = None) -> dict:
    """Macro AP and ROC-AUC (one-vs-rest, the Summary table's) over `rows`
    (indices, repeats allowed) -- or every row."""
    nan = float("nan")
    if problem.scores is None:
        return {M_MACRO_AP: nan, M_MACRO_ROC_AUC: nan}
    rows = np.arange(problem.n) if rows is None else rows
    t = problem.t[rows]
    scores = problem.scores[rows]
    positives = [None] * scores.shape[1]
    for code, col in enumerate(problem.col_of_label):
        if col < 0:
            continue
        pos = np.flatnonzero(t == code)
        if 0 < len(pos) < len(t):
            positives[col] = pos
    auc, ap, _ = ovr_ranking(scores, positives)
    with np.errstate(all="ignore"):
        return {M_MACRO_AP: float(np.nanmean(ap)) if np.isfinite(ap).any() else nan,
                M_MACRO_ROC_AUC: float(np.nanmean(auc)) if np.isfinite(auc).any() else nan}


# ---- the bootstrap -------------------------------------------------------------------

@dataclass
class Interval:
    value: float
    low: float
    high: float
    se: float

    def as_dict(self) -> dict:
        return {"value": self.value, "low": self.low, "high": self.high, "se": self.se}


@dataclass
class Bootstrap:
    """One experiment's metrics with their bootstrap intervals."""
    n_rows: int
    resamples: int
    level: float
    cluster_col: str = ""
    n_clusters: int = 0
    intervals: dict = field(default_factory=dict)     # metric -> Interval
    # The same, resampling rows one by one, when cluster_col is set: the
    # design effect is var(cluster) / var(rows).
    row_intervals: dict = field(default_factory=dict)
    # (resamples, k) per-class F1 and (resamples,) per metric: what the
    # class shares are read from.
    class_f1: Optional[np.ndarray] = field(default=None, repr=False)
    class_terms: dict = field(default_factory=dict, repr=False)
    draws: dict = field(default_factory=dict, repr=False)

    def design_effect(self, metric: str) -> float:
        a, b = self.intervals.get(metric), self.row_intervals.get(metric)
        if a is None or b is None or not b.se or b.se != b.se:
            return float("nan")
        return (a.se / b.se) ** 2


def _interval(value: float, draws: np.ndarray, level: float) -> Interval:
    finite = draws[np.isfinite(draws)]
    if len(finite) < 2:
        nan = float("nan")
        return Interval(value, nan, nan, nan)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(finite, [tail, 100 - tail])
    return Interval(value, float(low), float(high), float(finite.std(ddof=1)))


def _cluster_codes(values) -> np.ndarray:
    codes, _ = pd.factorize(pd.Series(values, dtype=object).fillna("\x00missing"), sort=False)
    return codes.astype(np.int64)


def _class_terms(problem: Problem, c: Counts, metric: str) -> np.ndarray:
    """(k,) each class's additive part of `metric` in one resample: the
    terms the metric is the sum of."""
    if metric == M_ACCURACY:
        return c.tp / c.total if c.total else np.zeros(problem.k)
    f1 = per_class_f1(c)
    present = ~np.isnan(f1)
    k_present = max(1, int(present.sum()))
    if metric == M_MACRO_F1:
        return np.where(present, np.nan_to_num(f1), 0.0) / k_present
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(c.true > 0, c.tp / c.true, 0.0)
    return np.where(present, recall, 0.0) / k_present


def bootstrap(problem: Problem, resamples: int = DEFAULT_RESAMPLES, level: float = DEFAULT_LEVEL,
              seed: int = DEFAULT_SEED, clusters=None, cluster_col: str = "", with_ranking: bool = False,
              progress=None) -> Bootstrap:
    """Percentile intervals of every COUNT_METRIC (and RANKING_METRICS when
    `with_ranking`), resampling rows -- or, given `clusters` (one value per
    row), whole groups of rows, with the row-by-row intervals kept beside
    for the design effect. `progress(done, total)` is called as it goes."""
    resamples = int(max(MIN_RESAMPLES, min(MAX_RESAMPLES, resamples)))
    n = problem.n
    out = Bootstrap(n, resamples, level, cluster_col)
    if n == 0:
        return out
    point = from_counts(counts(problem))
    if with_ranking:
        point.update(ranking(problem))
    metrics = list(COUNT_METRICS) + (list(RANKING_METRICS) if with_ranking else [])
    cluster = _cluster_codes(clusters) if clusters is not None else None
    n_clusters = int(cluster.max()) + 1 if cluster is not None and len(cluster) else 0
    out.n_clusters = n_clusters
    rng = np.random.default_rng(seed)
    passes = [("rows", None)] + ([("clusters", cluster)] if cluster is not None else [])
    total = resamples * len(passes)
    done = 0
    for kind, codes in passes:
        draws = {m: np.full(resamples, np.nan) for m in metrics}
        class_f1 = np.full((resamples, problem.k), np.nan)
        terms = {m: np.zeros((resamples, problem.k)) for m in DECOMPOSABLE}
        for r in range(resamples):
            if codes is None:
                rows = rng.integers(0, n, n)
                w = np.bincount(rows, minlength=n).astype(np.float64)
            else:
                picked = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
                w = picked[codes].astype(np.float64)
                rows = np.repeat(np.arange(n), w.astype(np.int64)) if with_ranking else None
            c = counts(problem, w)
            values = from_counts(c)
            if with_ranking:
                values.update(ranking(problem, rows))
            for m in metrics:
                draws[m][r] = values[m]
            class_f1[r] = per_class_f1(c)
            for m in DECOMPOSABLE:
                terms[m][r] = _class_terms(problem, c, m)
            done += 1
            if progress is not None and (done % 10 == 0 or done == total):
                progress(done, total)
        target = out.row_intervals if (kind == "rows" and cluster is not None) else out.intervals
        for m in metrics:
            target[m] = _interval(point[m], draws[m], level)
        if kind == passes[-1][0]:
            out.class_f1, out.class_terms, out.draws = class_f1, terms, draws
    return out


# ---- where the variance comes from --------------------------------------------------

def class_shares(problem: Problem, boot: Bootstrap, metric: str = M_MACRO_F1) -> pd.DataFrame:
    """Each class's share of `metric`'s bootstrap variance:
    cov(term_c, M) / var(M), where M = sum_c term_c -- the shares sum to 1,
    and a negative one is a class whose noise offsets the others'. With
    each class's support, F1 and the spread of its F1."""
    terms = boot.class_terms.get(metric)
    draws = boot.draws.get(metric)
    c = counts(problem)
    f1 = per_class_f1(c)
    columns = ["label", "support", "f1", "f1_se", "share"]
    if terms is None or draws is None:
        return pd.DataFrame(columns=columns)
    ok = np.isfinite(draws)
    total = terms[ok].sum(axis=1)
    var = float(total.var(ddof=1)) if ok.sum() > 1 else 0.0
    if var > 0:
        centred = total - total.mean()
        shares = ((terms[ok] - terms[ok].mean(axis=0)) * centred[:, None]).sum(axis=0) / (ok.sum() - 1) / var
    else:
        shares = np.zeros(problem.k)
    with np.errstate(all="ignore"):
        f1_se = np.nanstd(boot.class_f1, axis=0, ddof=1) if boot.class_f1 is not None else np.full(problem.k, np.nan)
    frame = pd.DataFrame({"label": problem.labels, "support": c.true.astype(np.int64), "f1": f1,
                          "f1_se": f1_se, "share": shares})
    return frame.sort_values("share", ascending=False, kind="stable").reset_index(drop=True)


def influence(problem: Problem, metric: str = M_MACRO_F1) -> np.ndarray:
    """(n,) how much each row moves `metric`: its value on every row minus
    its value without that row (the leave-one-out, jackknife influence) --
    positive for a row that holds the metric up. Exact, from the counts."""
    c = counts(problem)
    n, k = problem.n, problem.k
    t, p = problem.t, problem.p
    base = from_counts(c)[metric]
    if n <= 1:
        return np.zeros(n)
    if metric == M_ACCURACY:
        correct = (t >= 0) & (t == p)
        without = (c.tp.sum() - correct) / (n - 1)
        return base - without
    if metric not in (M_MACRO_F1, M_BALANCED_ACCURACY):
        raise ValueError(f"no exact influence for {metric!r}; one of {', '.join(DECOMPOSABLE)}")

    def score(tp, true, pred, scored):
        """Each class's term (F1 or recall), and whether it is present."""
        present = ((true + pred) > 0) & scored
        with np.errstate(invalid="ignore", divide="ignore"):
            if metric == M_MACRO_F1:
                value = np.where(present, 2 * tp / np.where(present, true + pred, 1), 0.0)
            else:
                value = np.where(true > 0, tp / np.where(true > 0, true, 1), 0.0)
        return np.where(present, value, 0.0), present

    term, present = score(c.tp, c.true, c.pred, problem.scored)
    total, k_present = term.sum(), present.sum()
    tt = np.where(t >= 0, t, 0)
    pp = np.where(p >= 0, p, 0)
    hit = (t >= 0) & (t == p)
    # The true class of the row loses one true (and one tp, one pred when hit).
    tp_t = c.tp[tt] - hit
    true_t = c.true[tt] - 1
    pred_t = c.pred[tt] - hit
    new_t, pres_t = score(tp_t, true_t, pred_t, problem.scored[tt])
    old_t, was_t = term[tt], present[tt]
    # A wrong prediction's class loses one pred.
    miss = (p >= 0) & ~hit
    new_p, pres_p = score(c.tp[pp], c.true[pp], c.pred[pp] - miss, problem.scored[pp])
    old_p, was_p = term[pp], present[pp]
    has_t = t >= 0
    new_total = total + np.where(has_t, new_t - old_t, 0.0) + np.where(miss, new_p - old_p, 0.0)
    new_k = (k_present - np.where(has_t, was_t.astype(int) - pres_t.astype(int), 0)
             - np.where(miss, was_p.astype(int) - pres_p.astype(int), 0))
    without = np.where(new_k > 0, new_total / np.maximum(new_k, 1), np.nan)
    return base - without


def column_shares(problem: Problem, values, metric: str = M_MACRO_F1, resamples: int = 100,
                  seed: int = DEFAULT_SEED, max_values: int = MAX_COLUMN_VALUES) -> pd.DataFrame:
    """Each value of a metadata column's part of the metric's sampling
    variance: the rows of that value are resampled, every other row kept
    as it is, and the variance that leaves is that value's. Shares are of
    the sum over the values measured (the parts add up to the stratified
    bootstrap variance). With the value's row count and the metric on it."""
    if metric not in COUNT_METRICS:
        raise ValueError(f"metric must be one of {', '.join(COUNT_METRICS)}; got {metric!r}.")
    series = pd.Series(values, dtype=object).fillna("(missing)").astype(str)
    order = series.value_counts().index.tolist()
    measured, skipped = order[:max_values], order[max_values:]
    rng = np.random.default_rng(seed)
    n = problem.n
    rows = []
    for value in measured:
        idx = np.flatnonzero(series.to_numpy() == value)
        sub = Problem(problem.labels, problem.t[idx], problem.p[idx], scored=problem.scored)
        draws = np.empty(resamples)
        for r in range(resamples):
            w = np.ones(n)
            w[idx] = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx))
            draws[r] = from_counts(counts(problem, w))[metric]
        rows.append({"value": value, "rows": len(idx), "metric": from_counts(counts(sub))[metric],
                     "variance": float(np.nanvar(draws, ddof=1))})
    frame = pd.DataFrame(rows, columns=["value", "rows", "metric", "variance"])
    total = frame["variance"].sum()
    frame["share"] = frame["variance"] / total if total > 0 else 0.0
    frame.attrs["not_measured"] = len(skipped)
    return frame.sort_values("share", ascending=False, kind="stable").reset_index(drop=True)


def replicate_spread(values_by_name: dict, groups) -> list:
    """For each experiment group with two or more members loaded, the
    spread of each metric across its members -- read as replicates (seeds
    of one recipe): [{group, members, metric -> {mean, sd, min, max}}]."""
    out = []
    # .groups is a dict keyed by id: walk its values, its keys are only ids.
    for group in (getattr(groups, "groups", {}) or {}).values():
        members = [n for n in values_by_name if getattr(groups.group_of(n), "id", None) == group.id]
        if len(members) < 2:
            continue
        item = {"group": group.name, "members": members, "metrics": {}}
        for m in COUNT_METRICS + RANKING_METRICS:
            vals = np.array([values_by_name[n].get(m, np.nan) for n in members], dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals) >= 2:
                item["metrics"][m] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)),
                                      "min": float(vals.min()), "max": float(vals.max())}
        out.append(item)
    return out


# ---- two experiments on the same rows ------------------------------------------------

def mcnemar_p(fixes: int, regressions: int) -> float:
    """Two-sided exact McNemar test (a binomial test on the discordant
    pairs): the chance of a split at least this uneven if the two models
    erred equally often."""
    from math import comb

    n = int(fixes) + int(regressions)
    if n == 0:
        return 1.0
    k = min(int(fixes), int(regressions))
    tail = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return float(min(1.0, 2 * tail))


def paired_bootstrap(t: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, labels: list,
                     resamples: int = DEFAULT_RESAMPLES, level: float = DEFAULT_LEVEL,
                     seed: int = DEFAULT_SEED, clusters=None) -> dict:
    """Intervals of (candidate - baseline) for every COUNT_METRIC, both
    models scored on the *same* resampled rows each time -- the paired
    bootstrap (Koehn 2004; Berg-Kirkpatrick et al. 2012), much narrower
    than two separate intervals because what both get right or wrong
    together cancels. metric -> {value, low, high, se, p_not_positive}:
    the last is the share of resamples where the candidate is not better
    (a one-sided bootstrap p-value)."""
    return multi_paired_bootstrap(t, p_a, {"b": p_b}, labels, resamples, level, seed, clusters)["candidates"]["b"]


def multi_paired_bootstrap(t: np.ndarray, p_base: np.ndarray, p_candidates: dict, labels: list,
                           resamples: int = DEFAULT_RESAMPLES, level: float = DEFAULT_LEVEL,
                           seed: int = DEFAULT_SEED, clusters=None, best_metric: str = M_MACRO_F1) -> dict:
    """paired_bootstrap for several candidates against one baseline, every
    model scored on the *same* resampled rows each time: the intervals of
    the candidates are then comparable with each other, which separate
    bootstraps (each with its own draws) are not. Returns {"candidates":
    {name: {metric: {...}}} as paired_bootstrap, "best_share": {"baseline"
    and each name: share of resamples where it has the highest
    `best_metric` (ties shared)}, "resamples"}."""
    index = {l: i for i, l in enumerate(labels)}
    base = Problem(list(labels), _codes(t, index), _codes(p_base, index))
    cands = {name: Problem(list(labels), base.t, _codes(p, index)) for name, p in p_candidates.items()}
    n = base.n
    resamples = int(max(MIN_RESAMPLES, min(MAX_RESAMPLES, resamples)))
    point_base = from_counts(counts(base))
    points = {name: from_counts(counts(c)) for name, c in cands.items()}
    rng = np.random.default_rng(seed)
    cluster = _cluster_codes(clusters) if clusters is not None else None
    n_clusters = int(cluster.max()) + 1 if cluster is not None and len(cluster) else 0
    draws = {name: {m: np.full(resamples, np.nan) for m in COUNT_METRICS} for name in cands}
    wins = {key: 0.0 for key in ["baseline", *cands]}
    for r in range(resamples):
        if n == 0:
            break
        if cluster is None:
            w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        else:
            w = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)[cluster].astype(np.float64)
        vb = from_counts(counts(base, w))
        scores = {"baseline": vb[best_metric]}
        for name, c in cands.items():
            vc = from_counts(counts(c, w))
            scores[name] = vc[best_metric]
            for m in COUNT_METRICS:
                draws[name][m][r] = vc[m] - vb[m]
        finite = {k: v for k, v in scores.items() if v == v}
        if finite:
            top = max(finite.values())
            winners = [k for k, v in finite.items() if v == top]
            for k in winners:
                wins[k] += 1.0 / len(winners)
    out = {}
    for name in cands:
        out[name] = {}
        for m in COUNT_METRICS:
            iv = _interval(points[name][m] - point_base[m], draws[name][m], level)
            finite = draws[name][m][np.isfinite(draws[name][m])]
            out[name][m] = {**iv.as_dict(), "baseline": point_base[m], "candidate": points[name][m],
                            "p_not_positive": float((finite <= 0).mean()) if len(finite) else float("nan")}
    done = resamples if n else 0
    return {"candidates": out, "best_share": {k: (v / done if done else float("nan")) for k, v in wins.items()},
            "best_metric": best_metric, "resamples": done}
