"""Several experiments compared crop by crop: what they share, where they part.

core/comparison.py answers "what did the candidate break and fix?" for two
experiments. With three or more, the question becomes which crops every
model gets right, which every model gets wrong -- the hard crops, and among
them the suspicious labels -- and what each model gets right (or wrong) on
its own. The unit of the answer is the *pattern* of one crop: for each
experiment, in order, right or wrong. Counting crops per pattern is what an
UpSet plot draws; a Venn diagram stops being readable past three sets.

Like the two-experiment comparison, everything is computed on the crops
every experiment covers (the intersection of their uuids), reported as
such, and judged through AppState.merged() -- so a reviewed-labels overlay
or a decision rule applies here exactly as everywhere else.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MIN_EXPERIMENTS = 2
# Past this, the patterns (2^N of them) and the dot matrix stop being
# readable; the user picks which experiments to compare.
MAX_EXPERIMENTS = 8

# Columns of the joined frame. The experiments' own columns are keyed by
# position (x0, x1, ...), never by name: an experiment's name could collide
# with a dataset column or with these.
COL_TRUE = "true_label"
COL_PATTERN = "pattern"          # "1011": one character per experiment, 1 = right
COL_N_RIGHT = "n_right"
COL_AGREE = "all_agree"           # every experiment predicts the same class
COL_MAJORITY = "majority_label"   # the plurality vote (ties: highest summed confidence)
COL_MEAN_SCORE = "mean_confidence"

# Groups of crops the summary tiles open. Keys, compared in code and stored
# in nothing but the view; their labels live in web/views/compare_many.py.
GROUP_ALL_RIGHT = "all_right"
GROUP_ALL_WRONG_SAME = "all_wrong_same"      # every model wrong, and wrong the same way
GROUP_ALL_WRONG_SPLIT = "all_wrong_split"    # every model wrong, in different ways
GROUP_MIXED = "mixed"                        # some right, some wrong
GROUPS = (GROUP_ALL_RIGHT, GROUP_MIXED, GROUP_ALL_WRONG_SAME, GROUP_ALL_WRONG_SPLIT)


def pred_col(i: int) -> str:
    return f"pred_x{i}"


def score_col(i: int) -> str:
    return f"score_x{i}"


def right_col(i: int) -> str:
    return f"right_x{i}"


@dataclass
class MultiDiff:
    """Everything the Compare tab's "Several experiments" mode shows."""
    experiments: list
    n_common: int
    n_excluded: int                      # crops of some experiment but not of all
    n_duplicates: int = 0                # rows dropped for a uuid seen twice in one experiment
    accuracy: dict = field(default_factory=dict)          # name -> accuracy on the common crops
    groups: dict = field(default_factory=dict)            # GROUPS key -> n
    # pattern, n_right, count, share -- most frequent first
    patterns: pd.DataFrame = field(default_factory=pd.DataFrame)
    # name -> crops only it gets right / only it gets wrong
    only_right: dict = field(default_factory=dict)
    only_wrong: dict = field(default_factory=dict)
    oracle_accuracy: float = float("nan")      # at least one experiment right
    majority_accuracy: float = float("nan")    # the plurality vote right
    # N x N: crops both experiments get wrong (diagonal: each one's errors)
    shared_errors: pd.DataFrame = field(default_factory=pd.DataFrame)
    # per true class: n, all_right, mixed, all_wrong, oracle -- worst first
    per_class: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Against one baseline (see against_baseline): None until asked for.
    against: dict | None = None

    def pattern_for(self, right: list) -> str:
        return "".join("1" if r else "0" for r in right)

    def only_pattern(self, index: int, right: bool) -> str:
        """The pattern of the crops experiment `index` alone gets right
        (right=True) or alone gets wrong (right=False)."""
        n = len(self.experiments)
        return "".join(("1" if right else "0") if i == index else ("0" if right else "1") for i in range(n))


def build(state, experiments: list) -> pd.DataFrame:
    """One row per crop every experiment covers: the dataset's uuid, crop
    and (possibly reviewed) label, each experiment's prediction, confidence
    and verdict, and the crop's pattern."""
    if state.dataset is None:
        raise ValueError("No dataset loaded.")
    names = list(dict.fromkeys(experiments))
    if len(names) < MIN_EXPERIMENTS:
        raise ValueError(f"Pick at least {MIN_EXPERIMENTS} experiments.")
    if len(names) > MAX_EXPERIMENTS:
        raise ValueError(f"Pick at most {MAX_EXPERIMENTS} experiments ({len(names)} picked).")
    for name in names:
        if name not in state.experiments:
            raise KeyError(f"No experiment named '{name}' is loaded.")
    cols = state.dataset.columns
    joined = None
    every: set = set()      # the uuids of any experiment: what the intersection leaves out is counted
    n_duplicates = 0
    for i, name in enumerate(names):
        # One merged frame at a time, narrowed at once: AppState.merged()
        # caches a single experiment (see comparison.build_comparison).
        merged = state.merged(name)
        if joined is None:
            part = merged[[cols.uuid_col, cols.crop_col, cols.label_col, "predicted_label", "predicted_score"]].copy()
            part = part.rename(columns={cols.label_col: COL_TRUE})
        else:
            part = merged[[cols.uuid_col, "predicted_label", "predicted_score"]].copy()
        every |= set(part[cols.uuid_col].astype(str))
        # One row per crop: a uuid repeated within an experiment would
        # otherwise multiply out in the inner joins (up to 8 of them).
        dupes = part[cols.uuid_col].duplicated()
        if dupes.any():
            n_duplicates += int(dupes.sum())
            part = part[~dupes]
        part = part.rename(columns={"predicted_label": pred_col(i), "predicted_score": score_col(i)})
        joined = part if joined is None else joined.merge(part, on=cols.uuid_col, how="inner")
    joined = joined.reset_index(drop=True)
    n = len(names)
    rights = []
    for i in range(n):
        joined[right_col(i)] = (joined[pred_col(i)] == joined[COL_TRUE]).to_numpy()
        rights.append(joined[right_col(i)].to_numpy(dtype=bool))
    right = np.column_stack(rights) if len(joined) else np.zeros((0, n), dtype=bool)
    joined[COL_N_RIGHT] = right.sum(axis=1)
    joined[COL_PATTERN] = ["".join("1" if r else "0" for r in row) for row in right]
    preds = joined[[pred_col(i) for i in range(n)]].astype(str)
    joined[COL_AGREE] = preds.nunique(axis=1).to_numpy() == 1 if len(joined) else []
    joined[COL_MEAN_SCORE] = joined[[score_col(i) for i in range(n)]].astype(float).mean(axis=1)
    joined[COL_MAJORITY] = _plurality(joined, n)
    joined.attrs["n_every"] = len(every)
    joined.attrs["n_duplicates"] = n_duplicates
    return joined


def _plurality(joined: pd.DataFrame, n: int) -> list:
    """The class most experiments predict; a tie goes to the class whose
    voters are the most confident in total."""
    out = []
    preds = joined[[pred_col(i) for i in range(n)]].to_numpy()
    scores = joined[[score_col(i) for i in range(n)]].astype(float).fillna(0.0).to_numpy()
    for p_row, s_row in zip(preds, scores):
        votes: dict = {}
        for p, s in zip(p_row, s_row):
            count, total = votes.get(p, (0, 0.0))
            votes[p] = (count + 1, total + s)
        out.append(max(votes.items(), key=lambda kv: kv[1])[0] if votes else None)
    return out


def compare(state, experiments: list, joined: pd.DataFrame | None = None) -> MultiDiff:
    names = list(dict.fromkeys(experiments))
    if joined is None:
        joined = build(state, names)
    cols = state.dataset.columns
    n_exp = len(names)
    n = len(joined)
    if "n_every" in joined.attrs:
        n_every = joined.attrs["n_every"]
    else:
        n_every = len(set().union(*(set(state.merged(name)[cols.uuid_col].astype(str)) for name in names)))
    n_excluded = max(0, n_every - n)

    def share(count) -> float:
        return count / n if n else float("nan")

    accuracy = {name: share(int(joined[right_col(i)].sum())) for i, name in enumerate(names)}
    all_right = joined[COL_N_RIGHT] == n_exp
    all_wrong = joined[COL_N_RIGHT] == 0
    groups = {
        GROUP_ALL_RIGHT: int(all_right.sum()),
        GROUP_MIXED: int((~all_right & ~all_wrong).sum()),
        GROUP_ALL_WRONG_SAME: int((all_wrong & joined[COL_AGREE]).sum()),
        GROUP_ALL_WRONG_SPLIT: int((all_wrong & ~joined[COL_AGREE]).sum()),
    }
    counts = joined[COL_PATTERN].value_counts()
    patterns = pd.DataFrame({"pattern": counts.index.astype(str), "count": counts.to_numpy(dtype=int)})
    patterns["n_right"] = patterns["pattern"].str.count("1")
    patterns["share"] = patterns["count"] / n if n else np.nan
    patterns = patterns.sort_values(["count", "pattern"], ascending=[False, False]).reset_index(drop=True)

    diff = MultiDiff(experiments=names, n_common=n, n_excluded=n_excluded, accuracy=accuracy, groups=groups,
                     patterns=patterns, n_duplicates=int(joined.attrs.get("n_duplicates", 0)))
    by_pattern = dict(zip(patterns["pattern"], patterns["count"]))
    for i, name in enumerate(names):
        diff.only_right[name] = int(by_pattern.get(diff.only_pattern(i, True), 0))
        diff.only_wrong[name] = int(by_pattern.get(diff.only_pattern(i, False), 0))
    diff.oracle_accuracy = share(int((joined[COL_N_RIGHT] > 0).sum()))
    diff.majority_accuracy = share(int((joined[COL_MAJORITY] == joined[COL_TRUE]).sum()))

    wrong = ~joined[[right_col(i) for i in range(n_exp)]].to_numpy(dtype=bool) if n else np.zeros((0, n_exp), bool)
    both = wrong.T.astype(int) @ wrong.astype(int)
    diff.shared_errors = pd.DataFrame(both, index=names, columns=names)

    if n:
        frame = pd.DataFrame({"label": joined[COL_TRUE].astype(str), "all_right": all_right,
                              "all_wrong": all_wrong, "any_right": joined[COL_N_RIGHT] > 0})
        per = frame.groupby("label").agg(n=("all_right", "size"), all_right=("all_right", "sum"),
                                         all_wrong=("all_wrong", "sum"), any_right=("any_right", "sum"))
        per["mixed"] = per["n"] - per["all_right"] - per["all_wrong"]
        per["oracle"] = per["any_right"] / per["n"]
        per["all_wrong_share"] = per["all_wrong"] / per["n"]
        per = per.drop(columns="any_right").astype({"n": int, "all_right": int, "all_wrong": int, "mixed": int})
        diff.per_class = (per.reset_index().sort_values(["all_wrong_share", "n"], ascending=[False, False])
                          .reset_index(drop=True))
    return diff


def against_baseline(joined: pd.DataFrame, experiments: list, baseline: str, resamples: int = 200,
                     clusters=None, seed: int = 0) -> dict:
    """Every other experiment against `baseline`, all of them scored on the
    same resampled crops each time (uncertainty.multi_paired_bootstrap):
    for each candidate and metric the change with its 95% interval and the
    share of resamples where it is not better; and for every experiment,
    baseline included, the share of resamples where it has the best macro
    F1 -- how settled the ranking is."""
    from lookin.core import uncertainty as un

    if baseline not in experiments:
        raise ValueError(f"The baseline {baseline!r} is not among the compared experiments.")
    b = experiments.index(baseline)
    labels = sorted(set(joined[COL_TRUE].dropna().astype(str))
                    | {str(v) for i in range(len(experiments)) for v in joined[pred_col(i)].dropna()})
    t = joined[COL_TRUE].astype(str).to_numpy()
    # Keyed by position, not name: an experiment may well be called "baseline".
    cands = {f"x{i}": joined[pred_col(i)].astype(str).to_numpy() for i in range(len(experiments)) if i != b}
    raw = un.multi_paired_bootstrap(t, joined[pred_col(b)].astype(str).to_numpy(), cands, labels,
                                    resamples=resamples, seed=seed, clusters=clusters)
    name_of = {f"x{i}": n for i, n in enumerate(experiments)}
    name_of["baseline"] = baseline
    return {"baseline": baseline, "resamples": raw["resamples"], "best_metric": raw["best_metric"],
            "candidates": {name_of[k]: v for k, v in raw["candidates"].items()},
            "best_share": {name_of[k]: v for k, v in raw["best_share"].items()}}


def rows_for_group(joined: pd.DataFrame, group: str) -> pd.DataFrame:
    n_exp = sum(1 for c in joined.columns if c.startswith("right_x"))
    if group == GROUP_ALL_RIGHT:
        mask = joined[COL_N_RIGHT] == n_exp
    elif group == GROUP_MIXED:
        mask = (joined[COL_N_RIGHT] > 0) & (joined[COL_N_RIGHT] < n_exp)
    elif group == GROUP_ALL_WRONG_SAME:
        mask = (joined[COL_N_RIGHT] == 0) & joined[COL_AGREE]
    elif group == GROUP_ALL_WRONG_SPLIT:
        mask = (joined[COL_N_RIGHT] == 0) & ~joined[COL_AGREE]
    else:
        raise ValueError(f"Unknown group {group!r}: one of {', '.join(GROUPS)}.")
    return _most_confident_first(joined[mask])


def rows_for_pattern(joined: pd.DataFrame, pattern: str) -> pd.DataFrame:
    return _most_confident_first(joined[joined[COL_PATTERN] == pattern])


def rows_shared_errors(joined: pd.DataFrame, i: int, j: int) -> pd.DataFrame:
    """The crops experiments i and j both get wrong (i == j: i's errors)."""
    return _most_confident_first(joined[~joined[right_col(i)] & ~joined[right_col(j)]])


def _most_confident_first(subset: pd.DataFrame) -> pd.DataFrame:
    """A crop every model is sure about comes first: a confident shared
    mistake is the likeliest labelling error."""
    if len(subset):
        subset = subset.sort_values(COL_MEAN_SCORE, ascending=False)
    return subset.reset_index(drop=True)
