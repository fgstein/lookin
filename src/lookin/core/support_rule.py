"""Support-based scores: an experiment's class scores recomputed from its
embeddings and a labelled *support* set, as the starting point of a
decision rule.

The network decides with its own head -- typically the cosine of an
embedding with each class's prototype. A support-based rule decides
instead from labelled examples the user points at: the rows of the dataset
CSV whose split column holds given values (the training rows, by default),
read with their embeddings from the experiment's sidecar. Four rules
(METHODS; their keys are a format, stored in workspaces and accepted by
the MCP tools -- never reworded):

* METHOD_KNN, k nearest neighbours: the k support rows most similar to a
  row (cosine) vote for their class, each with weight
  ``exp((s_j - s_1) / tau)``; with ``balanced`` each class's vote is
  divided by its number of support rows, so a large class does not win by
  being everywhere.
* METHOD_KNN_MODEL, the model and its neighbours: ``alpha * p_model +
  (1 - alpha) * p_knn``, ``p_model`` the experiment's own scores as a
  probability (softmax of logits, or the probabilities as read).
* METHOD_CLASS_MEAN, nearest class mean: ``softmax(cos(x, mu_c) / tau)``,
  ``mu_c`` the normalised mean of the class's support rows.
* METHOD_SUBCENTERS, nearest sub-centre: per class, ``centers`` k-means
  centres of its support rows; a class scores the cosine of its closest
  centre, ``softmax(max_k cos(x, v_ck) / tau)``.

Every rule ends with probabilities mixed with a little of the uniform
distribution, ``(1 - SMOOTHING) p + SMOOTHING / C``, so every score is
positive: the log-scores the bias of core/decision_rule.py is added to stay
finite, and a class no neighbour voted for can still be reached by a bias.

Which rows may be support
-------------------------
A row is never its own support: a row that is both queried and in the
support is scored without itself (leave-one-out) -- exactly for k-NN and
the class mean, not for the k-means sub-centres, which are fitted with it
(SUBCENTERS_NOT_LOO). So the support may share rows with the tuning rows
(support "train,val" tuned on "val" is a leave-one-out cross-validation),
but never with the evaluated rows: their labels would vote for each other,
and check_support() refuses it.

Neighbour search is exact (blocked matrix products, argpartition), and the
MAX_K nearest neighbours of each row are cached per experiment
(Experiment.support_cache) so changing k, tau, alpha or balanced is
instant. A row with no embedding gets no score (NaN): a rule is refused
when one of the evaluated or tuning rows has none -- never guessed.

tune() picks k, tau, balanced and alpha by grid search on the tuning rows
(the decision_rule objective; ties broken by the log-loss, which is all
that tells two temperatures of a class-mean rule apart). compare_methods()
does it for every rule and scores each on the evaluated rows, beside the
model's own scores; compactness() is the diagnostic of a support the
network collapsed onto its class centres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

# The rules -- keys, compared in code and stored in workspaces.
METHOD_KNN = "knn"
METHOD_KNN_MODEL = "knn_model"
METHOD_CLASS_MEAN = "class_mean"
METHOD_SUBCENTERS = "subcenters"
METHODS = (
    (METHOD_KNN, "k nearest neighbours"),
    (METHOD_KNN_MODEL, "Model + k nearest neighbours"),
    (METHOD_CLASS_MEAN, "Nearest class mean"),
    (METHOD_SUBCENTERS, "Nearest sub-centre (k-means)"),
)
METHOD_KEYS = tuple(k for k, _ in METHODS)
# The rules that read neighbours (the others read class centres).
NEIGHBOUR_METHODS = (METHOD_KNN, METHOD_KNN_MODEL)
# The k-means sub-centres are fitted with every support row: a support row
# that is also a tuning row helps its own centre.
SUBCENTERS_NOT_LOO = True

# The row the comparison table gives the experiment's own scores.
MODEL_ROW = "model"

DEFAULT_SUPPORT_VALUE = "train"
DEFAULT_K = 10
DEFAULT_TAU = 0.05
DEFAULT_ALPHA = 0.5
DEFAULT_CENTERS = 3
MAX_K = 100
MAX_CENTERS = 16
SMOOTHING = 1e-3

# tune()'s grid.
K_GRID = (1, 5, 10, 20, 50, 100)
TAU_GRID = (0.02, 0.05, 0.1, 0.2, 1.0)
# A centre rule's temperature changes no argmax, only the probabilities: a
# wider grid, chosen on the log-loss.
CENTER_TAU_GRID = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)
ALPHA_GRID = (0.25, 0.5, 0.75)
BALANCED_GRID = (False, True)

# Row blocks: query rows per matrix product, and score cells per block when
# votes are summed (rows x classes).
QUERY_BLOCK = 1024
CELLS_BLOCK = 4_000_000
# compactness(): a support whose rows sit this much closer to their class
# mean than the evaluated rows do has been pulled onto it by training.
COLLAPSE_GAP = 0.05
# Two objectives closer than this are a tie (then the log-loss decides).
TIE = 1e-12


def _log(msg: str) -> None:
    print(f"[lookin] {msg}", flush=True)


# ---- settings ------------------------------------------------------------------
# A rule's settings, as stored (decision_rule record "support", and a
# workspace method's "support"). Keys are a format: never renamed.

SETTING_KEYS = ("method", "split_column", "split_values", "k", "tau", "alpha", "balanced", "centers")


def default_settings(method: str = METHOD_KNN) -> dict:
    return {"method": method, "split_column": "", "split_values": [DEFAULT_SUPPORT_VALUE], "k": DEFAULT_K,
            "tau": DEFAULT_TAU, "alpha": DEFAULT_ALPHA, "balanced": False, "centers": DEFAULT_CENTERS}


def split_values(text) -> list:
    """'train, val' -> ['train', 'val']: the support split values, typed as
    one comma-separated field."""
    if isinstance(text, (list, tuple)):
        items = [str(v) for v in text]
    else:
        items = str(text or "").split(",")
    out = []
    for item in (v.strip() for v in items):
        if item and item not in out:
            out.append(item)
    return out


def normalize_settings(raw) -> Optional[dict]:
    """Settings read from a file, a view or a tool argument, every key
    present and of the right type; None when `raw` names no rule. Values
    out of range are clipped, malformed ones take the default's. Extra
    keys a record carries (embeddings_path, n_support, tune) are kept when
    well-formed."""
    if not isinstance(raw, dict) or raw.get("method") not in METHOD_KEYS:
        return None
    out = default_settings(raw["method"])
    if isinstance(raw.get("split_column"), str):
        out["split_column"] = raw["split_column"].strip()
    values = split_values(raw.get("split_values", raw.get("split_value", "")))
    out["split_values"] = values or [DEFAULT_SUPPORT_VALUE]

    def number(key, cast, low, high):
        try:
            value = cast(raw[key])
        except (KeyError, TypeError, ValueError):
            return
        if value == value and np.isfinite(value):
            out[key] = cast(min(max(value, low), high))

    number("k", int, 1, MAX_K)
    number("tau", float, 1e-4, 100.0)
    number("alpha", float, 0.0, 1.0)
    number("centers", int, 1, MAX_CENTERS)
    if isinstance(raw.get("balanced"), (bool, np.bool_)):
        out["balanced"] = bool(raw["balanced"])
    if isinstance(raw.get("tune"), (bool, np.bool_)):
        out["tune"] = bool(raw["tune"])
    if isinstance(raw.get("embeddings_path"), str) and raw["embeddings_path"]:
        out["embeddings_path"] = raw["embeddings_path"]
    if isinstance(raw.get("n_support"), (int, np.integer)):
        out["n_support"] = int(raw["n_support"])
    return out


def same_rule(a, b) -> bool:
    """Whether two settings score the same way (what they were read from
    and how many rows they had aside)."""
    a, b = normalize_settings(a), normalize_settings(b)
    if a is None or b is None:
        return a is None and b is None
    return all(a[k] == b[k] for k in SETTING_KEYS)


def method_label(method: str) -> str:
    return dict(METHODS).get(method, method)


def describe(settings) -> str:
    """One line: 'k nearest neighbours (k=10, tau=0.05, balanced) of the rows
    where split is train'."""
    s = normalize_settings(settings)
    if s is None:
        return "the model's own scores"
    column = s["split_column"] or "split"
    values = " or ".join(f"'{v}'" for v in s["split_values"])
    return f"{method_label(s['method'])} ({describe_params(s)}) of the rows where '{column}' is {values}"


def describe_params(settings) -> str:
    """The parameters alone: 'k=10, tau=0.05, balanced'."""
    s = normalize_settings(settings)
    if s is None:
        return ""
    params = []
    if s["method"] in NEIGHBOUR_METHODS:
        params.append(f"k={s['k']}")
    params.append(f"tau={s['tau']:g}")
    if s["method"] == METHOD_KNN_MODEL:
        params.append(f"alpha={s['alpha']:g}")
    if s["method"] == METHOD_SUBCENTERS:
        params.append(f"{s['centers']} centres per class")
    if s["method"] in NEIGHBOUR_METHODS and s["balanced"]:
        params.append("balanced")
    return ", ".join(params)


# ---- the support set ---------------------------------------------------------------

@dataclass
class Support:
    """The labelled rows a rule reads, matched to one experiment's
    embeddings and classes."""
    split_column: str
    split_values: list
    labels: list                 # the experiment's class of each score column
    uuids: np.ndarray            # (m,) str
    rows: np.ndarray             # (m,) row of each in the experiment's embeddings
    y: np.ndarray                # (m,) score column of each one's class
    counts: np.ndarray           # (C,) support rows per class
    n_split_rows: int            # rows of those splits in the dataset
    n_without_embedding: int
    n_unknown_label: int         # labelled with a class that has no score column
    n_excluded: int              # dropped by the review overlay (excluded)
    warnings: list = field(default_factory=list)
    _vectors: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    def key(self) -> tuple:
        return (self.split_column, tuple(self.split_values), hash(self.rows.tobytes()), len(self.rows))

    def vectors(self, embeddings: np.ndarray) -> np.ndarray:
        if self._vectors is None:
            self._vectors = np.ascontiguousarray(embeddings[self.rows], dtype=np.float32)
        return self._vectors

    def absent_classes(self) -> list:
        return [str(l) for l, n in zip(self.labels, self.counts) if n == 0]


def _cache(experiment) -> dict:
    cache = getattr(experiment, "support_cache", None)
    stamp = id(experiment.embeddings)
    if cache is None or cache.get("_embeddings") != stamp:
        cache = {"_embeddings": stamp}
        experiment.support_cache = cache
    return cache


def embedding_row_index(experiment) -> dict:
    cache = _cache(experiment)
    if "index" not in cache:
        cache["index"] = {str(u): i for i, u in enumerate(experiment.embeddings_uuids)}
    return cache["index"]


def ensure_embeddings(state, experiment_name: str, settings: Optional[dict] = None) -> None:
    """The experiment's embeddings, loaded from the path a stored rule names
    when none are attached yet -- a workspace restores its rules before its
    sidecars. Raises ValueError, in words for the user, when there are
    none."""
    experiment = state.experiments[experiment_name]
    if experiment.has_embeddings():
        return
    path = (settings or {}).get("embeddings_path") or ""
    if path and Path(path).is_file():
        experiment.load_embeddings(path)
        return
    raise ValueError(f"experiment {experiment_name!r} has no embeddings: a support-based rule reads them. Attach "
                     f"its embeddings .npz in the Sources tab first.")


def _split_rows(state, column: str, values: list) -> tuple:
    """(uuid, label) rows of the dataset CSV whose `column` is one of
    `values`, through the review overlay when it is on; and (rows read,
    rows the overlay excluded)."""
    from lookin.core.data_manager import read_dataset_split
    from lookin.core.review import STATUS_EXCLUDE

    cols = state.dataset.columns
    stamp = (str(state.dataset.csv_path), column, tuple(values), state._review_stamp())
    cache = getattr(state, "_support_split_cache", None)
    if cache is not None and cache[0] == stamp:
        return cache[1]
    frames = [read_dataset_split(state.dataset, column, v) for v in values]
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[cols.uuid_col, cols.label_col])
    rows = rows.drop_duplicates(subset=[cols.uuid_col]).reset_index(drop=True)
    n_read = len(rows)
    uuids = rows[cols.uuid_col].astype(str).to_numpy()
    labels = rows[cols.label_col].to_numpy(dtype=object)
    n_excluded = 0
    if state.use_reviewed_labels and state.review is not None and state.review.versions:
        labels, statuses = state.review.overlay(uuids, labels, state.overlay_version_id())
        keep = np.asarray(statuses) != STATUS_EXCLUDE
        n_excluded = int((~keep).sum())
        uuids, labels = uuids[keep], np.asarray(labels, dtype=object)[keep]
    labelled = pd.notna(pd.Series(labels, dtype=object)).to_numpy()
    out = ((uuids[labelled], np.asarray(labels, dtype=object)[labelled]), n_read, n_excluded)
    state._support_split_cache = (stamp, out)
    return out


def build_support(state, experiment_name: str, settings: dict) -> Support:
    """The support rows of `settings`, matched to the experiment's
    embeddings and classes. Raises ValueError, in words for the user, when
    nothing usable is left."""
    settings = normalize_settings(settings)
    if settings is None:
        raise ValueError(f"no support rule: the method must be one of {', '.join(METHOD_KEYS)}")
    if state.dataset is None:
        raise ValueError("The workspace has no dataset loaded.")
    ensure_embeddings(state, experiment_name, settings)
    experiment = state.experiments[experiment_name]
    column = settings["split_column"] or _default_split_column(state)
    values = settings["split_values"]
    (uuids, raw_labels), n_read, n_excluded = _split_rows(state, column, values)
    where = f"'{column}' is " + " or ".join(f"'{v}'" for v in values)
    if not n_read:
        raise ValueError(f"The dataset has no row where {where}: no support to read.")
    labels = [str(l) for l in experiment.class_labels[: len(experiment.score_cols)]]
    column_of = {l: j for j, l in enumerate(labels)}
    y = np.fromiter((column_of.get(str(l), -1) for l in raw_labels), dtype=np.int64, count=len(raw_labels))
    index = embedding_row_index(experiment)
    rows = np.fromiter((index.get(u, -1) for u in uuids), dtype=np.int64, count=len(uuids))
    n_unknown = int(((y < 0) & (rows >= 0)).sum())
    n_without = int((rows < 0).sum())
    keep = (y >= 0) & (rows >= 0)
    if not keep.any():
        raise ValueError(
            f"None of the {n_read:,} rows where {where} can be support: "
            + ("none has an embedding in the experiment's sidecar -- extract the embeddings of those rows too."
               if n_without == len(uuids) else "their labels match no score column of the experiment."))
    warnings = []
    if n_without:
        warnings.append(f"{n_without:,} of the {n_read:,} support rows (where {where}) have no embedding in the "
                        f"sidecar and are left out.")
    if n_unknown:
        warnings.append(f"{n_unknown:,} support row(s) carry a label that has no score column and are left out.")
    counts = np.bincount(y[keep], minlength=len(labels))
    absent = [l for l, n in zip(labels, counts) if n == 0]
    if absent:
        warnings.append(f"{len(absent)} class(es) have no support row, so no neighbour ever votes for them: "
                        f"{', '.join(absent[:8])}{'...' if len(absent) > 8 else ''}.")
    return Support(column, list(values), labels, uuids[keep], rows[keep], y[keep], counts, n_read, n_without,
                   n_unknown, n_excluded, warnings)


def _default_split_column(state) -> str:
    from lookin.core.decision_rule import DEFAULT_SPLIT_COLUMN

    row_filter = state.dataset.row_filter if state.dataset is not None else None
    return row_filter[0] if row_filter and row_filter[0] else DEFAULT_SPLIT_COLUMN


def check_support(support: Support, evaluated_uuids) -> None:
    """Refuse a support that shares rows with the evaluated rows: their
    labels would vote for each other."""
    shared = len(set(support.uuids.tolist()) & set(pd.Series(evaluated_uuids, dtype=object).astype(str)))
    if shared:
        raise ValueError(
            f"{shared:,} support row(s) are also evaluated rows. Their labels would be read to score each other, "
            f"so every metric would be optimistic. Make the support split and the evaluated rows disjoint "
            f"(e.g. support '{support.split_values[0]}' while the Sources tab loads another split).")


# ---- neighbours ---------------------------------------------------------------------

@dataclass
class Neighbours:
    """The MAX_K nearest support rows of some query rows: positions in the
    support (-1 where fewer exist) and cosine similarities (-inf there),
    nearest first."""
    idx: np.ndarray    # (n, K) int32
    sim: np.ndarray    # (n, K) float32


def _search(embeddings, query_rows, support: Support, k: int, progress=None) -> Neighbours:
    vectors = support.vectors(embeddings)
    position = np.full(len(embeddings), -1, dtype=np.int64)
    position[support.rows] = np.arange(support.n_rows)
    n = len(query_rows)
    k_eff = min(k, support.n_rows)
    idx = np.full((n, k), -1, dtype=np.int32)
    sim = np.full((n, k), -np.inf, dtype=np.float32)
    for start in range(0, n, QUERY_BLOCK):
        if progress is not None:
            progress(start, n)
        block_rows = query_rows[start:start + QUERY_BLOCK]
        s = embeddings[block_rows] @ vectors.T
        own = position[block_rows]
        mine = np.flatnonzero(own >= 0)
        s[mine, own[mine]] = -np.inf          # never its own neighbour
        if k_eff < support.n_rows:
            top = np.argpartition(-s, k_eff - 1, axis=1)[:, :k_eff]
        else:
            top = np.broadcast_to(np.arange(support.n_rows), (len(s), support.n_rows))
        top_sim = np.take_along_axis(s, top, axis=1)
        order = np.argsort(-top_sim, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        top_sim = np.take_along_axis(top_sim, order, axis=1)
        top = np.where(np.isfinite(top_sim), top, -1)
        idx[start:start + len(s), :k_eff] = top
        sim[start:start + len(s), :k_eff] = top_sim
    return Neighbours(idx, sim)


def neighbours(experiment, support: Support, query_rows: np.ndarray, progress=None) -> Neighbours:
    """The MAX_K nearest support rows of each of `query_rows` (rows of the
    experiment's embeddings), from the experiment's cache where already
    searched."""
    cache = _cache(experiment).setdefault(("neighbours", support.key()), {})
    done = cache.get("rows", np.zeros(0, dtype=np.int64))
    wanted = np.unique(query_rows)
    missing = np.setdiff1d(wanted, done, assume_unique=True)
    if len(missing):
        found = _search(experiment.embeddings, missing, support, MAX_K, progress)
        rows = np.concatenate([done, missing])
        order = np.argsort(rows, kind="stable")
        cache["rows"] = rows[order]
        cache["idx"] = np.concatenate([cache.get("idx", np.zeros((0, MAX_K), np.int32)), found.idx])[order]
        cache["sim"] = np.concatenate([cache.get("sim", np.zeros((0, MAX_K), np.float32)), found.sim])[order]
    at = np.searchsorted(cache["rows"], query_rows)
    return Neighbours(cache["idx"][at], cache["sim"][at])


# ---- scores --------------------------------------------------------------------------

def _smooth(p: np.ndarray) -> np.ndarray:
    c = p.shape[1]
    return ((1.0 - SMOOTHING) * p + SMOOTHING / c).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    finite = np.isfinite(logits)
    top = np.where(finite, logits, -np.inf).max(axis=1, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    e = np.where(finite, np.exp(np.where(finite, logits, 0.0) - top), 0.0)
    total = e.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, e / total, 1.0 / logits.shape[1])


def knn_probabilities(nb: Neighbours, support: Support, k: int, tau: float, balanced: bool) -> np.ndarray:
    """(n, C) votes of the k nearest support rows, weighted by
    exp((s_j - s_1) / tau), divided by the class's support rows when
    `balanced`, normalised; before smoothing."""
    c = len(support.labels)
    n = len(nb.idx)
    k = max(1, min(int(k), nb.idx.shape[1]))
    out = np.zeros((n, c), dtype=np.float32)
    per_class = np.where(support.counts > 0, support.counts, 1).astype(np.float64)
    step = max(1, CELLS_BLOCK // max(c, 1))
    for start in range(0, n, step):
        idx = nb.idx[start:start + step, :k]
        sim = nb.sim[start:start + step, :k].astype(np.float64)
        valid = idx >= 0
        first = np.where(valid[:, :1], sim[:, :1], 0.0)
        w = np.where(valid, np.exp((np.where(valid, sim, 0.0) - first) / tau), 0.0)
        cls = support.y[np.where(valid, idx, 0)]
        b = len(idx)
        flat = (np.arange(b)[:, None] * c + cls)[valid]
        votes = np.bincount(flat, weights=w[valid], minlength=b * c).reshape(b, c)
        if balanced:
            votes = votes / per_class
        total = votes.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start:start + b] = np.where(total > 0, votes / total, 1.0 / c)
    return out


def model_probabilities(raw_scores: np.ndarray) -> np.ndarray:
    """The experiment's own scores as probabilities: probabilities as read,
    or the softmax of logits. Raises ValueError for independent sigmoids,
    which are no distribution over the classes."""
    from lookin.core import decision_rule as dr

    space, reason = dr.score_space(raw_scores)
    if space is None:
        raise ValueError(f"the model's scores cannot be mixed with the neighbours' votes: {reason}")
    if space == dr.SPACE_LOG_PROB:
        p = np.nan_to_num(np.asarray(raw_scores, dtype=np.float64), nan=0.0).clip(0.0, None)
        total = p.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, p / total, 0.0)
    logits = np.asarray(raw_scores, dtype=np.float64)
    return _softmax(np.where(np.isnan(logits), -np.inf, logits))


def _class_sums(embeddings, support: Support) -> np.ndarray:
    sums = np.zeros((len(support.labels), embeddings.shape[1]), dtype=np.float64)
    np.add.at(sums, support.y, support.vectors(embeddings))
    return sums


def class_mean_similarity(experiment, support: Support, query_rows: np.ndarray) -> np.ndarray:
    """(n, C) cosine of each query row with each class's support mean, the
    row itself left out of its own class's mean when it is a support row
    (-inf for a class with no support row left)."""
    embeddings = experiment.embeddings
    cache = _cache(experiment)
    key = ("sums", support.key())
    if key not in cache:
        cache[key] = _class_sums(embeddings, support)
    sums = cache[key]
    norms_sq = (sums ** 2).sum(axis=1)
    position = np.full(len(embeddings), -1, dtype=np.int64)
    position[support.rows] = np.arange(support.n_rows)
    n = len(query_rows)
    out = np.empty((n, len(support.labels)), dtype=np.float32)
    for start in range(0, n, QUERY_BLOCK):
        rows = query_rows[start:start + QUERY_BLOCK]
        x = embeddings[rows].astype(np.float64)
        dots = x @ sums.T
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = np.where(norms_sq > 0, dots / np.sqrt(norms_sq), -np.inf)
        own = position[rows]
        mine = np.flatnonzero(own >= 0)
        if len(mine):
            c = support.y[own[mine]]
            d = dots[mine, c]
            xx = (x[mine] ** 2).sum(axis=1)
            left = norms_sq[c] - 2 * d + xx
            with np.errstate(invalid="ignore", divide="ignore"):
                loo = np.where(left > 1e-9, (d - xx) / np.sqrt(np.clip(left, 1e-18, None)), -np.inf)
            cos[mine, c] = loo
        out[start:start + len(rows)] = cos
    return out


def subcenter_similarity(experiment, support: Support, query_rows: np.ndarray, centers: int) -> np.ndarray:
    """(n, C) cosine of each query row with its class's closest k-means
    centre of the support (-inf for a class with no support row)."""
    from lookin.core.embedding_analysis import compute_kmeans_prototypes

    embeddings = experiment.embeddings
    cache = _cache(experiment)
    key = ("subcenters", support.key(), int(centers))
    if key not in cache:
        labels = np.array(support.labels, dtype=object)[support.y]
        cache[key] = compute_kmeans_prototypes(support.vectors(embeddings), labels, list(support.labels),
                                               int(centers)).vectors
    vectors = cache[key]                       # (C, K, D), NaN for no row
    c, k, d = vectors.shape
    flat = np.nan_to_num(vectors.reshape(c * k, d))
    valid = ~np.isnan(vectors.reshape(c * k, d)).any(axis=1)
    n = len(query_rows)
    out = np.empty((n, c), dtype=np.float32)
    for start in range(0, n, QUERY_BLOCK):
        s = embeddings[query_rows[start:start + QUERY_BLOCK]] @ flat.T
        s[:, ~valid] = -np.inf
        out[start:start + len(s)] = s.reshape(len(s), c, k).max(axis=2)
    return out


@dataclass
class Scored:
    """Support-based scores of some rows."""
    probabilities: np.ndarray    # (n, C) float32, NaN rows where no embedding
    has_embedding: np.ndarray    # (n,) bool
    support: Support


class _Query:
    """The rows a rule is scored on, with what every rule needs of them
    read once: the embeddings' rows, the neighbours, the class centres."""

    def __init__(self, experiment, support: Support, uuids, raw_scores=None, progress=None):
        self.experiment = experiment
        self.support = support
        index = embedding_row_index(experiment)
        uuids = pd.Series(uuids, dtype=object).astype(str).to_numpy()
        self.rows = np.fromiter((index.get(u, -1) for u in uuids), dtype=np.int64, count=len(uuids))
        self.has = self.rows >= 0
        self.raw_scores = None if raw_scores is None else np.asarray(raw_scores)[self.has]
        self._progress = progress
        self._nb = None
        self._model = None
        self._centers = {}

    def nb(self) -> Neighbours:
        if self._nb is None:
            step = None
            if self._progress is not None:
                step = lambda done, total: self._progress(f"Searching the nearest support rows: {done:,} of "
                                                          f"{total:,} rows...")
            self._nb = neighbours(self.experiment, self.support, self.rows[self.has], step)
        return self._nb

    def model(self) -> np.ndarray:
        if self._model is None:
            if self.raw_scores is None:
                raise ValueError("the model's scores are needed to mix them with the neighbours' votes")
            self._model = model_probabilities(self.raw_scores)
        return self._model

    def centres(self, method: str, centers: int) -> np.ndarray:
        key = (method, centers if method == METHOD_SUBCENTERS else 0)
        if key not in self._centers:
            rows = self.rows[self.has]
            self._centers[key] = (class_mean_similarity(self.experiment, self.support, rows)
                                  if method == METHOD_CLASS_MEAN
                                  else subcenter_similarity(self.experiment, self.support, rows, centers))
        return self._centers[key]

    def probabilities(self, s: dict) -> np.ndarray:
        """(rows with an embedding, C) smoothed probabilities of settings `s`."""
        method = s["method"]
        if method in NEIGHBOUR_METHODS:
            p = knn_probabilities(self.nb(), self.support, s["k"], s["tau"], s["balanced"])
            if method == METHOD_KNN_MODEL:
                p = s["alpha"] * self.model() + (1.0 - s["alpha"]) * p
        else:
            p = _softmax(self.centres(method, s["centers"]).astype(np.float64) / s["tau"])
        return _smooth(np.asarray(p))

    def full(self, s: dict) -> np.ndarray:
        out = np.full((len(self.rows), len(self.support.labels)), np.nan, dtype=np.float32)
        out[self.has] = self.probabilities(s)
        return out


def score_rows(state, experiment_name: str, settings: dict, uuids, raw_scores=None,
               support: Optional[Support] = None, progress=None) -> Scored:
    """Support-based scores of the rows `uuids` (raw_scores: their scores as
    read, aligned, needed by METHOD_KNN_MODEL). Rows with no embedding get
    NaN -- the callers refuse them where they matter."""
    s = normalize_settings(settings)
    if s is None:
        raise ValueError(f"no support rule: the method must be one of {', '.join(METHOD_KEYS)}")
    if support is None:
        support = build_support(state, experiment_name, s)
    query = _Query(state.experiments[experiment_name], support, uuids, raw_scores, progress)
    return Scored(query.full(s), query.has, support)


def _refuse_missing(has: np.ndarray, what: str) -> None:
    missing = int((~has).sum())
    if missing:
        raise ValueError(f"{missing:,} of the {len(has):,} {what} have no embedding in the experiment's sidecar: a "
                         f"support-based rule cannot score them. Extract the embeddings of every row, or evaluate "
                         f"the rows that have one.")


def frame_with_scores(frame: pd.DataFrame, score_cols: list, labels: list, label_col: str,
                      probabilities: np.ndarray) -> pd.DataFrame:
    """A copy of a merged frame with its score columns replaced and the
    derived columns (predicted label, confidence, correctness) recomputed --
    what compute_metrics reads."""
    from lookin.core.data_manager import argmax_ignoring_nan

    out = frame.copy()
    out[list(score_cols)] = probabilities
    idx, value = argmax_ignoring_nan(probabilities)
    out["predicted_label"] = [labels[i] if i >= 0 else None for i in idx]
    out["predicted_score"] = value
    out["correct"] = out["predicted_label"] == out[label_col]
    return out


def transform_frame(state, experiment_name: str, settings: dict, frame: pd.DataFrame, what: str,
                    support: Optional[Support] = None, progress=None) -> pd.DataFrame:
    """A merged frame (AppState.raw_merged / merge_rows, scores as read) as
    the support rule scores it. Raises ValueError when one of its rows has
    no embedding (`what` names the rows in the message)."""
    experiment = state.experiments[experiment_name]
    cols = state.dataset.columns
    labels = list(experiment.class_labels[: len(experiment.score_cols)])
    raw = frame[experiment.score_cols].to_numpy()
    scored = score_rows(state, experiment_name, settings, frame[cols.uuid_col], raw, support, progress)
    _refuse_missing(scored.has_embedding, what)
    return frame_with_scores(frame, experiment.score_cols, labels, cols.label_col, scored.probabilities)


def scores_for_results(state, experiment_name: str, settings: dict, raw: pd.DataFrame, progress=None) -> np.ndarray:
    """The support-based scores of every row of an experiment's results
    (`raw`: its scores as read), what AppState.apply_decision_rule puts in
    their place. Rows with no embedding get no score; refused when one of
    them is a row of the loaded dataset, or when the support shares rows
    with it."""
    experiment = state.experiments[experiment_name]
    s = normalize_settings(settings)
    support = build_support(state, experiment_name, s)
    pool = set(state.dataset.df[state.dataset.columns.uuid_col].astype(str)) if state.dataset is not None else set()
    check_support(support, list(pool))
    uuids = raw[experiment.uuid_col].astype(str).to_numpy()
    scored = score_rows(state, experiment_name, s, uuids, raw[experiment.score_cols].to_numpy(), support, progress)
    in_pool = np.fromiter((u in pool for u in uuids), dtype=bool, count=len(uuids))
    _refuse_missing(scored.has_embedding[in_pool], "rows of the loaded dataset")
    return scored.probabilities


def record_settings(settings: dict, support: Support, experiment) -> dict:
    """The settings as a decision-rule record stores them: what they read
    from, so a workspace can apply the rule again before its sidecars are
    attached."""
    out = {k: v for k, v in normalize_settings(settings).items() if k in SETTING_KEYS}
    out["split_column"] = support.split_column
    out["n_support"] = int(support.n_rows)
    if experiment.embeddings_path:
        out["embeddings_path"] = str(experiment.embeddings_path)
    return out


# ---- tuning ----------------------------------------------------------------------------

@dataclass
class Trial:
    settings: dict
    objective: float
    log_loss: float


@dataclass
class TuneResult:
    settings: dict               # the best
    objective: float
    log_loss: float
    trials: list                 # [Trial], every point of the grid
    n_rows: int


def _problem(probabilities: np.ndarray, y: np.ndarray, labels: list):
    from lookin.core import decision_rule as dr

    with np.errstate(divide="ignore"):
        logs = np.log(probabilities).astype(np.float32)
    logs[np.isnan(logs)] = -np.inf
    return dr.Problem(list(labels), dr.SPACE_LOG_PROB, logs, y,
                      np.bincount(y[y >= 0], minlength=len(labels)), {})


def _log_loss(probabilities: np.ndarray, y: np.ndarray) -> float:
    rows = np.flatnonzero(y >= 0)
    if not len(rows):
        return float("nan")
    return float(-np.mean(np.log(np.clip(probabilities[rows, y[rows]], 1e-12, None))))


def _grid(settings: dict) -> list:
    method = settings["method"]
    if method == METHOD_KNN:
        return [dict(settings, k=k, tau=t, balanced=b) for k in K_GRID for t in TAU_GRID for b in BALANCED_GRID]
    if method == METHOD_KNN_MODEL:
        return [dict(settings, k=k, tau=t, balanced=b, alpha=a)
                for k in K_GRID for t in TAU_GRID for b in BALANCED_GRID for a in ALPHA_GRID]
    return [dict(settings, tau=t) for t in CENTER_TAU_GRID]


def _labels_y(frame: pd.DataFrame, label_col: str, labels: list) -> np.ndarray:
    column_of = {str(l): j for j, l in enumerate(labels)}
    return np.fromiter((column_of.get(str(v), -1) for v in frame[label_col]), dtype=np.int64, count=len(frame))


def tune(state, experiment_name: str, settings: dict, tuning_frame: pd.DataFrame, spec,
         support: Optional[Support] = None, progress: Optional[Callable[[str], None]] = None) -> TuneResult:
    """The point of the rule's grid (_grid: k, tau, balanced, alpha -- the
    temperature alone for a centre rule) that maximises spec's objective
    (a decision_rule.TuningSpec) of the plain argmax on the tuning rows
    (`tuning_frame`, scores as read); ties go to the lower log-loss. The
    split, method and number of centres are kept as given."""
    from lookin.core import decision_rule as dr

    s = normalize_settings(settings)
    if s is None:
        raise ValueError(f"no support rule: the method must be one of {', '.join(METHOD_KEYS)}")
    experiment = state.experiments[experiment_name]
    cols = state.dataset.columns
    labels = list(experiment.class_labels[: len(experiment.score_cols)])
    if support is None:
        support = build_support(state, experiment_name, s)
    query = _Query(experiment, support, tuning_frame[cols.uuid_col], tuning_frame[experiment.score_cols].to_numpy(),
                   progress)
    _refuse_missing(query.has, "tuning rows")
    y = _labels_y(tuning_frame, cols.label_col, labels)
    trials = []
    grid = _grid(s)
    zeros = np.zeros(len(labels))
    for i, point in enumerate(grid):
        if progress is not None and i % 10 == 0:
            progress(f"Tuning {method_label(s['method'])}: setting {i + 1} of {len(grid)}...")
        p = query.probabilities(point)
        objective = dr.objective_value(_problem(p, y, labels), spec, zeros)
        trials.append(Trial(point, float(objective), _log_loss(p, y)))
    best = trials[0]
    for t in trials[1:]:
        if t.objective > best.objective + TIE or (abs(t.objective - best.objective) <= TIE
                                                   and t.log_loss < best.log_loss):
            best = t
    _log(f"support rule: {describe(best.settings)} -> {best.objective:.4f} on {len(y):,} tuning rows "
         f"({len(grid)} settings tried)")
    return TuneResult(best.settings, best.objective, best.log_loss, trials, len(y))


# ---- comparing the rules -----------------------------------------------------------------

COMPARE_METRICS = ("accuracy", "macro_f1", "balanced_accuracy")


def _quick_metrics(probabilities: np.ndarray, y: np.ndarray, labels: list) -> dict:
    from lookin.core import decision_rule as dr

    problem = _problem(probabilities, y, labels)
    zeros = np.zeros(len(labels))
    pred = dr.predict(problem.logs, zeros)
    counted = y >= 0
    return {
        "accuracy": float((pred[counted] == y[counted]).mean()) if counted.any() else float("nan"),
        "macro_f1": dr.objective_value(problem, dr.TuningSpec(objective=dr.OBJ_MACRO_F1), zeros),
        "balanced_accuracy": dr.objective_value(problem, dr.TuningSpec(objective=dr.OBJ_BALANCED_ACCURACY), zeros),
    }


def compare_methods(state, experiment_name: str, settings: dict, tuning_frame: pd.DataFrame,
                    eval_frame: pd.DataFrame, spec, tune_each: bool = True,
                    progress: Optional[Callable[[str], None]] = None) -> list:
    """Every rule on the same support -- each tuned on the tuning rows when
    `tune_each`, else read with `settings`' parameters -- and the model's
    own scores: the objective on the tuning rows and the argmax's accuracy,
    macro F1 and balanced accuracy on the evaluated rows. One dict per
    rule, the model's first (method MODEL_ROW)."""
    from lookin.core import decision_rule as dr

    base = normalize_settings(settings) or default_settings()
    experiment = state.experiments[experiment_name]
    cols = state.dataset.columns
    labels = list(experiment.class_labels[: len(experiment.score_cols)])
    support = build_support(state, experiment_name, base)
    check_support(support, eval_frame[cols.uuid_col])
    y_tune = _labels_y(tuning_frame, cols.label_col, labels)
    y_eval = _labels_y(eval_frame, cols.label_col, labels)
    raw_tune = tuning_frame[experiment.score_cols].to_numpy()
    raw_eval = eval_frame[experiment.score_cols].to_numpy()
    zeros = np.zeros(len(labels))
    rows = []
    model_tune = _smooth(model_probabilities(raw_tune))
    model_eval = _smooth(model_probabilities(raw_eval))
    rows.append({"method": MODEL_ROW, "settings": None,
                 "objective_tuning": dr.objective_value(_problem(model_tune, y_tune, labels), spec, zeros),
                 "evaluated": _quick_metrics(model_eval, y_eval, labels)})
    eval_query = _Query(experiment, support, eval_frame[cols.uuid_col], raw_eval, progress)
    _refuse_missing(eval_query.has, "evaluated rows")
    for method in METHOD_KEYS:
        point = dict(base, method=method)
        if tune_each:
            point = tune(state, experiment_name, point, tuning_frame, spec, support, progress).settings
        if progress is not None:
            progress(f"Scoring {method_label(method)} on the evaluated rows...")
        tune_query = _Query(experiment, support, tuning_frame[cols.uuid_col], raw_tune)
        _refuse_missing(tune_query.has, "tuning rows")
        objective = dr.objective_value(_problem(tune_query.probabilities(point), y_tune, labels), spec, zeros)
        rows.append({"method": method, "settings": point, "objective_tuning": float(objective),
                     "evaluated": _quick_metrics(eval_query.probabilities(point), y_eval, labels)})
    return rows


# ---- the collapse diagnostic -----------------------------------------------------------

@dataclass
class PoolCompactness:
    name: str                    # what the rows are, for the reader
    n_rows: int
    mean: float                  # mean cosine with the row's own class mean (support rows left out of it)
    median: float


def compactness(state, experiment_name: str, support: Support, pools: list) -> list:
    """How close each pool's rows sit to their own class's support mean --
    the support's own rows left out of it. `pools`: (name, merged frame)
    pairs; the support itself comes first. Training pulls its rows onto
    their class centres: a support much tighter than the evaluated rows is
    one a k-NN vote reads as little more than the class mean."""
    experiment = state.experiments[experiment_name]
    cols = state.dataset.columns
    out = []
    targets = [("Support rows", support.rows, support.y)]
    index = embedding_row_index(experiment)
    for name, frame in pools:
        uuids = frame[cols.uuid_col].astype(str).to_numpy()
        rows = np.fromiter((index.get(u, -1) for u in uuids), dtype=np.int64, count=len(uuids))
        y = _labels_y(frame, cols.label_col, support.labels)
        keep = (rows >= 0) & (y >= 0)
        targets.append((name, rows[keep], y[keep]))
    for name, rows, y in targets:
        if not len(rows):
            out.append(PoolCompactness(name, 0, float("nan"), float("nan")))
            continue
        cos = class_mean_similarity(experiment, support, rows)[np.arange(len(rows)), y].astype(np.float64)
        cos = cos[np.isfinite(cos)]
        out.append(PoolCompactness(name, len(rows), float(cos.mean()) if len(cos) else float("nan"),
                                   float(np.median(cos)) if len(cos) else float("nan")))
    return out


def collapse_note(rows: list) -> Optional[str]:
    """A sentence when the support is markedly tighter than the last pool
    (the evaluated rows), else None."""
    if len(rows) < 2:
        return None
    support, evaluated = rows[0], rows[-1]
    if not (support.mean == support.mean and evaluated.mean == evaluated.mean):
        return None
    gap = support.mean - evaluated.mean
    if gap <= COLLAPSE_GAP:
        return None
    return (f"The support rows sit {gap:.3f} closer to their class mean than the evaluated rows do "
            f"({support.mean:.3f} against {evaluated.mean:.3f}): training pulled them onto their class centres, "
            f"so their votes say little more than the class mean. Rows the network did not train on "
            f"(e.g. the validation split) usually make a better support.")
