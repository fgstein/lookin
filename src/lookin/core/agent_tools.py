"""What an agent can ask Lookin, as plain functions returning JSON-ready data.

These are the reading tools the MCP endpoint serves (see lookin/mcp_server.py);
the ones that change the library are in core/agent_actions.py and the ones
that produce pictures and files in core/agent_outputs.py. All are kept free
of any MCP import so they can be tested and called on their own. Each
returns a dict of plain values: str, int, float, bool, None, lists, dicts.

Two rules shape every answer:

- **Small.** The reader may be a local model with a few thousand tokens of
  context, so a tool returns the top N of anything long and says how many
  there were in total, never a whole table.
- **Caveats travel with the numbers.** The UI shows a banner when a dataset
  changed or an experiment barely overlaps it; a model given the number
  without the banner will repeat it with confidence. Every answer built
  from a workspace carries its `warnings`.
- **A link to see it.** Every answer about a workspace carries an
  `open_url` (core/links.py) that opens the same thing in `lookin web`,
  and every crop one that opens that crop -- the number is the start of a
  look, not the end of it.

Loading a workspace is the slow part (reading CSVs of hundreds of thousands
of rows), so the last few loaded are kept, along with the metrics computed
on them. Calls are serialized by one lock: the MCP SDK runs each call on a
worker thread, AppState is not thread-safe, and two workspaces loading at
once would also double the memory peak.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from lookin.core import calibration as cal
from lookin.core import candidates as cand
from lookin.core import comparison as cmp
from lookin.core import confidence as conf
from lookin.core import confidence_ranking as cr_order
from lookin.core import dataset_filter as dsf
from lookin.core import decision_rule as dr
from lookin.core import support_rule as sr
from lookin.core import experiment_groups
from lookin.core import library as lib
from lookin.core import links
from lookin.core import mlflow_client as mlf
from lookin.core import multi_comparison as mc
from lookin.core import slices as sl
from lookin.core import workspace_sources
from lookin.core.embedding_analysis import nearest_neighbours
from lookin.core.embedding_context import build_analysis_context
from lookin.core.metrics import (
    PER_CLASS_COLUMNS, compute_metrics, compute_reliability, diagnose_scores,
)
from lookin.core.workspace_state import LoadedWorkspace, attach_sidecars, find_workspace, load_workspace_state

# A loaded workspace holds its whole dataset in memory. Two lets an agent
# go back and forth between workspaces without holding the library.
MAX_CACHED_WORKSPACES = 2
DEFAULT_TOP = 20
MAX_TOP = 200
# get_examples shows this many metadata columns per crop; a dataset can have
# hundreds, and the first few are usually the ones someone put there on purpose.
MAX_EXAMPLE_METADATA_COLUMNS = 8
DEFAULT_MAX_RUNS = 20
MAX_RUNS = 200

# The summary get_metrics returns, in the order the Metrics tab reads them.
SUMMARY_FIELDS = (
    "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc", "cohen_kappa",
    "macro_roc_auc", "weighted_roc_auc", "macro_avg_precision", "weighted_avg_precision",
    "macro_f1_max", "weighted_f1_max",
    "log_loss", "brier_score", "ece", "mce",
)

_lock = threading.Lock()
_cache: OrderedDict = OrderedDict()  # workspace id -> _Entry


class _Entry:
    def __init__(self, stamp: tuple, loaded: LoadedWorkspace):
        self.stamp = stamp
        self.loaded = loaded
        self.metrics: dict = {}  # experiment name -> ExperimentMetrics


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def paths_in_use() -> list:
    """The files of the workspaces the MCP endpoint holds loaded: the
    download cache must not delete them (core/mlflow_cache.py trim) -- the
    embeddings and prototypes are read only when a tool asks for them.
    Without _lock: a trim must not wait for a long tool call; a snapshot
    taken while the cache changes is simply taken again."""
    for _ in range(3):
        try:
            entries = list(_cache.values())
            break
        except RuntimeError:     # changed during the copy
            continue
    else:
        return []
    paths = []
    for entry in entries:
        for e in entry.loaded.workspace.mount.experiments:
            paths += [e.path, e.embeddings_path, e.prototypes_path]
    return [p for p in paths if p]


# ---- JSON helpers ---------------------------------------------------------

def _clean(value):
    """A value as plain JSON: numpy scalars unwrapped, NaN and inf as None
    (JSON has neither, and a model reads null as "not available")."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else round(value, 4)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return str(value)


def _top(top) -> int:
    try:
        top = int(top)
    except (TypeError, ValueError):
        top = DEFAULT_TOP
    return max(1, min(top, MAX_TOP))


def _ms_to_iso(ms) -> str | None:
    if not ms:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(timespec="seconds")


# ---- workspace loading ----------------------------------------------------

def _stamp(workspace: lib.Workspace) -> tuple:
    """What has to be unchanged for a cached load to still be this workspace:
    its manifest (experiments added or removed) and its dataset file. The
    manifest's mtime and not just its `updated_at`, which only has
    one-second resolution."""
    def mtime_ns(path) -> int:
        try:
            return Path(path).stat().st_mtime_ns if path else 0
        except OSError:
            return 0
    manifest = Path(workspace.path) / lib.MANIFEST_NAME if workspace.path else None
    return workspace.updated_at, mtime_ns(manifest), mtime_ns(workspace.mount.dataset_path)


def _entry(workspace_id: str) -> _Entry:
    """Must be called with _lock held."""
    workspace = find_workspace(workspace_id)
    stamp = _stamp(workspace)
    entry = _cache.get(workspace.id)
    if entry is not None and entry.stamp == stamp:
        _cache.move_to_end(workspace.id)
        return entry
    _cache.pop(workspace.id, None)
    entry = _Entry(stamp, load_workspace_state(workspace))
    _cache[workspace.id] = entry
    while len(_cache) > MAX_CACHED_WORKSPACES:
        _cache.popitem(last=False)
    return entry


def _experiment_name(entry: _Entry, name: str) -> str:
    """An experiment named exactly, by the MLflow run id it comes from, or
    by a prefix of its name -- the last two only when they name exactly
    one experiment: an ambiguous name is refused with the candidates,
    never guessed."""
    state = entry.loaded.state
    if name in state.experiments:
        return name
    every = [e.name for e in entry.loaded.workspace.mount.experiments]
    if name not in every:
        by_run = [e.name for e in entry.loaded.workspace.mount.experiments if name and e.mlflow_run_id == name]
        by_prefix = [n for n in every if name and n.startswith(name)]
        for found, how in ((by_run, "MLflow run"), (by_prefix, "prefix")):
            if len(found) == 1:
                name = found[0]
                break
            if len(found) > 1:
                raise ValueError(f"{name!r} matches {len(found)} experiments by {how}: "
                                 + ", ".join(found) + ". Give the full name.")
        if name in state.experiments:
            return name
    if name in entry.loaded.skipped:
        reason = next((w for w in entry.loaded.warnings if repr(name) in w), "")
        raise ValueError(f"Experiment {name!r} is in this workspace but is not loaded. {reason}".strip())
    available = ", ".join(state.experiments) or "none"
    raise ValueError(f"No experiment named {name!r} in this workspace. Loaded experiments: {available}.")


def _metrics(entry: _Entry, name: str):
    if name not in entry.metrics:
        state = entry.loaded.state
        experiment = state.experiments[name]
        entry.metrics[name] = compute_metrics(name, state.merged(name), state.dataset.columns.label_col,
                                              experiment.score_cols, experiment.class_labels)
    return entry.metrics[name]


def _context(entry: _Entry, tab: str = "") -> dict:
    """Which pool the numbers below are computed on, and where to see them."""
    loaded = entry.loaded
    state = loaded.state
    out = {"workspace_id": loaded.workspace.id, "workspace": loaded.workspace.label(),
           "open_url": links.link(loaded.workspace.id, tab=tab)}
    if state.dataset is not None:
        out["split"] = state.split_kind
        out["labels"] = "original"  # the review overlay is never applied here
        review = state.review
        if review is not None and review.versions:
            out["review_versions_available"] = sorted(review.versions)
    out["warnings"] = list(loaded.warnings) + _rule_warnings(state)
    return out


def _rule_warnings(state) -> list:
    """One warning per experiment read through a decision rule: every
    number about it is the biased rule's, not the model's argmax."""
    out = []
    for name, experiment in state.experiments.items():
        rule = getattr(experiment, "decision_rule", None)
        if not rule:
            continue
        what = dr.describe_rule(rule)
        if dr.is_tuned_on_evaluation(rule):
            out.append(f"Experiment {name!r} is read with a decision rule ({what}) tuned on the evaluated "
                       f"rows themselves: its numbers are those of the rule, not the model's argmax, and optimistic.")
        else:
            out.append(f"Experiment {name!r} is read with a decision rule ({what}, tuned on "
                       f"{rule.get('n_rows', 0)} rows where {rule.get('split_column')!r} is "
                       f"{rule.get('split_value')!r}): its numbers are those of the rule, not the model's argmax.")
    return out


# ---- tools ----------------------------------------------------------------

def _group_names(workspaces: list) -> dict:
    """workspace id -> the name of the Home group it sits in."""
    from lookin.core import board as bd

    return {w.id: column.get("name", "") for column, items in bd.layout(bd.load(), workspaces) for w in items}


def list_workspaces() -> dict:
    all_workspaces = lib.list_workspaces()
    groups = _group_names(all_workspaces)
    workspaces = []
    for w in all_workspaces:
        workspaces.append({
            "id": w.id,
            "name": w.name,
            "group": groups.get(w.id) or None,
            "description": w.description,
            "tags": list(w.tags),
            "dataset": w.mount.label() if w.mount.dataset_path else None,
            "split": w.mount.split_kind or None,
            "experiments": [e.name for e in w.mount.experiments],
            "download_state": workspace_sources.download_state(w),
            "updated_at": w.updated_at,
            "open_url": links.link(w.id),
        })
    return {"library": str(lib.library_root()), "count": len(workspaces),
            "groups": sorted({g for g in groups.values() if g}), "workspaces": workspaces}


def _trainhub_links(run_id: str) -> list:
    """Where TrainHub shows this MLflow run (its runs, checkpoints and
    inferences), each with the address of that page -- [] when no TrainHub
    is configured or it does not answer (see core/trainhub_links.py)."""
    from lookin.core.trainhub_links import TrainhubIndex

    index = TrainhubIndex.get()
    if not index.fetched_at and not index.error:
        index.refresh(wait=10.0)       # the first call: worth a short wait
    return [link.as_dict() for link in index.links(run_id)]


def experiment_groups_out(mount) -> list:
    """A mount's experiment groups as an answer lists them: id, name, color
    ("" for a palette one) and member experiments, in experiment order."""
    groups = experiment_groups.from_mount(mount)
    names = [e.name for e in mount.experiments]
    return [{**g.to_dict(), "experiments": groups.members(g.id, names)} for g in groups.in_use(names)]


def get_workspace(workspace_id: str) -> dict:
    w = find_workspace(workspace_id)
    m = w.mount
    groups = experiment_groups.from_mount(m)
    experiments = []
    for e in m.experiments:
        item = {"name": e.name, "downloaded": workspace_sources.is_downloaded(e),
                "has_embeddings": bool(e.embeddings_path or e.embeddings_artifact)}
        group = groups.group_of(e.name)
        if group is not None:
            item["experiment_group"] = group.name
        if e.from_mlflow():
            item.update(mlflow_run_id=e.mlflow_run_id, mlflow_run_name=e.mlflow_run_name,
                        mlflow_experiment_id=e.mlflow_experiment_id, mlflow_server=e.mlflow_uri,
                        artifact=e.artifact_path, trainhub=_trainhub_links(e.mlflow_run_id))
        else:
            item["results_csv"] = e.path
        experiments.append(item)
    from lookin.core.dataset_filter import describe

    return _clean({
        "id": w.id,
        "name": w.name,
        "open_url": links.link(w.id),
        "group": _group_names(lib.list_workspaces()).get(w.id) or None,
        "description": w.description,
        "tags": list(w.tags),
        "created_at": w.created_at,
        "updated_at": w.updated_at,
        "dataset": {
            "path": m.dataset_path or None,
            "on_this_machine": m.exists(),
            "columns": {"uuid": m.uuid_col, "crop": m.crop_col, "label": m.label_col},
            "image_root": m.image_root or None,
            "row_filter": {"column": m.row_filter_col, "value": m.row_filter_value} if m.row_filter_col else None,
            "filter": describe(m.dataset_filter) if m.dataset_filter else [],
            "split": m.split_kind or None,
            "review_version": m.review_version or None,
        },
        "experiments": experiments,
        "experiment_groups": experiment_groups_out(m),
        "experiment_groups_shown": bool(m.show_experiment_groups),
        "embedding_comparison": _comparison_out(w),
        "snapshots": [{"id": s.id, "name": s.name, "description": s.description, "updated_at": s.updated_at,
                       "open_url": links.link(snapshot_id=s.id)} for s in lib.list_snapshots(w)],
        "download_state": workspace_sources.download_state(w),
        "provenance": dict(w.provenance),
    })


def get_metrics(workspace_id: str, experiments: list | None = None, decision_rules: str = "applied") -> dict:
    if decision_rules != "applied":
        return evaluate(workspace_id, experiments, decision_rules=decision_rules)
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        names = [_experiment_name(entry, n) for n in experiments] if experiments else list(state.experiments)
        rows = []
        for name in names:
            m = _metrics(entry, name)
            row = {"experiment": name, "n_samples": m.n_samples, "n_classes": len(state.experiments[name].score_cols)}
            row.update({f: getattr(m, f) for f in SUMMARY_FIELDS})
            row["crop_set"] = _crop_set(entry, name)
            rows.append(row)
        out = _context(entry, "metrics")
        if state.dataset is not None:
            out["dataset_rows"] = len(state.dataset.df)
        out["experiments"] = rows
        if entry.loaded.skipped:
            out["not_loaded"] = list(entry.loaded.skipped)
        return _clean(out)


def _crop_set(entry: _Entry, name: str) -> str:
    """A signature of the crops an experiment is scored on (its uuids that
    the workspace's dataset, filtered, holds): two experiments with the same
    signature -- in one workspace or two -- are scored on exactly the same
    crops. Cached with the metrics."""
    import hashlib

    key = ("crop_set", name)
    if key not in entry.metrics:
        state = entry.loaded.state
        uuids = sorted(state.merged(name)[state.dataset.columns.uuid_col].astype(str).unique())
        digest = hashlib.sha256("\n".join(uuids).encode("utf-8")).hexdigest()[:16]
        entry.metrics[key] = f"{len(uuids)}:{digest}"
    return entry.metrics[key]


def get_per_class(workspace_id: str, experiment: str, sort_by: str = "f1", ascending: bool = True,
                  top: int = DEFAULT_TOP) -> dict:
    if sort_by not in PER_CLASS_COLUMNS:
        raise ValueError(f"sort_by must be one of {', '.join(PER_CLASS_COLUMNS)}; got {sort_by!r}.")
    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        table = _metrics(entry, name).per_class
        ordered = table.sort_values(sort_by, ascending=ascending, na_position="last", kind="stable")
        out = _context(entry, "metrics")
        out.update(experiment=name, n_classes=len(table), sorted_by=sort_by, ascending=bool(ascending),
                   classes=ordered.head(_top(top))[PER_CLASS_COLUMNS].to_dict(orient="records"))
        return _clean(out)


def get_confusions(workspace_id: str, experiment: str, top: int = DEFAULT_TOP) -> dict:
    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        confusion = _metrics(entry, name).confusion
        counts = confusion.to_numpy()
        support = counts.sum(axis=1)
        errors = counts.copy()
        np.fill_diagonal(errors, 0)
        true_idx, pred_idx = np.nonzero(errors)
        pairs = sorted(zip(true_idx, pred_idx), key=lambda p: -errors[p])
        rows = [{
            "true_label": confusion.index[t],
            "predicted_label": confusion.columns[p],
            "count": int(errors[t, p]),
            "share_of_true_class": errors[t, p] / support[t] if support[t] else None,
        } for t, p in pairs[:_top(top)]]
        out = _context(entry, "metrics")
        out.update(experiment=name, n_errors=int(errors.sum()), n_samples=int(counts.sum()),
                   n_confused_pairs=len(pairs), confusions=rows)
        return _clean(out)


def compare_experiments(workspace_id: str, baseline: str, candidate: str, top: int = DEFAULT_TOP) -> dict:
    with _lock:
        entry = _entry(workspace_id)
        baseline = _experiment_name(entry, baseline)
        candidate = _experiment_name(entry, candidate)
        state = entry.loaded.state
        joined = cmp.build_comparison(state, baseline, candidate)
        diff = cmp.compare_experiments(state, baseline, candidate, joined=joined)
        per_class = cmp.per_class_change(joined, diff.labels)
        per_class = per_class.loc[per_class["net"].abs().sort_values(ascending=False, kind="stable").index]
        per_class = per_class[(per_class["fixes"] > 0) | (per_class["regressions"] > 0)]
        out = _context(entry, "compare")
        out.update(
            baseline=baseline, candidate=candidate,
            n_common=diff.n_common, n_baseline_only=diff.n_baseline_only, n_candidate_only=diff.n_candidate_only,
            baseline_accuracy=diff.baseline_accuracy, candidate_accuracy=diff.candidate_accuracy,
            accuracy_delta=diff.accuracy_delta,
            fixed=diff.counts.get(cmp.OUTCOME_FIX, 0), broken=diff.counts.get(cmp.OUTCOME_REGRESSION, 0),
            both_right=diff.counts.get(cmp.OUTCOME_BOTH_RIGHT, 0), both_wrong=diff.counts.get(cmp.OUTCOME_BOTH_WRONG, 0),
            net_change=diff.net_change(), n_prediction_changed=diff.n_moved,
            n_classes_changed=len(per_class),
            per_class_change=per_class.head(_top(top)).to_dict(orient="records"),
        )
        return _clean(out)


# Orders get_examples and a mosaic can put crops in -- the Gallery's
# (core/confidence_ranking.py). Keys, compared in code.
SORT_MOST_CONFIDENT = cr_order.ORDER_MOST_CONFIDENT
SORT_LEAST_CONFIDENT = cr_order.ORDER_LEAST_CONFIDENT
SORT_ERRORS_FIRST = cr_order.ORDER_ERRORS_FIRST
SORT_DATASET = cr_order.ORDER_DATASET
EXAMPLE_SORTS = cr_order.ORDERS


def select_rows(state, experiment: str = "", true_label=None, predicted_label=None, errors_only: bool = False,
                where: str = "", sort: str = SORT_MOST_CONFIDENT) -> pd.DataFrame:
    """The crops matching every condition given, in `sort` order -- the
    rows of the experiment's merged frame (with its prediction), or of the
    dataset when no experiment is named. `where` is a query in the Filter
    tab's language over the dataset's columns (core/dataset_filter.py),
    parsed and checked, never run as Python. Labels compare as text: they
    come from the user's CSV, integers on one side and strings on the other."""
    cols = state.dataset.columns
    frame = state.merged(experiment) if experiment else state.dataset.df
    if (errors_only or predicted_label is not None) and not experiment:
        raise ValueError("errors_only and predicted_label need an experiment.")
    if sort not in EXAMPLE_SORTS:
        raise ValueError(f"sort must be one of {', '.join(EXAMPLE_SORTS)}; got {sort!r}.")
    if sort == SORT_ERRORS_FIRST and not experiment:
        raise ValueError("sort errors_first needs an experiment.")
    mask = pd.Series(True, index=frame.index)
    if errors_only:
        mask &= ~frame["correct"].astype(bool)
    if true_label is not None:
        mask &= frame[cols.label_col].astype(str) == str(true_label)
    if predicted_label is not None:
        mask &= frame["predicted_label"].astype(str) == str(predicted_label)
    if where:
        mask &= dsf.query_mask(frame, where).reindex(frame.index, fill_value=False)
    rows = frame[mask]
    if experiment:
        rows = cr_order.order_rows(rows, sort)
    return rows


def get_examples(workspace_id: str, experiment: str = "", true_label: str | None = None,
                 predicted_label: str | None = None, errors_only: bool = True, where: str = "",
                 sort: str = SORT_MOST_CONFIDENT, limit: int = DEFAULT_TOP, offset: int = 0,
                 score_of: str | None = None) -> dict:
    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment) if experiment else ""
        state = entry.loaded.state
        if state.dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        cols = state.dataset.columns
        rows = select_rows(state, name, true_label, predicted_label, errors_only and bool(name), where, sort)
        score_col = None
        if score_of is not None:
            if not name:
                raise ValueError("score_of needs an experiment.")
            from lookin.core.confidence_ranking import score_column
            score_col = score_column(state.experiments[name], score_of)
            rows = cr_order.order_rows(rows, sort, score_col)
        metadata = state.dataset.metadata_columns()[:MAX_EXAMPLE_METADATA_COLUMNS]
        workspace_id = entry.loaded.workspace.id
        examples = []
        offset = max(0, int(offset or 0))
        page = rows.iloc[offset: offset + _top(limit)]
        for _, r in page.iterrows():
            item = {"uuid": r[cols.uuid_col] if cols.uuid_col else None, "label": r[cols.label_col]}
            if name:
                item.update(predicted_label=r["predicted_label"], confidence=r["predicted_score"])
                if score_col is not None:
                    item[f"score_of_{score_of}"] = r[score_col]
            item["crop"] = r[cols.crop_col]
            item["metadata"] = {c: r[c] for c in metadata if c in r}
            if cols.uuid_col:
                item["open_url"] = links.link(workspace_id, crop=str(r[cols.uuid_col]), experiment=name)
            examples.append(item)
        out = _context(entry, "gallery")
        out.update(experiment=name or None, n_matching=len(rows),
                   sorted_by=(sort if name else SORT_DATASET) + (f" (score of {score_of})" if score_col else ""),
                   offset=offset, next_offset=offset + len(examples) if offset + len(examples) < len(rows) else None,
                   examples=examples)
        return _clean(out)


def search_mlflow_runs(filter: str = "", experiment_names: list | None = None, server: str | None = None,
                       max_results: int = DEFAULT_MAX_RUNS) -> dict:
    """Runs on the MLflow servers configured on Lookin's Home page."""
    from lookin.core.home_config import HomeConfig

    config = HomeConfig()
    servers = [s["uri"] for s in config.servers]
    if server:
        uri = workspace_sources.normalize_uri(server)
        if uri not in servers:
            raise ValueError(f"MLflow server {server!r} is not configured in Lookin. Configured: "
                             f"{', '.join(servers) or 'none'}.")
        servers = [uri]
    if not servers:
        raise ValueError("No MLflow server is configured in Lookin (add one on the Home page).")
    limit = max(1, min(int(max_results or DEFAULT_MAX_RUNS), MAX_RUNS))

    # Which workspace each run is already in, the way Home's badges say it.
    in_workspaces: dict = {}
    for w in lib.list_workspaces():
        for e in w.mount.experiments:
            if e.mlflow_run_id:
                in_workspaces.setdefault(e.mlflow_run_id, set()).add(w.id)

    runs, errors, truncated = [], [], False
    for uri in servers:
        try:
            experiments = mlf.list_experiments(uri)
            if experiment_names:
                wanted = set(experiment_names)
            else:
                wanted = set(config.shown_experiments(uri)) - set(config.hidden_experiments(uri))
            chosen = {e.experiment_id: e.name for e in experiments if e.name in wanted}
            unknown = sorted(wanted - set(chosen.values()))
            if unknown:
                errors.append(f"{uri}: no experiment named {', '.join(map(repr, unknown))}")
            found, more = mlf.search_runs(uri, list(chosen), filter_string=filter or "", max_pages=1)
        except mlf.MlflowError as ex:
            errors.append(f"{uri}: {ex}")
            continue
        truncated = truncated or more
        for r in found:
            runs.append({
                "run_id": r.run_id,
                "run_name": r.run_name,
                "experiment": chosen.get(r.experiment_id, r.experiment_id),
                "server": uri,
                "status": r.status,
                "start_time": _ms_to_iso(r.start_time),
                "user": r.user,
                "params": dict(r.params),
                "metrics": dict(r.metrics),
                "in_workspaces": sorted(in_workspaces.get(r.run_id, ())),
                "trainhub": _trainhub_links(r.run_id),
            })
    runs.sort(key=lambda r: r["start_time"] or "", reverse=True)
    out = {"filter": filter or "", "n_found": len(runs), "truncated": truncated or len(runs) > limit,
           "runs": runs[:limit]}
    if errors:
        out["errors"] = errors
    return _clean(out)


def get_mlflow_run_links(run_ids: list) -> dict:
    """For each MLflow run id: the workspaces made from it, and where
    TrainHub shows it."""
    from lookin.core import run_links

    ids = [str(r).strip() for r in run_ids or [] if str(r).strip()]
    if not ids:
        raise ValueError("Give at least one MLflow run id.")
    workspaces = lib.list_workspaces()
    in_workspaces = run_links.workspaces_by_run(workspaces, _group_names(workspaces), ids)
    return _clean({"runs": {
        run_id: {
            "workspaces": [{k: v for k, v in e.items() if k != "path"} for e in in_workspaces.get(run_id, [])],
            "trainhub": _trainhub_links(run_id),
            "new_workspace_url": links.run_link(run_id),
        } for run_id in ids}})


def list_mlflow_run_files(run_id: str, server: str | None = None) -> dict:
    """The results CSVs a run logged (and the embeddings / prototypes .npz
    beside each), as add_mlflow_run reads them."""
    uri = _server_for_run(server)
    csvs, npzs = mlf.list_csv_and_npz_artifacts(uri, run_id)
    return _clean({
        "server": uri, "run_id": run_id,
        "csvs": [{"path": a.path, "size": a.size} for a in csvs],
        "npz": [{"path": a.path, "size": a.size} for a in npzs],
    })


def _server_for_run(server: str | None) -> str:
    """`server` if it is configured, else the only configured one."""
    from lookin.core.home_config import HomeConfig

    servers = [s["uri"] for s in HomeConfig(fallback_uri=mlf.default_tracking_uri()).servers]
    if server:
        uri = workspace_sources.normalize_uri(server)
        if uri not in servers:
            raise ValueError(f"MLflow server {server!r} is not configured in Lookin. Configured: "
                             f"{', '.join(servers) or 'none'}.")
        return uri
    if len(servers) == 1:
        return servers[0]
    if not servers:
        raise ValueError("No MLflow server is configured in Lookin (add one on the Home page).")
    raise ValueError(f"Several MLflow servers are configured; name one: {', '.join(servers)}.")


# ---- the dataset -----------------------------------------------------------

MAX_CLASSES_LISTED = 50
HISTOGRAM_BINS = 20


def get_dataset_summary(workspace_id: str) -> dict:
    """What the dataset holds: its rows (before and after the workspace's
    filter), its columns by kind, and its classes."""
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        dataset = state.dataset
        if dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        cols = dataset.columns
        kinds = dataset.column_kinds()
        counts = dataset.df[cols.label_col].value_counts()
        out = _context(entry, "statistics")
        out.update(
            dataset=str(dataset.csv_path), rows=len(dataset.df), rows_before_filter=len(dataset.full_df),
            filter=dsf.describe(state.dataset_filter) if state.dataset_filter else [],
            columns={"uuid": cols.uuid_col, "crop": cols.crop_col, "label": cols.label_col,
                     "numeric": kinds.numeric, "categorical": kinds.categorical, "binary": kinds.binary,
                     "high_cardinality": kinds.high_cardinality},
            n_classes=int(len(counts)),
            classes=[{"label": k, "count": int(v)} for k, v in counts.head(MAX_CLASSES_LISTED).items()],
            experiments=list(state.experiments),
        )
        if len(counts) > MAX_CLASSES_LISTED:
            out["classes_note"] = f"The {MAX_CLASSES_LISTED} largest of {len(counts):,} classes."
        return _clean(out)


def get_column_stats(workspace_id: str, column: str, top: int = DEFAULT_TOP) -> dict:
    """One dataset column: a numeric one's range, quantiles and histogram,
    a categorical one's most frequent values -- the numbers behind the
    Statistics tab's chart."""
    with _lock:
        entry = _entry(workspace_id)
        dataset = entry.loaded.state.dataset
        if dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        if column not in dataset.df.columns:
            raise ValueError(f"No column {column!r}. Columns: {', '.join(map(str, dataset.df.columns))}.")
        series = dataset.df[column]
        out = _context(entry, "statistics")
        out.update(column=column, rows=len(series), missing=int(series.isna().sum()),
                   n_unique=int(series.nunique(dropna=True)))
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            values = series.to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            out["kind"] = "numeric"
            if finite.size:
                counts, edges = np.histogram(finite, bins=HISTOGRAM_BINS)
                out.update(min=finite.min(), max=finite.max(), mean=finite.mean(), std=finite.std(),
                           quantiles={f"p{q}": float(np.percentile(finite, q)) for q in (1, 5, 25, 50, 75, 95, 99)},
                           histogram=[{"from": float(edges[i]), "to": float(edges[i + 1]), "count": int(c)}
                                      for i, c in enumerate(counts)])
            if finite.size < series.notna().sum():
                out["infinite"] = int(series.notna().sum() - finite.size)
        else:
            counts = series.value_counts()
            out["kind"] = "categorical"
            out["values"] = [{"value": k, "count": int(v)} for k, v in counts.head(_top(top)).items()]
        return _clean(out)


# ---- calibration and confidence ---------------------------------------------

def _calibration_of(entry: _Entry, name: str) -> dict:
    """What the Calibration tab computes for one experiment."""
    state = entry.loaded.state
    experiment = state.experiments[name]
    merged = state.merged(name)
    confidence = merged["predicted_score"].to_numpy(dtype=float)
    correct = merged["correct"].to_numpy().astype(bool)
    labels_for_cols = experiment.class_labels[: len(experiment.score_cols)]
    diagnostics = diagnose_scores(merged[experiment.score_cols].to_numpy(), labels_for_cols)
    index = cal.build_index(confidence, correct)
    return {
        "index": index, "curve": cal.risk_coverage(index), "diagnostics": diagnostics,
        "reliability": compute_reliability(merged, diagnostics=diagnostics),
        "histogram": cal.confidence_histogram(confidence, correct),
        "accuracy": float(correct.mean()) if len(correct) else float("nan"),
        "mean_confidence": float(np.nanmean(confidence)) if confidence.size else float("nan"),
    }


def _point(p) -> dict:
    return {"threshold": p.threshold, "accepted": p.n_accepted, "coverage": p.coverage,
            "accuracy_accepted": p.accuracy, "errors_accepted": p.n_errors_accepted,
            "abstained": p.n_abstained, "accuracy_abstained": p.accuracy_abstained,
            "unreachable": bool(p.unreachable)}


DECISION_SUMMARY = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mcc", "cohen_kappa")
DECISION_REFERENCE = ("macro_f1_max", "weighted_f1_max", "macro_avg_precision", "weighted_avg_precision")


def support_settings(support) -> dict | None:
    """A tool's `support` argument as support_rule settings; None for none.
    Refuses a malformed one rather than guessing."""
    if support in (None, {}, ""):
        return None
    settings = sr.normalize_settings(support)
    if settings is None:
        raise ValueError(f"support.method must be one of {', '.join(sr.METHOD_KEYS)}; got "
                         f"{(support or {}).get('method') if isinstance(support, dict) else support!r}.")
    return settings


def tune_decision_rule(workspace_id: str, experiment: str, objective: str = dr.OBJ_MACRO_F1,
                       classes: list | None = None, locked: list | None = None,
                       max_abs_bias: float | None = None, tune_on: str = dr.POOL_VAL,
                       split_column: str = "", split_value: str = dr.DEFAULT_VAL_VALUE,
                       top: int = DEFAULT_TOP, support: dict | None = None, tune_support: bool = True,
                       fit_biases: bool = True, compare_support_rules: bool = False,
                       check_support: bool = False, out_of_decision: list | None = None) -> dict:
    """The Decision Rule tab's Compute: the per-class biases maximising
    `objective` on the tuning rows, and what they do to the evaluated rows --
    on the network's scores, or on the scores of a support rule
    (core/support_rule.py), whose settings are tuned first when
    `tune_support`. `out_of_decision`: background classes never predicted,
    their rows left out (decision_rule.restrict). Changes nothing --
    apply_decision_rule does."""
    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        state = entry.loaded.state
        cols = state.dataset.columns if state.dataset is not None else None
        settings = support_settings(support)
        su_raw = dr.setup(state, name, tune_on, split_column, split_value)
        labels = su_raw.tuning_problem.labels
        unknown = sorted(set(map(str, out_of_decision or ())) - set(map(str, labels)))
        if unknown:
            raise ValueError(f"out_of_decision names class(es) {name!r} does not have: {', '.join(unknown)}.")
        out_labels = dr.check_out_of_decision(labels, out_of_decision or ())
        spec = dr.TuningSpec(objective=objective, classes=tuple(classes) if classes else None,
                             locked=tuple(locked or ()), max_abs_bias=max_abs_bias, out_of_decision=out_labels)
        tuned = comparison = compact = None
        su = su_raw
        if settings is not None:
            ensure_embeddings(entry, name)
            if compare_support_rules:
                comparison = sr.compare_methods(state, name, settings, su_raw.pool.frame, su_raw.eval_frame, spec)
            if tune_support:
                tuned = sr.tune(state, name, settings, su_raw.pool.frame, spec)
                settings = tuned.settings
            su = dr.with_support(state, name, su_raw, settings)
            if check_support:
                pools = ([("Tuning rows", su_raw.pool.frame)] if tune_on == dr.POOL_VAL else []) \
                    + [("Evaluated rows", su_raw.eval_frame)]
                compact = sr.compactness(state, name, su.support_set, pools)
        if fit_biases or settings is None:
            result = dr.fit_biases(su.tuning_problem, spec)
        else:
            result = dr.unbiased_result(su.tuning_problem, spec)
        cross = dr.cross_fit(su.tuning_problem, spec, in_sample=result.objective_after) \
            if tune_on == dr.POOL_TEST and (fit_biases or settings is None) else None
        exp = state.experiments[name]
        eval_rows = dr.drop_out_rows(su_raw.eval_frame, cols.label_col, out_labels)
        before = compute_metrics(name, eval_rows, cols.label_col, exp.score_cols, exp.class_labels)
        after_frame = dr.apply_to_frame(su.eval_frame, cols.label_col, exp.score_cols, su.eval_problem.labels,
                                        su.eval_problem.space, result.biases, out_labels)
        after = compute_metrics(name, after_frame, cols.label_col, exp.score_cols, exp.class_labels)
        out = _context(entry, "decision")
        out["warnings"] += list(su.pool.warnings)
        if tune_on == dr.POOL_TEST:
            out["warnings"].append("Tuned on the evaluated rows themselves: the 'after' numbers are measured on the "
                                   "rows the biases were fitted to and are optimistic -- see cross_fit.")
        before_pc = before.per_class.set_index("label")
        after_pc = after.per_class.set_index("label")
        tuning_n = dict(zip(map(str, su.tuning_problem.labels), su.tuning_problem.n_true))
        per_class = []
        for label, bias in zip(result.labels, result.biases):
            f1_b = before_pc["f1"].get(label, float("nan")) if label in before_pc.index else float("nan")
            f1_a = after_pc["f1"].get(label, float("nan")) if label in after_pc.index else float("nan")
            per_class.append({"label": label, "bias": bias, "tuning_rows": tuning_n.get(str(label), 0),
                              "evaluated_rows": int(before_pc["support"].get(label, 0)) if label in before_pc.index else 0,
                              "f1_before": f1_b, "f1_after": f1_a,
                              "f1_change": f1_a - f1_b if f1_a == f1_a and f1_b == f1_b else None})
        per_class.sort(key=lambda r: -abs(r["f1_change"] or 0.0))
        out.update(
            experiment=name, tuned_on=tune_on,
            tuning_rows=result.n_rows, evaluated_rows=len(eval_rows),
            out_of_decision=list(out_labels) or None,
            evaluated_rows_left_out=(len(su.eval_frame) - len(eval_rows)) or None,
            split_column=su.pool.split_column or None, split_value=su.pool.split_value or None,
            score_space=su.eval_problem.space, objective=objective,
            objective_on_tuning_rows={"all_biases_zero": result.objective_before, "fitted": result.objective_after},
            converged=result.converged, passes=result.passes, reference_class=result.reference,
            classes_in_objective=len(result.counted), classes_with_no_tuning_row=result.absent or None,
            biases=result.as_dict(),
            evaluated={k: {"plain_argmax": getattr(before, k), "with_biases": getattr(after, k)}
                       for k in DECISION_SUMMARY},
            one_vs_rest_reference={k: getattr(before, k) for k in DECISION_REFERENCE},
            per_class_most_changed=per_class[:_top(top)],
            currently_applied=bool(exp.decision_rule),
        )
        if settings is not None:
            support_set = su.support_set
            out["warnings"] += list(support_set.warnings)
            out.update(
                support={k: settings[k] for k in sr.SETTING_KEYS},
                support_described=sr.describe(settings), support_rows=support_set.n_rows,
                tuning_rows_also_in_support=len(set(support_set.uuids.tolist())
                                                & set(su_raw.pool.frame[cols.uuid_col].astype(str)))
                if tune_on == dr.POOL_VAL else 0)
            if tuned is not None:
                out["support_tuning"] = {"objective_on_tuning_rows": tuned.objective, "log_loss": tuned.log_loss,
                                         "settings_tried": len(tuned.trials)}
            if comparison is not None:
                out["support_rules_compared"] = [
                    {"rule": r["method"], "settings": r["settings"] and {k: r["settings"][k] for k in sr.SETTING_KEYS},
                     "objective_on_tuning_rows": r["objective_tuning"], "evaluated_plain_argmax": r["evaluated"]}
                    for r in comparison]
            if compact is not None:
                out["support_compactness"] = [{"rows": r.name, "n": r.n_rows, "mean_similarity_to_own_class_mean": r.mean,
                                               "median": r.median} for r in compact]
                note = sr.collapse_note(compact)
                if note:
                    out["warnings"].append(note)
        if cross is not None:
            out["cross_fit"] = {"in_sample": cross.in_sample, "held_out": cross.held_out,
                                "all_biases_zero": cross.before}
        return _clean(out)


def get_calibration(workspace_id: str, experiments: list | None = None, target_accuracy: float | None = None,
                    threshold: float | None = None, fit_temperature: bool = False) -> dict:
    """Whether the confidence can be believed (ECE, MCE, confidence gap) and
    what refusing to answer buys (AURC, excess AURC, an operating point)."""
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        names = [_experiment_name(entry, n) for n in experiments] if experiments else list(state.experiments)
        rows = []
        for name in names:
            c = _calibration_of(entry, name)
            rel, curve = c["reliability"], c["curve"]
            row = {"experiment": name, "n": c["index"].n, "accuracy": c["accuracy"],
                   "mean_confidence": c["mean_confidence"],
                   "confidence_gap": c["mean_confidence"] - c["accuracy"],
                   "ece": None if rel.disabled_reason else rel.ece,
                   "mce": None if rel.disabled_reason else rel.mce,
                   "aurc": curve.aurc, "excess_aurc": curve.aurc - curve.optimal_aurc}
            if rel.disabled_reason:
                row["probabilistic_metrics_disabled"] = rel.disabled_reason
            if target_accuracy is not None:
                row["for_target_accuracy"] = _point(cal.threshold_for_target(c["index"], float(target_accuracy)))
            if threshold is not None:
                row["at_threshold"] = _point(cal.threshold_point(c["index"], float(threshold)))
            if fit_temperature:
                experiment = state.experiments[name]
                merged = state.merged(name)
                fit = cal.fit_temperature(merged[experiment.score_cols].to_numpy(),
                                          merged[state.dataset.columns.label_col].to_numpy(),
                                          experiment.class_labels[: len(experiment.score_cols)],
                                          y_pred=merged["predicted_label"].to_numpy())
                row["temperature"] = ({"disabled": fit.disabled_reason} if fit.disabled_reason else
                                      {"temperature": fit.temperature, "nll_before": fit.nll_before,
                                       "nll_after": fit.nll_after, "ece_before": fit.ece_before,
                                       "ece_after": fit.ece_after,
                                       "note": "Fitted on the rows it is measured on: optimistic. A "
                                               "temperature for production belongs on a held-out split."})
            rows.append(row)
        out = _context(entry, "calibration")
        out["experiments"] = rows
        return _clean(out)


def get_confidence(workspace_id: str, experiment: str) -> dict:
    """Margin (top score minus the second) and entropy, for the right and
    the wrong predictions apart -- whether the model hesitates where it errs."""
    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        state = entry.loaded.state
        exp = state.experiments[name]
        data = conf.compute_confidence(state.merged(name), exp.score_cols, exp.class_labels)
        df = data.df
        correct = df["correct"].astype(bool)

        def summary(column: str) -> dict:
            out = {}
            for key, part in (("correct", df.loc[correct, column]), ("wrong", df.loc[~correct, column])):
                values = part.to_numpy(dtype=float)
                values = values[np.isfinite(values)]
                out[key] = ({"n": int(values.size), "mean": values.mean(), "median": float(np.median(values)),
                             "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90))}
                            if values.size else {"n": 0})
            return out

        out = _context(entry, "confidence")
        out.update(experiment=name, softmax_applied=bool(data.softmax_applied),
                   margin=summary(conf.MARGIN_COL), normalized_entropy=summary(conf.NORMALIZED_ENTROPY_COL))
        return _clean(out)


# ---- slices ----------------------------------------------------------------

SLICE_METRICS = (sl.METRIC_ACCURACY, sl.METRIC_MACRO_F1, sl.METRIC_MEAN_CONFIDENCE, *sl.SCORE_METRICS,
                 *sl.PER_CLASS_METRICS)
SLICE_BINNINGS = (sl.BINNING_AUTO, sl.BINNING_VALUES, sl.BINNING_QUANTILE)
SLICE_SORTS = (sl.SORT_WORST, sl.SORT_VALUE, sl.SORT_SIZE)
# The metrics that are about one class, and need it named.
CLASS_SLICE_METRICS = sl.PER_CLASS_METRICS


def compute_slices(state, column: str, names: list, binning: str = sl.BINNING_AUTO,
                   bins: int = sl.DEFAULT_BINS) -> tuple:
    """(spec, {experiment: SliceReport}) -- the Metrics tab's breakdown."""
    if binning not in SLICE_BINNINGS:
        raise ValueError(f"binning must be one of {', '.join(SLICE_BINNINGS)}; got {binning!r}.")
    if column not in state.dataset.df.columns:
        raise ValueError(f"No column {column!r} in the dataset.")
    spec = sl.build_spec(state.dataset.df[column], bins=max(2, min(int(bins), sl.MAX_BINS)), binning=binning)
    labels = [str(label) for label in state.dataset.labels()]
    reports = {}
    for n in names:
        exp = state.experiments[n]
        reports[n] = sl.slice_report(n, state.merged(n), state.dataset.columns.label_col, spec, class_labels=labels,
                                     score_cols=list(exp.score_cols),
                                     labels_for_cols=list(exp.class_labels[: len(exp.score_cols)]))
    return spec, reports


def check_slice_metric(metric: str, class_label) -> None:
    if metric not in SLICE_METRICS:
        raise ValueError(f"metric must be one of {', '.join(SLICE_METRICS)}; got {metric!r}.")
    if metric in CLASS_SLICE_METRICS and class_label is None:
        raise ValueError(f"metric {metric!r} is about one class: name it with class_label.")


def get_slices(workspace_id: str, column: str, experiments: list | None = None, metric: str = sl.METRIC_ACCURACY,
               class_label: str | None = None, binning: str = sl.BINNING_AUTO, bins: int = sl.DEFAULT_BINS,
               min_rows: int = sl.DEFAULT_MIN_ROWS, sort: str = sl.SORT_WORST, top: int = DEFAULT_TOP,
               offset: int = 0) -> dict:
    """Every experiment scored again on each slice of a dataset column --
    "94%, except 61% on this sensor". Each slice carries its row count and,
    for accuracy, its 95% Wilson interval; slices under `min_rows` are
    flagged and never ranked first."""
    check_slice_metric(metric, class_label)
    if sort not in SLICE_SORTS:
        raise ValueError(f"sort must be one of {', '.join(SLICE_SORTS)}; got {sort!r}.")
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        names = [_experiment_name(entry, n) for n in experiments] if experiments else list(state.experiments)
        if not names:
            raise ValueError("No experiment is loaded in this workspace.")
        spec, reports = compute_slices(state, column, names, binning, bins)
        first = reports[names[0]]
        ordered = [row.value for row in sl.sort_rows(first.rows, sort, int(min_rows), metric=metric,
                                                      class_label=class_label)]
        rows_by_name = {n: {row.value: row for row in r.rows} for n, r in reports.items()}
        slices = []
        offset = max(0, int(offset or 0))
        for value in ordered[offset: offset + _top(top)]:
            item = {"slice": value, "rows": rows_by_name[names[0]][value].n,
                    "small": rows_by_name[names[0]][value].is_small(int(min_rows))}
            for n in names:
                row = rows_by_name[n].get(value)
                if row is None:
                    continue
                low, high = sl.metric_interval(row, metric, class_label)
                item[n] = {"value": sl.metric_value(row, metric, class_label),
                           "interval": [low, high] if low == low else None,
                           "errors": row.n_errors, "n_classes": row.n_classes}
            slices.append(item)
        out = _context(entry, "metrics")
        out.update(column=column, metric=metric, class_label=class_label, binning=binning, sort=sort,
                   min_rows=int(min_rows), n_slices=len(ordered), offset=offset,
                   next_offset=offset + len(slices) if offset + len(slices) < len(ordered) else None,
                   overall={n: sl.metric_value(r.overall, metric, class_label) for n, r in reports.items()
                            if r.overall is not None},
                   slices=slices)
        if spec.note:
            out["note"] = spec.note
        return _clean(out)


# ---- crops worth a look ------------------------------------------------------

CANDIDATE_SOURCES = ("margin", "confident_errors", "all_errors", "consensus")


def find_cleaning_candidates(workspace_id: str, source: str = "confident_errors", experiment: str = "",
                             limit: int = DEFAULT_TOP, min_margin: float = 0.0, min_agreeing: int = 2,
                             class_label: str | None = None, match: str = cand.MATCH_LABEL,
                             offset: int = 0) -> dict:
    """The Cleaning tab's candidate search: crops whose label is worth a
    second look, most suspicious first, each with what the evidence
    suggests instead."""
    if source not in CANDIDATE_SOURCES:
        raise ValueError(f"source must be one of {', '.join(CANDIDATE_SOURCES)}; got {source!r}.")
    if match not in (cand.MATCH_LABEL, cand.MATCH_SUGGESTION):
        raise ValueError(f"match must be {cand.MATCH_LABEL!r} or {cand.MATCH_SUGGESTION!r}.")
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        if state.dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        cols = state.dataset.columns
        class_filter = cand.ClassFilter(class_label, match) if class_label is not None else None
        offset = max(0, int(offset or 0))
        page_size = _top(limit)
        # One more than the page: whether there is a next one.
        limit = offset + page_size + 1
        if source == "consensus":
            if len(state.experiments) < 2:
                raise ValueError("Consensus needs at least two loaded experiments.")
            found = cand.by_consensus(state.dataset.df, list(state.experiments.values()), cols.uuid_col,
                                      cols.label_col, min_agreeing=int(min_agreeing), limit=limit,
                                      class_filter=class_filter)
            name = ""
        else:
            if not experiment:
                raise ValueError(f"source {source!r} needs an experiment.")
            name = _experiment_name(entry, experiment)
            exp = state.experiments[name]
            if source == "all_errors":
                found = cand.all_errors(state.dataset.df, exp, cols.uuid_col, cols.label_col,
                                        class_filter=class_filter)
            else:
                found = cand.by_margin(state.dataset.df, exp, cols.uuid_col, cols.label_col,
                                       min_margin=float(min_margin) if source == "margin" else -np.inf,
                                       limit=limit, confident_errors_only=source == "confident_errors",
                                       class_filter=class_filter)
        workspace = entry.loaded.workspace.id
        rows = [{"uuid": c.uuid, "label": c.label, "suggestion": c.suggestion or None, "score": c.score,
                 "detail": dict(c.detail), "open_url": links.link(workspace, crop=c.uuid, experiment=name)}
                for c in found.candidates[offset:offset + page_size]]
        out = _context(entry, "cleaning")
        out.update(source=source, name=found.name, n_found=len(found), candidates=rows,
                   review_source=found.source, offset=offset,
                   next_offset=offset + len(rows) if offset + len(rows) < len(found) else None)
        if source in ("margin", "confident_errors", "consensus") and len(found) > offset + page_size:
            out["n_found"] = None
            out["n_found_note"] = "more than this page: page on with next_offset"
        if found.note:
            out["note"] = found.note
        if state.split_kind == "train":
            out["note"] = (out.get("note", "") + " This pool is marked train: its predictions are "
                           "in-sample.").strip()
        return _clean(out)


def find_similar(workspace_id: str, experiment: str, uuid: str, k: int = DEFAULT_TOP) -> dict:
    """The crops nearest to one crop in an experiment's embedding space, and
    how many share its label: a crop whose neighbours are mostly another
    class is mislabelled or genuinely ambiguous."""
    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        ensure_embeddings(entry, name)
        context = build_analysis_context(entry.loaded.state, name)
        if context is None:
            raise ValueError(f"Experiment {name!r} has no embeddings attached.")
        found = nearest_neighbours(context["embeddings"], context["uuids"], str(uuid), k=_top(k),
                                   labels=context["labels"])
        if not found and str(uuid) not in set(context["uuids"]):
            raise ValueError(f"No crop {uuid!r} with an embedding in experiment {name!r}.")
        own = context["labels"][list(context["uuids"]).index(str(uuid))]
        workspace = entry.loaded.workspace.id
        neighbours = [{"uuid": n.uuid, "label": n.label, "similarity": n.similarity,
                       "open_url": links.link(workspace, crop=n.uuid, experiment=name)} for n in found]
        same = sum(1 for n in found if str(n.label) == str(own))
        out = _context(entry, "embeddings")
        out.update(experiment=name, uuid=str(uuid), label=own, k=len(found), same_label=same,
                   neighbours=neighbours)
        return _clean(out)


def ensure_embeddings(entry: _Entry, name: str, prototypes: bool = False) -> None:
    """Attach the workspace's embeddings (and prototypes) sidecars to a
    loaded experiment, the first time something needs them."""
    attach_sidecars(entry.loaded.workspace, entry.loaded.state, name, prototypes=prototypes)


# ---- one model, several datasets (core/embedding_compare.py) -------------------

def _comparison_out(workspace) -> dict | None:
    from lookin.core import embedding_compare as ec

    refs, reference = ec.comparison_from_json(workspace.embedding_comparison)
    if not refs:
        return None
    return {"members": [r.to_json() for r in refs], "reference": reference}


def resolve_members(workspace_id: str, members) -> tuple:
    """(refs, reference index, the workspace) from a tool's `members`
    ([{"workspace": id or name, "experiment": name}]), or the workspace's
    saved comparison when none are given."""
    from lookin.core import embedding_compare as ec

    workspace = find_workspace(workspace_id)
    if not members:
        refs, reference = ec.comparison_from_json(workspace.embedding_comparison)
        if not refs:
            raise ValueError(f"Workspace {workspace.label()!r} has no saved comparison of embeddings: give `members` "
                             f"(set_embedding_comparison saves one).")
        return refs, reference, workspace
    refs = []
    for item in members:
        if not isinstance(item, dict) or not item.get("experiment"):
            raise ValueError("Each member is {\"workspace\": id or name, \"experiment\": name}.")
        owner = find_workspace(str(item.get("workspace") or workspace.id))
        ref = ec.MemberRef(owner.id, str(item["experiment"]))
        if ref not in refs:
            refs.append(ref)
    return refs, 0, workspace


def _member_out(member, check) -> dict:
    return {"name": member.name, "workspace_id": member.ref.workspace_id, "experiment": member.ref.experiment,
            "crops": len(member), "same_model_as_reference": check.ok, "prototype_check": check.reason}


def _crop_link(member, row: int) -> str:
    return links.link(member.ref.workspace_id, crop=str(member.uuids[row]), experiment=member.ref.experiment)


def compare_embedding_spaces(workspace_id: str, members=None, reference: int | None = None,
                             sort: str = "coverage", top=DEFAULT_TOP, pairwise: bool = False,
                             probe: bool = False) -> dict:
    """One model's embedding space across several datasets: whether the
    members may be compared (same prototypes), then each one measured
    against the reference."""
    from lookin.core import embedding_compare as ec

    if sort not in ec.CLASS_SORTS:
        raise ValueError(f"sort must be one of {', '.join(ec.CLASS_SORTS)}; got {sort!r}.")
    with _lock:
        refs, saved_reference, workspace = resolve_members(workspace_id, members)
        reference = saved_reference if reference is None else int(reference)
        if not 0 <= reference < len(refs):
            raise ValueError(f"reference must be an index into the {len(refs)} members.")
        loaded, problems = ec.load_members(refs)
        if problems:
            raise ValueError("Some members could not be read: " + " ".join(problems))
        checks = ec.check_members(loaded, reference)
        out = {"workspace_id": workspace.id, "workspace": workspace.label(),
               "open_url": links.link(workspace.id, tab="embcompare"),
               "warnings": [w for m in loaded for w in m.warnings],
               "reference": loaded[reference].name,
               "members": [_member_out(m, c) for m, c in zip(loaded, checks)]}
        problem = ec.comparison_problem(loaded, reference)
        if problem:
            out.update(compared=False, refused=problem)
            return _clean(out)
        top = _top(top)
        pairs = []
        for i, member in enumerate(loaded):
            if i == reference:
                continue
            stats = ec.pair_stats(loaded[reference], member)
            per_class = ec.sorted_classes(stats.per_class, sort)
            pairs.append({
                "member": member.name, "crops_measured": stats.n_other, "reference_crops_measured": stats.n_reference,
                "crops_in_both": stats.n_shared, "domain_auc": stats.domain_auc,
                "coverage": stats.coverage, "coverage_threshold": stats.coverage_threshold,
                "nearest_reference_similarity_median": stats.nn_similarity_other,
                "nearest_reference_similarity_median_inside_reference": stats.nn_similarity_reference,
                "label_agreement": stats.agreement, "label_agreement_inside_reference": stats.agreement_reference,
                "classes_total": len(per_class), "class_sort": sort,
                "classes": [vars(c) for c in per_class[:top]],
                "outside_reference_total": len(stats.outside),
                "outside_reference": [{"uuid": str(member.uuids[r]), "label": member.labels[r] or None,
                                       "nearest_reference_similarity": sim, "open_url": _crop_link(member, r)}
                                      for r, sim in stats.outside[:top]],
                "label_disagreements_total": len(stats.disagreements),
                "label_disagreements": [{"uuid": str(member.uuids[r]), "label": own, "neighbours_label": theirs,
                                         "neighbours_share": share, "open_url": _crop_link(member, r)}
                                        for r, own, theirs, share in stats.disagreements[:top]],
            })
        out.update(compared=True, against_reference=pairs)
        for i, member in enumerate(loaded):
            out["members"][i]["model_accuracy"] = ec.member_accuracy(member)
            if probe:
                result = ec.member_probe(member)
                out["members"][i]["probe_accuracy"] = result.accuracy if result is not None else None
        if pairwise:
            pw = ec.pairwise_stats(loaded)
            out["pairwise"] = {"names": pw.names, "domain_auc": pw.domain_auc.tolist(),
                               "coverage_row_covers_column": pw.coverage.tolist(),
                               "crops_per_member": ec.PAIRWISE_POINTS}
        return _clean(out)


def list_saved_views(workspace_id: str, tab: str = "") -> dict:
    """The views saved in a workspace's Embeddings and Compare embeddings
    tabs (core/view_catalogue.py): what each shows, when it was computed,
    and whether the data changed since."""
    from lookin.core import view_catalogue as vc

    if tab and tab not in vc.TABS:
        raise ValueError(f"tab must be one of {', '.join(vc.TABS)}, or empty for both.")
    w = find_workspace(workspace_id)
    views = []
    for v in vc.list_views(w, tab):
        changed = vc.changed_files(v)
        views.append({"id": v.id, "tab": v.tab, "name": v.name, "created_at": v.created_at, "summary": v.summary,
                      "settings": v.settings, "out_of_date": bool(changed), "changed_files": changed,
                      "positions_only": not v.has_model, "open_url": links.link(w.id, tab=v.tab)})
    return _clean({"workspace_id": w.id, "workspace": w.label(), "count": len(views), "views": views,
                   "warnings": []})


def get_class_separability(workspace_id: str, experiment: str, top=DEFAULT_TOP) -> dict:
    """A linear probe on one experiment's embeddings: how well a linear
    classifier, cross-validated, recovers the labels -- beside the model's
    own accuracy on the same crops -- and the classes it separates worst."""
    from lookin.core.embedding_analysis import linear_probe

    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        ensure_embeddings(entry, name)
        context = build_analysis_context(entry.loaded.state, name)
        if context is None:
            raise ValueError(f"Experiment {name!r} has no embeddings attached.")
        merged = context["merged"]
        predicted = merged["predicted_label"].to_numpy() if "predicted_label" in merged.columns else None
        probe = linear_probe(context["embeddings"], context["labels"], predicted=predicted)
        worst = sorted(probe.per_class, key=lambda c: c.f1)[:_top(top)]
        out = _context(entry, "embeddings")
        out.update(experiment=name, probe_accuracy=probe.accuracy, probe_balanced_accuracy=probe.balanced_accuracy,
                   model_accuracy=probe.model_accuracy, crops=probe.n_points, classes=probe.n_classes,
                   sampled=probe.sampled, classes_left_out=probe.skipped_classes,
                   worst_classes=[vars(c) for c in worst],
                   probe_confusions=[{"true": a, "probe": b, "count": n} for a, b, n in probe.confusions[:_top(top)]])
        return _clean(out)


def find_neighbours_across(workspace_id: str, experiment: str, uuid: str, target_workspace: str,
                           target_experiment: str, k=DEFAULT_TOP) -> dict:
    """The crops of one experiment (target) nearest to a crop of another,
    both of the same model -- refused otherwise."""
    from lookin.core import embedding_compare as ec

    with _lock:
        source = find_workspace(workspace_id)
        target = find_workspace(target_workspace)
        query = ec.load_member(ec.MemberRef(source.id, experiment))
        pool = ec.load_member(ec.MemberRef(target.id, target_experiment))
        check = ec.check_prototypes(query.prototypes, pool.prototypes, query.name, pool.name)
        if not check.ok:
            raise ValueError(f"Not compared: {check.reason}")
        row = query.index_of(uuid)
        found = ec.neighbours_across(query, row, pool, k=_top(k))
        own = query.labels[row] or None
        return _clean({
            "workspace_id": source.id, "uuid": str(uuid), "label": own, "experiment": query.name,
            "searched_in": pool.name, "k": len(found), "same_label": sum(1 for n in found if own and n.label == own),
            "open_url": _crop_link(query, row), "warnings": list(query.warnings) + list(pool.warnings),
            "neighbours": [{"uuid": n.uuid, "label": n.label, "similarity": n.similarity,
                            "open_url": _crop_link(pool, n.index)} for n in found],
        })


# ---- review ------------------------------------------------------------------

def get_review(workspace_id: str, version: str = "") -> dict:
    """The review store of the workspace's dataset: its versions (which one
    is active, which are frozen), and what a version decided."""
    with _lock:
        entry = _entry(workspace_id)
        store = entry.loaded.state.review
        if store is None:
            raise ValueError("This workspace has no dataset loaded, so no review store.")
        chosen = version or store.active_version_id
        if chosen and chosen not in store.versions:
            raise ValueError(f"No review version {chosen!r}. Versions: {', '.join(store.versions) or 'none'}.")
        versions = [{"id": v.version_id, "parent": v.parent or None, "note": v.note, "author": v.author,
                     "created_at": v.created_at, "frozen": store.is_frozen(v.version_id),
                     "own_decisions": store.n_decisions(v.version_id)} for v in store.versions.values()]
        out = _context(entry, "cleaning")
        out.update(active_version=store.active_version_id, versions=versions)
        if chosen:
            out.update(version=chosen, counts=store.counts(chosen), reasons=store.reason_counts(chosen),
                       batches=[{"batch_id": b, "status": status, "crops": n, "at": at}
                                for b, status, n, at in store.batches(chosen)[:20]])
        return _clean(out)


def get_snapshot(snapshot_id: str) -> dict:
    """One saved view: what it is called, its workspace, the view state it
    restores (tab, filters, settings of each tab) and the link that opens it."""
    found = lib.find_snapshot(snapshot_id)
    if found is None:
        raise ValueError(f"No snapshot {snapshot_id!r} in the library.")
    workspace, snapshot = found
    return _clean({"id": snapshot.id, "name": snapshot.name, "description": snapshot.description,
                   "tags": list(snapshot.tags), "workspace_id": workspace.id, "workspace": workspace.label(),
                   "created_at": snapshot.created_at, "updated_at": snapshot.updated_at,
                   "open_url": links.link(snapshot_id=snapshot.id), "view_state": snapshot.view_state})


def get_notes(workspace_id: str) -> dict:
    """The workspace's notes (core/notes.py), as Markdown."""
    from lookin.core import notes as nt

    w = find_workspace(workspace_id)
    text = nt.read(w)
    return _clean({
        "workspace_id": w.id, "workspace": w.label(), "open_url": links.link(w.id, tab="notes"),
        "exists": text is not None, "notes": text or "",
        "warnings": [] if text is not None else ["This workspace has no notes yet: write_notes starts them, "
                                                  "or opening its Notes tab writes the title and a recap."],
    })


# ---- several experiments in one call ------------------------------------------------

_CONTEXT_KEYS = ("workspace_id", "workspace", "open_url", "split", "labels", "review_versions_available", "warnings")


def for_experiments(tool, workspace_id: str, experiment: str = "", experiments: list | None = None, **kwargs) -> dict:
    """`tool` (a one-experiment reading tool) for one experiment, or for
    each of `experiments` -- every experiment of the workspace when the
    list is empty and no experiment is named -- in one answer: the
    workspace's context once, then {"results": {experiment: answer}}."""
    if experiment and not experiments:
        return tool(workspace_id, experiment, **kwargs)
    with _lock:
        entry = _entry(workspace_id)
        names = ([_experiment_name(entry, n) for n in experiments] if experiments
                 else list(entry.loaded.state.experiments))
    if not names:
        raise ValueError("No experiment is loaded in this workspace.")
    results, out = {}, None
    for name in names:
        answer = tool(workspace_id, name, **kwargs)
        if out is None:
            out = {k: answer[k] for k in _CONTEXT_KEYS if k in answer}
        results[name] = {k: v for k, v in answer.items() if k not in _CONTEXT_KEYS}
    out["results"] = results
    return out


# ---- what-if: metrics under hypotheses, writing nothing ----------------------------

RULES_APPLIED = "applied"
RULES_PLAIN = "plain"
RULES_BOTH = "both"
RULE_MODES = (RULES_APPLIED, RULES_PLAIN, RULES_BOTH)


class _ReviewedLabels:
    """Within the tool lock: read the merged frames through the review
    overlay (one version of it) for the time of one answer, then put the
    workspace back as every other tool reads it."""

    def __init__(self, state, on: bool, version: str = ""):
        self.state, self.on, self.version = state, on, version

    def __enter__(self):
        state = self.state
        self.before = (state.use_reviewed_labels, state.review_version_id)
        if self.on:
            if state.review is None or not state.review.versions:
                raise ValueError("This workspace's dataset has no review decisions to read the labels through.")
            if self.version and self.version not in state.review.versions:
                raise ValueError(f"No review version {self.version!r}; available: "
                                 f"{', '.join(sorted(state.review.versions))}.")
            state.use_reviewed_labels = True
            state.review_version_id = self.version or None
        return self

    def __exit__(self, *exc):
        self.state.use_reviewed_labels, self.state.review_version_id = self.before
        return False


def _frame(state, name: str, mode: str = RULES_APPLIED, biases: dict | None = None, where: str = ""):
    """The merged rows of one experiment as asked: with its decision rule
    (as applied), with its scores as read (plain), or with `biases`
    (class label -> bias) instead of any rule; restricted by `where`."""
    exp = state.experiments[name]
    cols = state.dataset.columns
    if biases:
        frame = state.raw_merged(name)
        labels = list(exp.class_labels[: len(exp.score_cols)])
        space, reason = dr.score_space(frame[exp.score_cols].to_numpy())
        if space is None:
            raise ValueError(f"No bias can be applied to {name!r}'s scores: {reason}")
        vector, _left = dr.biases_from_labels(labels, biases)
        frame = dr.apply_to_frame(frame, cols.label_col, exp.score_cols, labels, space, vector)
    elif mode == RULES_PLAIN:
        frame = state.raw_merged(name)
    else:
        frame = state.merged(name)
    if where:
        frame = frame[dsf.query_mask(frame, where).reindex(frame.index, fill_value=False).to_numpy()]
    return frame


def evaluate(workspace_id: str, experiments: list | None = None, biases: dict | None = None,
             decision_rules: str = RULES_APPLIED, where: str = "", reviewed_labels: bool = False,
             review_version: str = "", uncertainty: bool = False, resamples: int = 200) -> dict:
    """Summary metrics of each experiment under hypotheses, without changing
    the workspace: biases tried as a decision rule, with or without the rule
    applied, on a subset of rows, through the review's labels; optionally
    with bootstrap intervals."""
    from lookin.core import uncertainty as un

    if decision_rules not in RULE_MODES:
        raise ValueError(f"decision_rules must be one of {', '.join(RULE_MODES)}; got {decision_rules!r}.")
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        if state.dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        names = [_experiment_name(entry, n) for n in experiments] if experiments else list(state.experiments)
        cols = state.dataset.columns
        rows = []
        with _ReviewedLabels(state, reviewed_labels, review_version):
            for name in names:
                exp = state.experiments[name]
                ruled = bool(exp.decision_rule)
                variants = [(RULES_APPLIED, name)]
                if biases:
                    variants = [("biases", name)]
                elif ruled and decision_rules == RULES_PLAIN:
                    variants = [(RULES_PLAIN, name)]
                elif ruled and decision_rules == RULES_BOTH:
                    variants = [(RULES_APPLIED, name), (RULES_PLAIN, name)]
                for mode, n in variants:
                    frame = _frame(state, n, mode, biases if mode == "biases" else None, where)
                    m = compute_metrics(n, frame, cols.label_col, exp.score_cols, exp.class_labels)
                    row = {"experiment": n, "read_as": ("with the biases given" if mode == "biases" else
                                                        "plain argmax" if mode == RULES_PLAIN or not ruled
                                                        else "with its decision rule"),
                           "n_samples": m.n_samples}
                    row.update({f: getattr(m, f) for f in SUMMARY_FIELDS})
                    if uncertainty and len(frame):
                        problem = un.prepare(frame, cols.label_col, list(exp.score_cols),
                                             list(exp.class_labels[: len(exp.score_cols)]))
                        boot = un.bootstrap(problem, resamples)
                        row["intervals_95"] = {k: [iv.low, iv.high] for k, iv in boot.intervals.items()}
                    rows.append(row)
        out = _context(entry, "metrics")
        if reviewed_labels:
            out["labels"] = f"reviewed ({review_version or 'active version'})"
        out.update(where=where or None, decision_rules=decision_rules if not biases else "biases given",
                   experiments=rows, changed_nothing=True)
        return _clean(out)


# ---- the rows themselves, as files ---------------------------------------------------

def predictions_frame(state, name: str, where: str = "", true_label=None, predicted_label=None,
                      outcome: str = "all", score_of=None, ascending: bool = False, with_scores: bool = True,
                      decision_rules: str = RULES_APPLIED) -> pd.DataFrame:
    """The table export_predictions writes: one row per crop, ranked."""
    from lookin.core import confidence_ranking as cr

    rows = cr.rank_rows(state, name, true_label, predicted_label, outcome, where, score_of, ascending,
                        raw=decision_rules == RULES_PLAIN)
    out = cr.export_frame(state, name, rows, with_scores=with_scores)
    review = state.review
    uuid_col = state.dataset.columns.uuid_col
    if review is not None and review.versions and uuid_col in out:
        decisions = review.effective()
        out["review_status"] = [getattr(decisions.get(str(u)), "status", "") for u in out[uuid_col]]
        out["review_new_label"] = [getattr(decisions.get(str(u)), "new_label", "") for u in out[uuid_col]]
    return out


def export_predictions(workspace_id: str, experiment: str, dest: str = "", where: str = "",
                       true_label: str | None = None, predicted_label: str | None = None, outcome: str = "all",
                       score_of: str | None = None, ascending: bool = False, with_scores: bool = True,
                       decision_rules: str = RULES_APPLIED) -> dict:
    """Every crop of one experiment as a CSV: rank, uuid, crop, true label,
    prediction, confidence, the ranked score, correct, review status, the
    dataset's metadata and (with_scores) every class's score."""
    from lookin.core import agent_outputs as outputs
    from lookin.core.export_names import export_name

    if decision_rules not in (RULES_APPLIED, RULES_PLAIN):
        raise ValueError("decision_rules must be 'applied' or 'plain' for an export.")
    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        state = entry.loaded.state
        table = predictions_frame(state, name, where, true_label, predicted_label, outcome, score_of, ascending,
                                  with_scores, decision_rules)
        path = outputs.destination(dest, export_name(entry.loaded.workspace.label(), name, "predictions", ext="csv"))
        table.to_csv(path, index=False)
        out = _context(entry, "confidence")
        out.update(outputs.file_answer(path), experiment=name, rows=len(table), columns=list(table.columns))
        return _clean(out)


def export_embeddings(workspace_id: str, experiment: str, dest: str = "", where: str = "",
                      sample: int | None = None, seed: int = 0) -> dict:
    """One experiment's embeddings as an .npz: uuid, embeddings (N, D),
    label, predicted_label, confidence -- the evaluated rows that have one,
    optionally restricted by `where` and sampled."""
    from lookin.core import agent_outputs as outputs
    from lookin.core.export_names import export_name

    with _lock:
        entry = _entry(workspace_id)
        name = _experiment_name(entry, experiment)
        ensure_embeddings(entry, name)
        state = entry.loaded.state
        exp = state.experiments[name]
        if exp.embeddings is None:
            raise ValueError(f"Experiment {name!r} has no embeddings sidecar.")
        cols = state.dataset.columns
        frame = _frame(state, name, where=where)
        emb, mask = exp.aligned_embeddings(frame, cols.uuid_col)
        frame = frame[mask]
        emb = emb[mask] if len(mask) else emb
        if sample and len(frame) > int(sample):
            pick = np.sort(np.random.default_rng(seed).choice(len(frame), int(sample), replace=False))
            frame, emb = frame.iloc[pick], emb[pick]
        path = outputs.destination(dest, export_name(entry.loaded.workspace.label(), name, "embeddings", ext="npz"))
        # Fixed-width text, not object arrays: readable with allow_pickle=False.
        np.savez_compressed(path, uuid=np.asarray(frame[cols.uuid_col].astype(str).tolist(), dtype=str),
                            embeddings=emb,
                            label=np.asarray(frame[cols.label_col].astype(str).tolist(), dtype=str),
                            predicted_label=np.asarray(frame["predicted_label"].astype(str).tolist(), dtype=str),
                            confidence=frame["predicted_score"].to_numpy(dtype=np.float32))
        out = _context(entry, "embeddings")
        out.update(outputs.file_answer(path), experiment=name, rows=int(len(frame)),
                   dimensions=int(emb.shape[1]) if emb.ndim == 2 else 0,
                   arrays=["uuid", "embeddings", "label", "predicted_label", "confidence"])
        return _clean(out)


# ---- uncertainty ------------------------------------------------------------------

def get_metric_uncertainty(workspace_id: str, experiments: list | None = None, resamples: int = 200,
                           cluster_column: str = "", with_ranking: bool = False, explain: str = "",
                           metric: str = "macro_f1", split_column: str = "", where: str = "",
                           top: int = DEFAULT_TOP) -> dict:
    """Bootstrap intervals of each experiment's metrics and, for the
    experiment named in `explain`, where the noise comes from: classes,
    crops (jackknife influence), values of `split_column`, and the spread
    across the runs of an experiment group."""
    from lookin.core import uncertainty as un

    if metric not in un.DECOMPOSABLE:
        raise ValueError(f"metric must be one of {', '.join(un.DECOMPOSABLE)}; got {metric!r}.")
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        if state.dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        cols = state.dataset.columns
        names = [_experiment_name(entry, n) for n in experiments] if experiments else list(state.experiments)
        explain = _experiment_name(entry, explain) if explain else ""
        if explain and explain not in names:
            names.append(explain)
        rows, kept = [], {}
        for name in names:
            exp = state.experiments[name]
            frame = _frame(state, name, where=where)
            if cluster_column and cluster_column not in frame:
                raise ValueError(f"No column {cluster_column!r} in the dataset.")
            problem = un.prepare(frame, cols.label_col, list(exp.score_cols),
                                 list(exp.class_labels[: len(exp.score_cols)]), uuid_col=cols.uuid_col or "",
                                 with_scores=with_ranking)
            boot = un.bootstrap(problem, resamples,
                                clusters=frame[cluster_column].to_numpy() if cluster_column else None,
                                cluster_col=cluster_column, with_ranking=with_ranking)
            row = {"experiment": name, "n_rows": boot.n_rows, "resamples": boot.resamples,
                   "metrics": {k: iv.as_dict() for k, iv in boot.intervals.items()}}
            if cluster_column:
                row["n_groups"] = boot.n_clusters
                row["design_effect"] = {k: boot.design_effect(k) for k in boot.intervals}
            rows.append(row)
            kept[name] = (problem, boot, frame)
        out = _context(entry, "metrics")
        out.update(where=where or None, cluster_column=cluster_column or None, level=0.95, experiments=rows)
        spread = un.replicate_spread({n: {k: iv.value for k, iv in b.intervals.items()}
                                      for n, (_p, b, _f) in kept.items()}, state.groups)
        if spread:
            out["across_runs_of_a_group"] = spread
        if explain:
            problem, boot, frame = kept[explain]
            shares = un.class_shares(problem, boot, metric).head(_top(top))
            infl = un.influence(problem, metric)
            order = np.argsort(-np.abs(infl), kind="stable")[:_top(top)]
            wid = entry.loaded.workspace.id
            crops = []
            for i in order:
                uuid = str(problem.uuids[i]) if problem.uuids is not None else None
                crops.append({"uuid": uuid,
                              "label": problem.labels[problem.t[i]] if problem.t[i] >= 0 else None,
                              "predicted_label": problem.labels[problem.p[i]] if problem.p[i] >= 0 else None,
                              "effect": float(infl[i]),
                              "open_url": links.link(wid, crop=uuid, experiment=explain) if uuid else None})
            noise = {"experiment": explain, "metric": metric,
                     "classes": shares.to_dict(orient="records"), "crops": crops}
            if split_column:
                if split_column not in frame:
                    raise ValueError(f"No column {split_column!r} in the dataset.")
                split = un.column_shares(problem, frame[split_column].to_numpy(), metric,
                                         resamples=max(un.MIN_RESAMPLES, boot.resamples // 2))
                noise["by_" + "column"] = {"column": split_column, "values": split.head(_top(top)).to_dict(orient="records"),
                                           "values_not_measured": split.attrs.get("not_measured", 0)}
            out["where_the_noise_comes_from"] = noise
        return _clean(out)


# ---- two experiments, with significance -------------------------------------------

COMPARE_SORTS = ("churn", "net", "regressions", "fixes")
VERDICT_WITHIN_NOISE = "within_sampling_noise"
VERDICT_SAMPLING_ONLY = "resolved_sampling_only"
VERDICT_BELOW_FLOOR = "below_noise_floor"
VERDICT_RESOLVED = "resolved"


def compare_experiments_detailed(workspace_id: str, baseline: str, candidate: str, top: int = DEFAULT_TOP,
                                 offset: int = 0, where: str = "", significance: bool = True,
                                 resamples: int = 200, cluster_column: str = "", sort: str = "churn") -> dict:
    """compare_experiments with what it takes to decide: intervals on both
    accuracies, the paired bootstrap of every metric's change, McNemar on
    the fixes and regressions, per-class churn, the crops that moved
    between cells, the noise across runs when replicates exist, and a
    verdict."""
    from lookin.core import uncertainty as un

    if sort not in COMPARE_SORTS:
        raise ValueError(f"sort must be one of {', '.join(COMPARE_SORTS)}; got {sort!r}.")
    with _lock:
        entry = _entry(workspace_id)
        baseline = _experiment_name(entry, baseline)
        candidate = _experiment_name(entry, candidate)
        state = entry.loaded.state
        cols = state.dataset.columns
        joined = cmp.build_comparison(state, baseline, candidate)
        if where:
            keep = set(_frame(state, baseline, where=where)[cols.uuid_col].astype(str))
            joined = joined[joined[cols.uuid_col].astype(str).isin(keep)]
        n = len(joined)
        fixes = int((joined[cmp.COL_OUTCOME] == cmp.OUTCOME_FIX).sum())
        regressions = int((joined[cmp.COL_OUTCOME] == cmp.OUTCOME_REGRESSION).sum())
        right_a = int(((joined[cmp.COL_PRED_A] == joined[cmp.COL_TRUE])).sum())
        right_b = int(((joined[cmp.COL_PRED_B] == joined[cmp.COL_TRUE])).sum())
        labels = sorted(set(joined[cmp.COL_TRUE].dropna()) | set(joined[cmp.COL_PRED_A].dropna())
                        | set(joined[cmp.COL_PRED_B].dropna()), key=str)
        out = _context(entry, "compare")
        if where:
            out["warnings"].append(f"Restricted to the {n:,} common crops where {where}.")
        diff_common = cmp.compare_experiments(state, baseline, candidate)
        if diff_common.n_baseline_only or diff_common.n_candidate_only:
            out["warnings"].append(
                f"The two experiments do not cover the same crops: {diff_common.n_baseline_only:,} only in "
                f"{baseline!r}, {diff_common.n_candidate_only:,} only in {candidate!r}. Everything here is on "
                f"the {diff_common.n_common:,} common ones.")

        def wilson(k):
            low, high = sl.wilson_interval(k, n)
            return {"value": k / n if n else None, "wilson_low": low, "wilson_high": high}

        acc_delta = {"value": (right_b - right_a) / n if n else None, "fixes": fixes, "regressions": regressions,
                     "mcnemar_p": un.mcnemar_p(fixes, regressions)}
        deltas = {}
        if significance and n:
            clusters = None
            if cluster_column:
                frame = state.dataset.df.set_index(cols.uuid_col)
                if cluster_column not in frame:
                    raise ValueError(f"No column {cluster_column!r} in the dataset.")
                clusters = frame[cluster_column].reindex(joined[cols.uuid_col]).to_numpy()
            paired = un.paired_bootstrap(joined[cmp.COL_TRUE].to_numpy(), joined[cmp.COL_PRED_A].to_numpy(),
                                         joined[cmp.COL_PRED_B].to_numpy(), labels, resamples, clusters=clusters)
            acc_delta["paired_bootstrap_95"] = [paired[un.M_ACCURACY]["low"], paired[un.M_ACCURACY]["high"]]
            deltas = {m: {"value": v["value"], "low": v["low"], "high": v["high"],
                          "p_not_positive": v["p_not_positive"], "baseline": v["baseline"],
                          "candidate": v["candidate"]}
                      for m, v in paired.items() if m != un.M_ACCURACY}
        # AP on the common rows, per experiment (a point value: no interval).
        common = set(joined[cols.uuid_col].astype(str))
        ap = {}
        for role, name in (("baseline", baseline), ("candidate", candidate)):
            exp = state.experiments[name]
            frame = state.merged(name)
            frame = frame[frame[cols.uuid_col].astype(str).isin(common)]
            ap[role] = compute_metrics(name, frame, cols.label_col, exp.score_cols, exp.class_labels)
        deltas["macro_avg_precision"] = {"value": ap["candidate"].macro_avg_precision - ap["baseline"].macro_avg_precision,
                                         "baseline": ap["baseline"].macro_avg_precision,
                                         "candidate": ap["candidate"].macro_avg_precision,
                                         "note": "point value on the common crops; no interval"}
        ap_b = ap["baseline"].per_class.set_index("label")["average_precision"]
        ap_c = ap["candidate"].per_class.set_index("label")["average_precision"]

        per_class = cmp.per_class_change(joined, labels)
        per_class["churn"] = per_class["fixes"] + per_class["regressions"]
        per_class = per_class[per_class["churn"] > 0]
        key = {"churn": per_class["churn"], "net": per_class["net"].abs(),
               "regressions": per_class["regressions"], "fixes": per_class["fixes"]}[sort]
        per_class = per_class.loc[key.sort_values(ascending=False, kind="stable").index]
        # Noise across runs: the spread of macro F1 over an experiment group's members.
        floor = None
        values = {}
        for name in state.experiments:
            m = _metrics(entry, name)
            values[name] = {k: getattr(m, k) for k in un.COUNT_METRICS}
        spread = [s for s in un.replicate_spread(values, state.groups)
                  if baseline in s["members"] or candidate in s["members"]]
        if spread:
            floor = {s["group"]: {"n_replicates": len(s["members"]),
                                  **{m: v["sd"] for m, v in s["metrics"].items()}} for s in spread}
        sd_f1 = max((v.get(un.M_MACRO_F1, 0.0) for v in (floor or {}).values()), default=0.0)
        rows = []
        page = per_class.iloc[int(offset): int(offset) + _top(top)]
        for r in page.itertuples():
            item = {"label": r.label, "support": int(r.support), "fixes": int(r.fixes),
                    "regressions": int(r.regressions), "net": int(r.net), "churn": int(r.churn),
                    "mcnemar_p": un.mcnemar_p(int(r.fixes), int(r.regressions))}
            if r.label in ap_b.index and r.label in ap_c.index:
                item["ap_delta"] = float(ap_c[r.label] - ap_b[r.label])
            rows.append(item)
        moved = joined[joined[cmp.COL_PRED_A] != joined[cmp.COL_PRED_B]]
        pairs = (moved.groupby([cmp.COL_TRUE, cmp.COL_PRED_A, cmp.COL_PRED_B]).size()
                 .sort_values(ascending=False).head(_top(top)))
        moved_pairs = [{"true": t, "from": a, "to": b, "n": int(c)} for (t, a, b), c in pairs.items()]
        moved_in = moved.groupby([cmp.COL_TRUE, cmp.COL_PRED_B]).size()
        moved_out = moved.groupby([cmp.COL_TRUE, cmp.COL_PRED_A]).size()
        cells = (pd.DataFrame({"moved_in": moved_in, "moved_out": moved_out}).fillna(0).astype(int))
        cells["gross"] = cells["moved_in"] + cells["moved_out"]
        cells = cells.sort_values("gross", ascending=False).head(_top(top))
        moved_cells = [{"true": t, "predicted": p, "moved_in": int(r.moved_in), "moved_out": int(r.moved_out),
                        "net": int(r.moved_in - r.moved_out)} for (t, p), r in cells.iterrows()]
        # The verdict, on macro F1 when the paired bootstrap ran, else accuracy (McNemar).
        if deltas.get(un.M_MACRO_F1, {}).get("low") is not None and significance:
            d = deltas[un.M_MACRO_F1]
            excludes_zero = d["low"] > 0 or d["high"] < 0
            value = d["value"]
        else:
            excludes_zero = acc_delta["mcnemar_p"] < 0.05
            value = acc_delta["value"] or 0.0
        if not excludes_zero:
            verdict = VERDICT_WITHIN_NOISE
        elif floor is None:
            verdict = VERDICT_SAMPLING_ONLY
        elif abs(value) < 2 * sd_f1:
            verdict = VERDICT_BELOW_FLOOR
        else:
            verdict = VERDICT_RESOLVED
        for name in (baseline, candidate):
            if state.experiments[name].decision_rule:
                out["warnings"].append(f"{name!r} is read with its decision rule applied.")
        out.update(
            baseline=baseline, candidate=candidate, n_common=n,
            baseline_accuracy=wilson(right_a), candidate_accuracy=wilson(right_b),
            accuracy_delta=acc_delta, deltas=deltas,
            per_class_change=rows, n_classes_changed=len(per_class), sorted_by=sort, offset=int(offset),
            next_offset=int(offset) + len(rows) if int(offset) + len(rows) < len(per_class) else None,
            moved_pairs=moved_pairs, moved_cells=moved_cells, n_prediction_changed=int(len(moved)),
            noise_floor=floor, verdict=verdict,
            verdict_means={
                VERDICT_WITHIN_NOISE: "the paired interval of the change includes 0: these rows cannot tell the two apart",
                VERDICT_SAMPLING_ONLY: "beyond the sampling noise of these rows; no repeated runs to measure the training noise",
                VERDICT_BELOW_FLOOR: "beyond the sampling noise, but smaller than twice the spread across repeated runs",
                VERDICT_RESOLVED: "beyond both the sampling noise and the spread across repeated runs",
            }[verdict],
        )
        return _clean(out)


# ---- notes of the whole library (core/wiki.py) ---------------------------------------

def list_notes(query: str = "", top: int = MAX_TOP) -> dict:
    """The library's pages and every workspace's notes: key, title, kind,
    last change, size; filtered by words of `query`."""
    from lookin.core import wiki

    notes = wiki.list_pages() + wiki.list_workspace_notes(with_empty=False)
    words = query.lower().split()
    if words:
        notes = [n for n in notes if all(w in f"{n.title} {n.id} {n.text or ''}".lower() for w in words)]
    rows = [{"key": n.key, "kind": "library page" if n.kind == wiki.KIND_PAGE else "workspace notes",
             "title": n.title, "modified": datetime.fromtimestamp(n.modified, timezone.utc).isoformat(timespec="seconds")
             if n.modified else None, "characters": len(n.text or "")} for n in notes[:_top(top)]]
    return _clean({"notes": rows, "n_notes": len(notes),
                   "how_to_refer": "In a note, [[ws:<workspace id or name>]] or [[page:<page id>]] links to another "
                                   "note; the same with ! in front, alone on its line, includes it.",
                   "open_url": links.link(), "warnings": []})


def read_note(key: str, expand: bool = True) -> dict:
    """One note by its key ("page:<id>" or "ws:<workspace id or name>"):
    its Markdown (with its inclusions written out when `expand`), the
    notes it points at and the ones pointing at it."""
    from lookin.core import wiki

    kind, _, ref = str(key).partition(":")
    if kind not in wiki.KINDS:
        raise ValueError("key must be 'page:<page id>' or 'ws:<workspace id or name>'.")
    note = wiki.resolve(kind, ref)
    if note is None:
        raise ValueError(f"No note {key!r}. list_notes lists them.")
    text = note.text or ""
    return _clean({
        "key": note.key, "title": note.title, "exists": note.text is not None,
        "markdown": wiki.expanded_markdown(text, _seen=(note.key,)) if expand else text,
        "references": [{"key": f"{k}:{r}", "included": inc} for k, r, inc in wiki.references(text)],
        "pointed_at_by": [{"key": n.key, "title": n.title, "included": inc} for n, inc in wiki.backlinks(note.key)],
        "open_url": links.link(note.id, tab="notes") if kind == wiki.KIND_WORKSPACE else links.link(),
        "warnings": [],
    })


# ---- export to Scope (core/detection_export.py) ------------------------------------------

def _scope_spec(pool: str, out_root: str, name: str, tree: str, extension: str, id_column: str,
                split_column: str, split_value: str, mode: str, background: list | None,
                mapping: dict | None, mapping_csv: str, decimals: int, abspaths_prefix: str):
    from lookin.core import detection_export as de

    targets, bg = dict(mapping or {}), list(background or [])
    if mapping_csv:
        from_file, bg_file = de.read_mapping_csv(mapping_csv)
        targets = {**from_file, **targets}
        bg = sorted(set(bg) | set(bg_file))
    return de.ExportSpec(pool_path=pool, out_root=out_root, name=name, tree_path=tree,
                         extension=extension or de.DEFAULT_EXTENSION, id_column=id_column or "uuid",
                         split_column=split_column, split_value=split_value, mode=mode,
                         background=tuple(bg), targets=targets, decimals=decimals,
                         abspaths_prefix=abspaths_prefix)


def _scope_out(entry, plan, result=None) -> dict:
    from lookin.core import detection_export as de

    out = _context(entry, "scope")
    out["warnings"] += list(plan.warnings)
    summary = plan.summary
    out.update(
        experiment=plan.experiment, mode=plan.spec.mode, score_meaning=de.score_meaning(plan.spec.mode),
        can_write=plan.ok, blocking=plan.blocking or None, notes=plan.notes or None,
        written_columns=plan.columns or None,
        background_classes=list(plan.mapping.background) if plan.mapping else None,
        class_mapping=dict(plan.mapping.targets) if plan.mapping else None,
        counts=plan.counts or None, folder=str(plan.folder), file_list=str(plan.list_path),
        decision_rule=bool(plan.rule),
        decisions=None if summary is None else {
            "rows": summary.rows, "note": summary.note,
            "as_the_rule_decides": {"accuracy": summary.accuracy_lookin, "macro_f1": summary.macro_f1_lookin},
            "as_scope_reads_it": {"accuracy": summary.accuracy_delivered, "macro_f1": summary.macro_f1_delivered},
        })
    if result is not None:
        out.update(written=True, verified=result.verified, problems_after_writing=result.problems or None,
                   files=result.files, lines=result.lines, rounding_ties=result.rounding_ties or None)
    return _clean(out)


def check_scope_export(workspace_id: str, experiment: str, pool: str, out_root: str = "", name: str = "",
                       tree: str = "", extension: str = ".out", id_column: str = "uuid", split_column: str = "",
                       split_value: str = "", mode: str = "classes_only", background: list | None = None,
                       mapping: dict | None = None, mapping_csv: str = "", decimals: int = 4,
                       abspaths_prefix: str = "") -> dict:
    """The Export to Scope tab's Check: plan the export and write nothing."""
    from lookin.core import detection_export as de

    with _lock:
        entry = _entry(workspace_id)
        exp_name = _experiment_name(entry, experiment)
        spec = _scope_spec(pool, out_root, name or exp_name, tree, extension, id_column, split_column, split_value,
                           mode, background, mapping, mapping_csv, decimals, abspaths_prefix)
        plan, _ = de.export_experiment(entry.loaded.state, exp_name, spec, write=False)
        return _scope_out(entry, plan)


def export_to_scope(workspace_id: str, experiment: str, pool: str, out_root: str, name: str = "",
                    tree: str = "", extension: str = ".out", id_column: str = "uuid", split_column: str = "",
                    split_value: str = "", mode: str = "classes_only", background: list | None = None,
                    mapping: dict | None = None, mapping_csv: str = "", decimals: int = 4,
                    abspaths_prefix: str = "") -> dict:
    """The Export to Scope tab's Write: plan, and write when nothing blocks.
    Refuses (raises) with every reason when something does."""
    from lookin.core import detection_export as de

    with _lock:
        entry = _entry(workspace_id)
        exp_name = _experiment_name(entry, experiment)
        spec = _scope_spec(pool, out_root, name or exp_name, tree, extension, id_column, split_column, split_value,
                           mode, background, mapping, mapping_csv, decimals, abspaths_prefix)
        plan, _ = de.export_experiment(entry.loaded.state, exp_name, spec, write=False)
        if plan.blocking:
            raise ValueError("Nothing was written. " + " ".join(plan.blocking))
        result = de.write_export(plan)
        return _scope_out(entry, plan, result)


def compare_several_experiments(workspace_id: str, experiments: list | None = None, crops: str = "",
                                top: int = DEFAULT_TOP, offset: int = 0, baseline: str = "",
                                resamples: int = 200) -> dict:
    """The Compare tab's "Several experiments": per crop, which experiments
    get it right; what every one gets right or wrong, what only one does,
    the shared errors, the classes all get wrong -- and, with `crops`, the
    crops of one group or pattern."""
    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        if state.dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        if experiments:
            names = [_experiment_name(entry, n) for n in dict.fromkeys(experiments)]
        else:
            names = list(state.experiments)[:mc.MAX_EXPERIMENTS]
        joined = mc.build(state, names)
        diff = mc.compare(state, names, joined=joined)
        cols = state.dataset.columns
        out = _context(entry, "compare")
        if not experiments and len(state.experiments) > mc.MAX_EXPERIMENTS:
            out["warnings"].append(f"The workspace has {len(state.experiments)} experiments; the first "
                                   f"{mc.MAX_EXPERIMENTS} are compared. Name them with `experiments`.")
        if diff.n_duplicates:
            out["warnings"].append(f"{diff.n_duplicates:,} row(s) repeat a uuid already seen in the same experiment "
                                   f"and were left out: each crop counts once, with its first row.")
        if diff.n_excluded:
            out["warnings"].append(f"{diff.n_excluded:,} crop(s) are covered by some experiments only and left "
                                   f"out: everything here is on the {diff.n_common:,} every experiment covers.")
        n = len(names)
        patterns = []
        for r in diff.patterns.head(_top(top)).itertuples():
            patterns.append({"pattern": r.pattern, "right_in": [names[i] for i, ch in enumerate(r.pattern) if ch == "1"],
                             "n": int(r.count), "share": float(r.share)})
        per_class = [{"label": r.label, "n": int(r.n), "all_right": int(r.all_right), "mixed": int(r.mixed),
                      "all_wrong": int(r.all_wrong), "at_least_one_right": float(r.oracle)}
                     for r in diff.per_class.head(_top(top)).itertuples()]
        out.update(
            experiments=names, n_common=diff.n_common,
            pattern_means=("one character per experiment, in the order of `experiments`: 1 = right, 0 = wrong"),
            groups=diff.groups,
            groups_mean={mc.GROUP_ALL_RIGHT: "every experiment right", mc.GROUP_MIXED: "some right, some wrong",
                         mc.GROUP_ALL_WRONG_SAME: "every experiment wrong, all predicting the same class -- "
                                                  "the likeliest labelling errors",
                         mc.GROUP_ALL_WRONG_SPLIT: "every experiment wrong, in different ways"},
            per_experiment=[{"experiment": name, "accuracy": diff.accuracy[name], "only_it_right": diff.only_right[name],
                             "only_it_wrong": diff.only_wrong[name]} for name in names],
            at_least_one_right=diff.oracle_accuracy, plurality_vote_accuracy=diff.majority_accuracy,
            patterns=patterns, n_patterns=len(diff.patterns),
            shared_errors={a: {b: int(diff.shared_errors.loc[a, b]) for b in names} for a in names},
            per_class_worst_first=per_class,
        )
        if baseline:
            out["against_baseline"] = _against_out(mc.against_baseline(joined, names, _experiment_name(entry, baseline),
                                                                       resamples=resamples))
        if crops:
            if crops in mc.GROUPS:
                rows = mc.rows_for_group(joined, crops)
            elif len(crops) == n and set(crops) <= {"0", "1"}:
                rows = mc.rows_for_pattern(joined, crops)
            else:
                raise ValueError(f"crops must be one of {', '.join(mc.GROUPS)} or a pattern of {n} characters "
                                 f"0/1 (one per experiment, 1 = right); got {crops!r}.")
            offset = max(0, int(offset or 0))
            page = rows.iloc[offset: offset + _top(top)]
            items = []
            for _, r in page.iterrows():
                items.append({"uuid": r[cols.uuid_col], "label": r[mc.COL_TRUE], "crop": r[cols.crop_col],
                              "predictions": {name: {"predicted_label": r[mc.pred_col(i)],
                                                     "confidence": r[mc.score_col(i)]} for i, name in enumerate(names)},
                              "plurality_vote": r[mc.COL_MAJORITY],
                              "open_url": links.link(entry.loaded.workspace.id, crop=str(r[cols.uuid_col]))})
            out.update(crops_of=crops, n_crops=len(rows), offset=offset,
                       next_offset=offset + len(items) if offset + len(items) < len(rows) else None, crops=items)
        return _clean(out)


def list_run_selections() -> dict:
    """The MLflow run selections saved in the runs dialog (personal,
    home_view.json)."""
    from lookin.core.home_config import HomeConfig

    return {"selections": [{"name": s["name"], "runs": s["runs"]} for s in HomeConfig().selections]}


def _against_out(a: dict) -> dict:
    """multi_comparison.against_baseline as an answer: per candidate, each
    metric's change with its interval and p_not_positive."""
    return {"baseline": a["baseline"], "resamples": a["resamples"],
            "candidates": {name: {m: {k: v[k] for k in ("value", "low", "high", "p_not_positive", "baseline", "candidate")
                                      if k in v} for m, v in c.items()} for name, c in a["candidates"].items()},
            "best_share": a["best_share"], "best_share_of": a["best_metric"],
            "best_share_means": "share of resamples where each experiment, baseline included, has the highest "
                                + a["best_metric"] + " -- how settled the ranking is"}


def compare_candidates(workspace_id: str, baseline: str, candidates: list, where: str = "",
                       resamples: int = 200, cluster_column: str = "") -> dict:
    """Several candidates against one baseline, on the crops they all cover,
    every model scored on the same resamples: intervals comparable across
    candidates, the share of resamples each is best, and the noise across
    repeated runs computed once."""
    from lookin.core import uncertainty as un

    with _lock:
        entry = _entry(workspace_id)
        state = entry.loaded.state
        if state.dataset is None:
            raise ValueError("This workspace has no dataset loaded.")
        cols = state.dataset.columns
        base = _experiment_name(entry, baseline)
        cands = [n for n in dict.fromkeys(_experiment_name(entry, c) for c in candidates) if n != base]
        if not cands:
            raise ValueError("Give at least one candidate other than the baseline.")
        if len(cands) + 1 > mc.MAX_EXPERIMENTS:
            raise ValueError(f"At most {mc.MAX_EXPERIMENTS - 1} candidates.")
        names = [base] + cands
        joined = mc.build(state, names)
        out = _context(entry, "compare")
        if where:
            keep = set(_frame(state, base, where=where)[cols.uuid_col].astype(str))
            joined = joined[joined[cols.uuid_col].astype(str).isin(keep)].reset_index(drop=True)
            out["warnings"].append(f"Restricted to the {len(joined):,} common crops where {where}.")
        clusters = None
        if cluster_column:
            frame = state.dataset.df.set_index(cols.uuid_col)
            if cluster_column not in frame:
                raise ValueError(f"No column {cluster_column!r} in the dataset.")
            clusters = frame[cluster_column].reindex(joined[cols.uuid_col]).to_numpy()
        a = mc.against_baseline(joined, names, base, resamples=resamples, clusters=clusters)
        values = {}
        for name in state.experiments:
            m = _metrics(entry, name)
            values[name] = {k: getattr(m, k) for k in un.COUNT_METRICS}
        spread = [s for s in un.replicate_spread(values, state.groups) if set(s["members"]) & set(names)]
        floor = ({s["group"]: {"n_replicates": len(s["members"]), **{m: v["sd"] for m, v in s["metrics"].items()}}
                  for s in spread} or None)
        out.update(n_common=len(joined), **_against_out(a), noise_floor=floor,
                   noise_floor_means=("the spread (sd) of each metric across the runs of an experiment group holding "
                                      "one of these experiments: a change smaller than about twice it is within the "
                                      "training noise, whatever its interval says") if floor else None)
        return _clean(out)


CHECKPOINT_SUFFIXES = (".ckpt", ".pt", ".pth", ".safetensors", ".onnx")
# Params shown by default: the ones that say which data a run saw.
RUN_PARAM_HINTS = ("csv", "dataset", "data", "label", "split", "class")


def get_run_config(run_ids: list, server: str | None = None, params_matching: list | None = None,
                   checkpoints: bool = True) -> dict:
    """What a run was: its dataset CSV (the param the Home page reads it
    from) and that file in the shared dataset folders if it is there,
    the params about data and labels, the results CSVs and checkpoints it
    logged, and where TrainHub shows it. With several runs, which of them
    share a dataset."""
    from lookin.core.datasets.index import DatasetIndex
    from lookin.core.home_config import HomeConfig

    ids = [str(r).strip() for r in run_ids or [] if str(r).strip()]
    if not ids:
        raise ValueError("Give at least one MLflow run id.")
    uri = _server_for_run(server)
    param_key = HomeConfig(fallback_uri=mlf.default_tracking_uri()).dataset_param
    hints = [h.lower() for h in (params_matching or RUN_PARAM_HINTS)]
    index = DatasetIndex.get()
    index.ensure_scanned()
    runs, problems = {}, {}
    for run_id in ids:
        try:
            run = mlf.get_run(uri, run_id)
        except mlf.MlflowError as ex:
            problems[run_id] = str(ex)
            continue
        dataset = workspace_sources.dataset_of_run(run, param_key)
        entry = {"run_name": run.run_name, "status": run.status, "experiment_id": run.experiment_id,
                 "started": _ms_to_iso(run.start_time), "user": run.user, "git_commit": run.git_commit or None,
                 "dataset_param": param_key, "dataset_csv": dataset or None}
        if dataset:
            found = index.find(dataset) or index.find(Path(dataset).name)
            if found is not None:
                prof_ = index.profile_of(found.path)
                entry["dataset_here"] = {"path": found.path, "relative_path": found.relative(),
                                         "content_hash": (prof_ or {}).get("hash") or index.hash_of(found.path) or None,
                                         "rows": (prof_ or {}).get("rows"),
                                         "same_path": found.path == dataset,
                                         "open_url": links.dataset_link(found.path)}
            else:
                entry["dataset_here"] = None
        else:
            entry["warnings"] = [f"The run has no {param_key!r} param: which CSV it used is not recorded where Lookin "
                                 f"reads it (the Home page's dataset param setting)."]
        entry["params"] = {k: v for k, v in sorted((run.params or {}).items())
                           if any(h in k.lower() for h in hints)}
        entry["params_total"] = len(run.params or {})
        try:
            csvs, npzs = mlf.list_csv_and_npz_artifacts(uri, run_id)
            entry["results_csvs"] = [a.path for a in csvs]
            entry["npz"] = [a.path for a in npzs]
            if checkpoints:
                found_ck = mlf.list_artifacts_by_suffix(uri, run_id, CHECKPOINT_SUFFIXES)
                ck = [a.path for files in found_ck.values() for a in files]
                entry["checkpoint_artifacts"] = ck
        except mlf.MlflowError as ex:
            entry["artifacts_error"] = str(ex)
        trainhub = _trainhub_links(run_id)
        entry["trainhub"] = trainhub
        if checkpoints:
            entry["has_checkpoint"] = bool(entry.get("checkpoint_artifacts")) or any(
                t.get("kind") == "checkpoint_run" for t in trainhub)
        runs[run_id] = entry
    out = {"server": uri, "runs": runs}
    if problems:
        out["not_found"] = problems
    if len(runs) > 1:
        by_data: dict = {}
        for run_id, e in runs.items():
            here = e.get("dataset_here") or {}
            key = here.get("content_hash") or e.get("dataset_csv") or "(not recorded)"
            by_data.setdefault(key, []).append(run_id)
        out["runs_by_dataset"] = [{"dataset": k, "runs": v} for k, v in by_data.items()]
        out["runs_by_dataset_means"] = ("runs grouped by the content hash of their dataset CSV when the file is in the "
                                        "shared folders, else by the CSV path the run recorded: one group means the "
                                        "same dataset file -- the evaluated rows also depend on each run's split")
    return _clean(out)
