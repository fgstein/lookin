"""What the Home page shows: one JSON file per user, meant to be edited.

    ~/.config/lookin/home_view.json

The Home page writes it whenever the user shows, hides or filters something,
and reads it back whenever it changes on disk -- so editing it by hand (or
from the in-app editor) and clicking in the UI are two ways of changing the
same thing. Per user, never per workspace: which runs someone wants to see
is theirs, and a shared file would have colleagues hiding each other's.

The shape, with every key optional::

    {
      "servers": [{"name": "lab", "uri": "http://mlflow.lab:5000"}],
      "dataset_param": "datamodule/configs/database/csv_path",
      "experiments": {
        "http://mlflow.lab:5000": {"shown": ["cls-v3"], "hidden": ["Default"]}
      },
      "runs": {
        "hidden": [{"uri": "...", "run_id": "...", "name": "..."}],
        "show_unsuccessful": false,
        "search": "",
        "filter": "",
        "grouping": "by_run"
      },
      "columns": [{"key": "params.backbone", "label": "backbone"},
                  {"key": "metrics.val_acc"}],
      "parallel_requests": 4,
      "trainhub_url": "http://trainhub.lab:8420",
      "workspace_sort": "opened",
      "group_sort": "created",
      "file_cache_mb": 10240,
      "download_cache_gb": 50,
      "selections": [
        {"name": "Reference runs",
         "runs": [{"uri": "http://mlflow.lab:5000", "run_id": "...", "csv": "", "name": "..."}]}
      ]
    }

"grouping" is how the runs dialog groups the experiments it adds
(core/experiment_groups.py): "by_run" puts the checkpoints of one run
added together in one group, "none" groups nothing, "one" puts everything
added at once in one new group.

"group_sort" is the order of the groups themselves (GROUP_SORTS):
"created" (the board's own order, oldest group first; for groups by
dataset or tag, the one whose first workspace is oldest), "activity" (the
group whose workspaces were opened or changed last first) or "name".

"workspace_sort" is the order of the workspaces inside each group of the
Home page (WORKSPACE_SORTS): "opened" (most recently opened first),
"created" (newest first) or "name".

"file_cache_mb" is how much memory the files Lookin read last may keep
(core/file_cache.py), in MB; absent for the default, 0 to keep none.
`lookin web --cache-mb` wins over it.

"download_cache_gb" is how much disk the files downloaded from MLflow may
take (core/mlflow_cache.py), in GB; absent for no limit (the default). Past it, the runs
used least recently are deleted, except those of an open workspace.
`lookin web --download-cache-gb` wins over it.

"selections" are named sets of MLflow runs (or single CSVs of a run, when
"csv" is given) saved from the runs dialog, so that runs added to many
workspaces are picked once rather than one by one every time.

"trainhub_url" is the TrainHub server whose runs, checkpoints and
inferences get a badge next to the experiments made from the same MLflow
runs (see core/trainhub_links.py); "" for none.

Experiments are named, not numbered: a name is what someone editing this
file by hand can read, and MLflow keeps names unique per server. Hidden
runs carry their name for the same reason, although only the id is used.

Same rules as core/prefs.py: stdlib only, atomic writes, and a file that
cannot be read is reported and replaced by defaults rather than raised --
with one difference: a file that does not *parse* is never overwritten
behind the user's back, since that would silently throw away their edit.
"""
from __future__ import annotations

import functools
import json
import threading
from pathlib import Path
from typing import Optional

from lookin.core import fileio
from lookin.core.experiment_groups import GROUPING_BY_RUN, GROUPINGS
from lookin.core.prefs import config_dir
from lookin.core.workspace_sources import DEFAULT_DATASET_PARAM, normalize_uri

HOME_VIEW_FILE = "home_view.json"
VERSION = 1

# Column keys are MLflow's own namespaces, the same ones its search syntax
# uses -- so a column key can be pasted into the filter box as it is.
PARAM_PREFIX = "params."
METRIC_PREFIX = "metrics."
# The first time a server is seen, this many of its most recently updated
# experiments are shown. Showing none is an empty table that looks broken;
# showing all can be thousands of runs nobody asked for.
DEFAULT_SHOWN_EXPERIMENTS = 3
# How many runs/search requests go to one server at once. MLflow's server
# spends seconds building a page of runs with many params, and answers
# several at once only up to its own worker count (4 by default) -- past it,
# more requests just queue and slow each other down.
DEFAULT_PARALLEL_REQUESTS = 4
MAX_PARALLEL_REQUESTS = 16
MLFLOW_DEFAULT_EXPERIMENT = "Default"

# The order of the workspaces inside each Home group. Keys compared in code
# and stored in the file (see CLAUDE.md); the labels live in the view.
SORT_OPENED = "opened"
SORT_CREATED = "created"
SORT_NAME = "name"
WORKSPACE_SORTS = (SORT_OPENED, SORT_CREATED, SORT_NAME)
GROUP_SORT_CREATED = "created"
GROUP_SORT_ACTIVITY = "activity"
GROUP_SORT_NAME = "name"
GROUP_SORTS = (GROUP_SORT_CREATED, GROUP_SORT_ACTIVITY, GROUP_SORT_NAME)


def _log(msg: str) -> None:
    print(f"[lookin] {msg}", flush=True)


def home_view_path() -> Path:
    return config_dir() / HOME_VIEW_FILE


def default_config(tracking_uri: str = "") -> dict:
    servers = [{"name": _server_name(tracking_uri), "uri": normalize_uri(tracking_uri)}] if tracking_uri else []
    return {
        "version": VERSION,
        "servers": servers,
        "dataset_param": DEFAULT_DATASET_PARAM,
        "experiments": {},
        "runs": {"hidden": [], "show_unsuccessful": False, "search": "", "filter": "",
                 "grouping": GROUPING_BY_RUN},
        "columns": [],
        "parallel_requests": DEFAULT_PARALLEL_REQUESTS,
        "trainhub_url": "",
        "workspace_sort": SORT_OPENED,
        "group_sort": GROUP_SORT_CREATED,
        "file_cache_mb": None,
        "download_cache_gb": None,
        "selections": [],
    }


def _server_name(uri: str) -> str:
    """A short label for a server: its host, without the scheme and port."""
    host = normalize_uri(uri).split("://", 1)[-1].split("/", 1)[0]
    return host.split(":", 1)[0] or uri


def _str_list(value) -> list:
    return [str(v) for v in value if isinstance(v, (str, int, float))] if isinstance(value, list) else []


def normalize(raw) -> dict:
    """Coerce whatever was read into the full shape, dropping what cannot be
    understood. Tolerant on purpose: a hand-edited file with one wrong type
    in it should cost that one setting, not all of them."""
    cfg = default_config()
    if not isinstance(raw, dict):
        return cfg
    servers = []
    for s in raw.get("servers") or []:
        if isinstance(s, dict) and str(s.get("uri", "")).strip():
            uri = normalize_uri(str(s["uri"]))
            if uri not in {x["uri"] for x in servers}:
                servers.append({"name": str(s.get("name") or _server_name(uri)), "uri": uri})
    cfg["servers"] = servers
    if isinstance(raw.get("dataset_param"), str):
        cfg["dataset_param"] = raw["dataset_param"].strip()
    trainhub = raw.get("trainhub_url")
    if isinstance(trainhub, str) and trainhub.strip().lower().startswith(("http://", "https://")):
        cfg["trainhub_url"] = normalize_uri(trainhub)
    experiments = raw.get("experiments")
    if isinstance(experiments, dict):
        for uri, entry in experiments.items():
            if isinstance(entry, dict):
                cfg["experiments"][normalize_uri(str(uri))] = {
                    "shown": _str_list(entry.get("shown")),
                    "hidden": _str_list(entry.get("hidden")),
                }
    runs = raw.get("runs")
    if isinstance(runs, dict):
        hidden = []
        for h in runs.get("hidden") or []:
            if isinstance(h, dict) and h.get("run_id"):
                hidden.append({"uri": normalize_uri(str(h.get("uri", ""))), "run_id": str(h["run_id"]),
                               "name": str(h.get("name", ""))})
        cfg["runs"]["hidden"] = hidden
        cfg["runs"]["show_unsuccessful"] = bool(runs.get("show_unsuccessful", False))
        for key in ("search", "filter"):
            if isinstance(runs.get(key), str):
                cfg["runs"][key] = runs[key]
        if runs.get("grouping") in GROUPINGS:
            cfg["runs"]["grouping"] = runs["grouping"]
    columns = []
    for c in raw.get("columns") or []:
        if isinstance(c, str):
            c = {"key": c}
        if isinstance(c, dict) and str(c.get("key", "")).startswith((PARAM_PREFIX, METRIC_PREFIX)):
            entry = {"key": str(c["key"])}
            if c.get("label"):
                entry["label"] = str(c["label"])
            columns.append(entry)
    cfg["columns"] = columns
    if raw.get("workspace_sort") in WORKSPACE_SORTS:
        cfg["workspace_sort"] = raw["workspace_sort"]
    if raw.get("group_sort") in GROUP_SORTS:
        cfg["group_sort"] = raw["group_sort"]
    cfg["selections"] = _selections(raw.get("selections"))
    try:
        if raw.get("file_cache_mb") is not None:
            cfg["file_cache_mb"] = max(0, int(raw["file_cache_mb"]))
    except (TypeError, ValueError):
        pass
    try:
        if raw.get("download_cache_gb") is not None:
            cfg["download_cache_gb"] = max(0.0, float(raw["download_cache_gb"]))
    except (TypeError, ValueError):
        pass
    try:
        cfg["parallel_requests"] = max(1, min(MAX_PARALLEL_REQUESTS, int(raw.get("parallel_requests",
                                                                             DEFAULT_PARALLEL_REQUESTS))))
    except (TypeError, ValueError):
        pass
    return cfg


def _selection_run(raw) -> Optional[dict]:
    if not isinstance(raw, dict) or not str(raw.get("run_id", "")).strip():
        return None
    return {"uri": normalize_uri(str(raw.get("uri", ""))), "run_id": str(raw["run_id"]).strip(),
            "csv": str(raw.get("csv") or ""), "name": str(raw.get("name") or "")}


def _selections(raw) -> list:
    """Named run selections; one per name (the last wins), runs without an
    id dropped, and a selection left with no run dropped with them."""
    out: dict = {}
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict) or not str(entry.get("name", "")).strip():
            continue
        runs, seen = [], set()
        for r in entry.get("runs") or []:
            run = _selection_run(r)
            if run and (run["uri"], run["run_id"], run["csv"]) not in seen:
                seen.add((run["uri"], run["run_id"], run["csv"]))
                runs.append(run)
        if runs:
            name = str(entry["name"]).strip()
            out[name] = {"name": name, "runs": runs}
    return list(out.values())


def _mutator(method):
    """Every change starts from the file as it is now, under one lock.

    Each browser tab holds its own HomeConfig on the same file. The Home
    page notices edits within a couple of seconds (see HomeView._watch_loop),
    but a change made inside that window would otherwise save this tab's
    older copy over what another tab -- or a hand edit -- just wrote.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        # The lock file as well: two `lookin web` servers run by one person
        # share this file from two processes.
        with _FILE_LOCK, fileio.locked(self.path):
            if self.changed_on_disk():
                self.reload()
            return method(self, *args, **kwargs)
    return wrapper


# One for the process: every tab's HomeConfig writes the same file.
_FILE_LOCK = threading.RLock()


class HomeConfig:
    """The file, held in memory, with change detection.

    Every mutator saves immediately: the file is the source of truth, and a
    setting that only lived in memory until some later save would be lost
    to the next hand edit of the file.
    """

    def __init__(self, path: Optional[Path] = None, fallback_uri: str = ""):
        self.path = Path(path) if path is not None else home_view_path()
        self.fallback_uri = fallback_uri
        self.data = default_config(fallback_uri)
        self.error = ""       # why the file on disk could not be used, if it could not
        self._mtime = None
        self.reload()

    # ---- file -----------------------------------------------------------

    def _disk_mtime(self):
        """What identifies one write of the file: (inode, mtime). The inode
        because every save is a replace, which moves it even when two
        saves land within one mtime tick -- and then a tab that compared
        mtimes alone saved its stale copy over the other's change."""
        try:
            stat = self.path.stat()
        except OSError:
            return None
        return (stat.st_ino, stat.st_mtime_ns)

    def changed_on_disk(self) -> bool:
        return self._disk_mtime() != self._mtime

    def reload(self) -> None:
        self._mtime = self._disk_mtime()
        if self._mtime is None:
            self.data, self.error = default_config(self.fallback_uri), ""
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            # Kept in memory as it was, and the file left alone: this is
            # almost always a hand edit with a missing comma, and rewriting
            # the file with defaults would throw that edit away.
            self.error = f"{self.path.name} could not be read ({ex}); using the previous settings."
            _log(f"home view: {self.error}")
            return
        self.data, self.error = normalize(raw), ""
        # Only when the key is absent: an empty list is someone having
        # removed every server, and putting one back would undo that.
        if isinstance(raw, dict) and "servers" not in raw and self.fallback_uri:
            self.data["servers"] = default_config(self.fallback_uri)["servers"]

    def save(self) -> bool:
        if self.error:
            # Never overwrite a file the user is halfway through editing.
            return False
        try:
            fileio.atomic_write_text(self.path, json.dumps(self.data, indent=2))
        except OSError as ex:
            _log(f"home view: could not write {self.path} ({ex})")
            return False
        self._mtime = self._disk_mtime()
        return True

    def text(self) -> str:
        return json.dumps(self.data, indent=2)

    def replace_text(self, text: str) -> str:
        """Replace the whole config from the in-app editor. Returns "" on
        success, else what is wrong -- and then nothing is written."""
        try:
            raw = json.loads(text)
        except ValueError as ex:
            return f"Not valid JSON: {ex}"
        if not isinstance(raw, dict):
            return "The file must hold a JSON object."
        self.data, self.error = normalize(raw), ""
        return "" if self.save() else f"Could not write {self.path}."

    # ---- servers --------------------------------------------------------

    @property
    def servers(self) -> list:
        return self.data["servers"]

    @_mutator
    def add_server(self, uri: str, name: str = "") -> bool:
        uri = normalize_uri(uri)
        if not uri or uri in {s["uri"] for s in self.servers}:
            return False
        self.servers.append({"name": name.strip() or _server_name(uri), "uri": uri})
        return self.save()

    @_mutator
    def remove_server(self, uri: str) -> None:
        uri = normalize_uri(uri)
        self.data["servers"] = [s for s in self.servers if s["uri"] != uri]
        self.data["experiments"].pop(uri, None)
        self.save()

    # ---- experiments ----------------------------------------------------

    def _exp_entry(self, uri: str) -> dict:
        return self.data["experiments"].setdefault(normalize_uri(uri), {"shown": [], "hidden": []})

    def knows_server(self, uri: str) -> bool:
        return normalize_uri(uri) in self.data["experiments"]

    # Reads never create the server's entry: its absence is what tells
    # adopt_defaults the server has never been listed.
    def shown_experiments(self, uri: str) -> list:
        return list(self.data["experiments"].get(normalize_uri(uri), {}).get("shown", []))

    def hidden_experiments(self, uri: str) -> list:
        return list(self.data["experiments"].get(normalize_uri(uri), {}).get("hidden", []))

    @_mutator
    def adopt_defaults(self, uri: str, experiments: list) -> None:
        """The first time a server is listed, show its few most recently
        updated experiments (see DEFAULT_SHOWN_EXPERIMENTS)."""
        if self.knows_server(uri):
            return
        # MLflow's own "Default" experiment is where runs land that nobody
        # filed, and it exists on every server, empty or not. A server that
        # has nothing else yet is not adopted at all -- adopting it would
        # lock in "Default" and hide every experiment created afterwards.
        candidates = [e for e in experiments if e.name != MLFLOW_DEFAULT_EXPERIMENT]
        if not candidates:
            return
        recent = sorted(candidates, key=lambda e: e.last_update_time or 0, reverse=True)
        self._exp_entry(uri)["shown"] = [e.name for e in recent[:DEFAULT_SHOWN_EXPERIMENTS]]
        self.save()

    @_mutator
    def toggle_experiment(self, uri: str, name: str) -> None:
        entry = self._exp_entry(uri)
        if name in entry["shown"]:
            entry["shown"].remove(name)
        else:
            entry["shown"].append(name)
        self.save()

    @_mutator
    def set_experiments(self, uri: str, shown, hidden) -> None:
        """Replace which experiments are shown and hidden, in one write --
        what the experiment picker applies. Hidden wins over shown."""
        entry = self._exp_entry(uri)
        entry["hidden"] = sorted(set(hidden))
        entry["shown"] = sorted(set(shown) - set(hidden))
        self.save()

    @_mutator
    def set_experiment_hidden(self, uri: str, name: str, hidden: bool) -> None:
        entry = self._exp_entry(uri)
        entry["hidden"] = [n for n in entry["hidden"] if n != name]
        if hidden:
            entry["hidden"].append(name)
            entry["shown"] = [n for n in entry["shown"] if n != name]
        self.save()

    # ---- runs -----------------------------------------------------------

    @property
    def runs(self) -> dict:
        return self.data["runs"]

    def hidden_run_ids(self, uri: str) -> set:
        uri = normalize_uri(uri)
        return {h["run_id"] for h in self.runs["hidden"] if h["uri"] in ("", uri)}

    @_mutator
    def set_run_hidden(self, uri: str, run_id: str, name: str, hidden: bool) -> None:
        uri = normalize_uri(uri)
        self.runs["hidden"] = [h for h in self.runs["hidden"]
                               if not (h["run_id"] == run_id and h["uri"] in ("", uri))]
        if hidden:
            self.runs["hidden"].append({"uri": uri, "run_id": run_id, "name": name})
        self.save()

    @_mutator
    def unhide_all_runs(self) -> None:
        self.runs["hidden"] = []
        self.save()

    @_mutator
    def set_run_option(self, key: str, value) -> None:
        if self.runs.get(key) != value:
            self.runs[key] = value
            self.save()

    # ---- columns and dataset --------------------------------------------

    @property
    def columns(self) -> list:
        return self.data["columns"]

    @_mutator
    def set_columns(self, keys: list) -> None:
        """Keep the label of a column that stays, so choosing columns in
        the UI never throws away a label typed into the file."""
        labels = {c["key"]: c.get("label") for c in self.columns}
        self.data["columns"] = [{"key": k, **({"label": labels[k]} if labels.get(k) else {})} for k in keys]
        self.save()

    @property
    def grouping(self) -> str:
        """How the runs dialog groups what it adds (experiment_groups.GROUPINGS)."""
        value = self.runs.get("grouping", GROUPING_BY_RUN)
        return value if value in GROUPINGS else GROUPING_BY_RUN

    @property
    def parallel_requests(self) -> int:
        return int(self.data.get("parallel_requests", DEFAULT_PARALLEL_REQUESTS))

    @property
    def dataset_param(self) -> str:
        return self.data.get("dataset_param", DEFAULT_DATASET_PARAM)

    @property
    def trainhub_url(self) -> str:
        return self.data.get("trainhub_url", "")

    @_mutator
    def set_trainhub_url(self, url: str) -> None:
        url = normalize_uri(url)
        self.data["trainhub_url"] = url if url.lower().startswith(("http://", "https://")) else ""
        self.save()


    # ---- the Home page's workspaces ----------------------------------------

    @property
    def workspace_sort(self) -> str:
        value = self.data.get("workspace_sort", SORT_OPENED)
        return value if value in WORKSPACE_SORTS else SORT_OPENED

    @_mutator
    def set_workspace_sort(self, value: str) -> None:
        if value in WORKSPACE_SORTS and self.data.get("workspace_sort") != value:
            self.data["workspace_sort"] = value
            self.save()

    @property
    def group_sort(self) -> str:
        value = self.data.get("group_sort", GROUP_SORT_CREATED)
        return value if value in GROUP_SORTS else GROUP_SORT_CREATED

    @_mutator
    def set_group_sort(self, value: str) -> None:
        if value in GROUP_SORTS and self.data.get("group_sort") != value:
            self.data["group_sort"] = value
            self.save()

    # ---- the file cache -----------------------------------------------------

    @property
    def file_cache_mb(self):
        """MB the file cache may hold, or None for the default."""
        return self.data.get("file_cache_mb")

    @_mutator
    def set_file_cache_mb(self, mb) -> None:
        value = None if mb is None else max(0, int(mb))
        if self.data.get("file_cache_mb") != value:
            self.data["file_cache_mb"] = value
            self.save()

    @property
    def download_cache_gb(self):
        """GB the MLflow downloads may take on disk, or None for no limit
        (the default: deleting downloads is opt-in)."""
        return self.data.get("download_cache_gb")

    @_mutator
    def set_download_cache_gb(self, gb) -> None:
        value = None if gb is None else max(0.0, float(gb))
        if self.data.get("download_cache_gb") != value:
            self.data["download_cache_gb"] = value
            self.save()

    # ---- saved run selections ------------------------------------------------

    @property
    def selections(self) -> list:
        return self.data["selections"]

    def selection(self, name: str) -> Optional[dict]:
        return next((s for s in self.selections if s["name"] == name), None)

    @_mutator
    def save_selection(self, name: str, runs: list) -> bool:
        """Save (or replace) a selection. `runs` are {"uri", "run_id",
        "csv", "name"} dicts; "csv" empty for the whole run."""
        name = (name or "").strip()
        fresh = _selections([{"name": name, "runs": runs}])
        if not fresh:
            return False
        self.data["selections"] = [s for s in self.selections if s["name"] != name] + fresh
        return self.save()

    @_mutator
    def delete_selection(self, name: str) -> bool:
        kept = [s for s in self.selections if s["name"] != name]
        if len(kept) == len(self.selections):
            return False
        self.data["selections"] = kept
        return self.save()

    @_mutator
    def rename_selection(self, name: str, new_name: str) -> bool:
        new_name = (new_name or "").strip()
        entry = self.selection(name)
        if entry is None or not new_name or (new_name != name and self.selection(new_name) is not None):
            return False
        entry["name"] = new_name
        return self.save()


def column_label(column: dict) -> str:
    """The header for a column: its label, else its key without the
    namespace, else the key."""
    if column.get("label"):
        return column["label"]
    key = column["key"]
    for prefix in (PARAM_PREFIX, METRIC_PREFIX):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def column_value(run, column: dict) -> str:
    key = column["key"]
    if key.startswith(PARAM_PREFIX):
        return str(run.params.get(key[len(PARAM_PREFIX):], ""))
    if key.startswith(METRIC_PREFIX):
        value = run.metrics.get(key[len(METRIC_PREFIX):])
        return "" if value is None else format_metric(value)
    return ""


def format_metric(value: float) -> str:
    if value != value:
        return "NaN"
    if value in (float("inf"), float("-inf")):
        return "+inf" if value > 0 else "-inf"
    magnitude = abs(value)
    if value == int(value) and magnitude < 1e9:
        return str(int(value))
    if magnitude >= 1e5 or 0 < magnitude < 1e-3:
        return f"{value:.2e}"
    return f"{value:.4g}"

