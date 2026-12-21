"""Where MLflow artifacts land on this machine, and how they get there.

One cache, shared by everything that downloads from a tracking server --
the runs dialog, the workspaces on the Home page, the MCP endpoint -- so a
CSV downloaded by one is a cache hit for the others.

The layout is ``<cache>/<run_id>/<artifact path>``. A run id is a UUID
minted by the tracking server, so two servers do not collide in practice,
and keeping the layout unchanged keeps every file downloaded before the
move usable.

Also the *offline* half of the Home page: the last runs listing fetched
from each server is kept here, so a server that is down still shows what it
held (greyed, read-only) instead of an empty table.

The downloads can be held to a size (`lookin web --download-cache-gb` or
the Home page's setting; no limit unless one is set): past it, whole runs
go, the least recently used first -- see trim. Opt-in, because a run that
went needs its MLflow server to come back, and a machine cut off from it
would lose the workspace. A run whose files an open workspace uses, or that is
being downloaded, never goes. A run that went is downloaded again the next
time a workspace needs it, as one never downloaded is.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

from lookin.core import fileio
from lookin.core import mlflow_client as mlf


def _log(msg: str) -> None:
    print(f"[lookin] {msg}", flush=True)


def user_cache_dir() -> Path:
    """XDG-style per-user cache dir -- the installed package directory may
    not be writable (site-packages, a read-only install, another user's
    home), so downloaded artifacts never get cached alongside the code."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "lookin"


def artifacts_dir() -> Path:
    return user_cache_dir() / "mlflow_artifacts"


def cached_path(run_id: str, artifact_path: str) -> Path:
    """Where `artifact_path` of `run_id` is, or will be once downloaded.

    Raises MlflowError for a run id or path that would point outside the
    cache (``..``, an absolute path): both come from a server listing or a
    workspace manifest, and neither may choose where a download is written.
    """
    if not (mlf.is_safe_relative_path(run_id) and "/" not in run_id and "\\" not in run_id
            and mlf.is_safe_relative_path(artifact_path)):
        raise mlf.MlflowError(f"Refusing artifact {artifact_path!r} of run {run_id!r}: "
                              "it would be stored outside the download cache")
    return artifacts_dir() / run_id / Path(artifact_path)


def cached_path_str(run_id: str, artifact_path: str) -> str:
    """cached_path as a plain string, built without pathlib -- for the hot
    loops that only compare paths (see workspace_sources._present). Equal
    to str(cached_path(...)) for any relative POSIX artifact path, which is
    the only kind MLflow hands out."""
    return os.path.join(str(artifacts_dir()), run_id, *artifact_path.split("/"))


def is_cached(run_id: str, artifact_path: str, expected_size=None) -> bool:
    """True when the artifact is on disk -- and, when the listing gave a
    size, is that size. A size mismatch is a stale or truncated copy, which
    is not "downloaded" however much it looks like it."""
    try:
        path = cached_path(run_id, artifact_path)
        if not path.is_file():
            return False
        return expected_size is None or path.stat().st_size == int(expected_size)
    except (OSError, ValueError, mlf.MlflowError):
        return False


def download_cached(uri: str, run_id: str, artifact_path: str, expected_size=None,
                    progress=None) -> Path:
    """Download an artifact into the cache, or reuse what is already there
    when it matches the size the run's artifact listing reported.

    Reusing matters more than it looks: pressing Load again on the same run
    used to re-download the CSV *and* both .npz sidecars every time, and an
    embeddings sidecar is the largest file in the run by a wide margin.

    The download goes to a temporary name and is renamed into place, so an
    interrupted transfer cannot leave a truncated file behind that a later
    load would happily read as a cache hit.
    """
    dest = cached_path(run_id, artifact_path)
    if expected_size is not None and is_cached(run_id, artifact_path, expected_size):
        mark_used(str(dest))
        return dest
    with _limit_lock:
        # Registered before any byte is written: trim never deletes the
        # folder of a run being downloaded.
        _downloading[run_id] = _downloading.get(run_id, 0) + 1
    try:
        _download(uri, run_id, artifact_path, dest, expected_size, progress)
    finally:
        with _limit_lock:
            _downloading[run_id] -= 1
            if not _downloading[run_id]:
                del _downloading[run_id]
    _touch(artifacts_dir() / run_id)
    _forget_usage()
    return dest


def _download(uri, run_id, artifact_path, dest, expected_size, progress) -> None:
    # Unique per thread: two tabs fetching the same artifact at once would
    # otherwise write into one .part file. Each gets its own, and the two
    # renames into place are atomic and carry the same bytes.
    tmp = dest.with_name(f"{dest.name}.part{os.getpid()}.{threading.get_ident()}")
    try:
        mlf.download_artifact(uri, run_id, artifact_path, tmp,
                              progress=progress, total_hint=expected_size)
        # The size is what is_cached and the workspace cards check a copy
        # against later. A file that does not have it -- re-logged on the
        # server since it was listed, or cut short by a server that sent no
        # length -- would sit in the cache never counting as downloaded, and
        # be fetched again on every try; better said now, once.
        got = tmp.stat().st_size
        if expected_size is not None and got != int(expected_size):
            raise mlf.MlflowError(
                f"{artifact_path} changed on the server since it was listed "
                f"({int(expected_size)} bytes then, {got} now): list the run again, "
                "or in a workspace remove the experiment and add it back")
        tmp.replace(dest)
    finally:
        # A failed or refused transfer leaves nothing behind.
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# the size limit
# ---------------------------------------------------------------------------

GB = 1024 ** 3
# None: no limit, the default -- deleting is opt-in (see the module docstring).
DEFAULT_GB: Optional[float] = None
# A ".part" file older than this is what a killed process left, not a
# download in progress.
STALE_PART_S = 3600.0

_limit_lock = threading.Lock()
_limit_gb: Optional[float] = DEFAULT_GB  # None: no limit
_limit_forced = False                   # set by the command line: the setting is ignored
_downloading: dict = {}                 # run id -> downloads in progress
_in_use: Optional[Callable[[], Iterable[str]]] = None
_last_trim: dict = {}
_usage_memo: tuple = (0.0, 0, 0)        # (when, runs, bytes)


def set_limit_gb(gb, forced: bool = False) -> None:
    """Hold the downloads to `gb` GB (None: no limit; 0 keeps only what is
    open). A limit forced by the command line wins over the one of the
    settings file."""
    global _limit_gb, _limit_forced
    if _limit_forced and not forced:
        return
    _limit_gb = None if gb is None else max(0.0, float(gb))
    _limit_forced = _limit_forced or forced


def apply_limit_setting(gb) -> None:
    """The limit of home_view.json ("download_cache_gb"; None for no
    limit, the default), unless `lookin web --download-cache-gb` set one."""
    set_limit_gb(DEFAULT_GB if gb is None else gb)


def limit_gb() -> Optional[float]:
    return _limit_gb


def limit_forced() -> bool:
    return _limit_forced


def set_in_use(provider: Optional[Callable[[], Iterable[str]]]) -> None:
    """`provider()` gives the paths the open workspaces use; trim keeps
    the runs those paths are in. The web server sets it (its tabs)."""
    global _in_use
    _in_use = provider


def run_of(path) -> Optional[str]:
    """The run id of a file of the download cache, None for any other path."""
    if not path:
        return None
    root = str(artifacts_dir()) + os.sep
    path = str(path)
    if not path.startswith(root):
        return None
    run_id = path[len(root):].split(os.sep, 1)[0]
    return run_id or None


def _touch(folder: Path) -> None:
    try:
        os.utime(folder)
    except OSError:
        pass


def mark_used(path) -> None:
    """Record that a file of the download cache was read: its run moves to
    the back of what trim deletes first. The run's folder carries the
    date, not the file -- the file cache keys a file on its own
    modification time, and must not read it again for this. Not for the
    MCP endpoint's reads, which only borrow (core/file_cache.py)."""
    run_id = run_of(path)
    if run_id is None:
        return
    from lookin.core import file_cache
    if file_cache.is_borrowing():
        return
    _touch(artifacts_dir() / run_id)


def _run_folders() -> list:
    """(run id, bytes, last used, downloading) for each run in the cache."""
    root = artifacts_dir()
    out = []
    try:
        entries = list(os.scandir(root))
    except OSError:
        return out
    now = time.time()
    for entry in entries:
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
            last_used = entry.stat(follow_symlinks=False).st_mtime
        except OSError:
            continue
        size, active = 0, False
        for folder, _dirs, files in os.walk(entry.path):
            for name in files:
                try:
                    st = os.stat(os.path.join(folder, name), follow_symlinks=False)
                except OSError:
                    continue
                size += st.st_size
                if ".part" in name and now - st.st_mtime < STALE_PART_S:
                    active = True
        out.append((entry.name, size, last_used, active))
    return out


def _paths_in_use() -> set:
    if _in_use is None:
        return set()
    try:
        return {r for r in (run_of(p) for p in _in_use()) if r}
    except Exception as ex:  # noqa: BLE001 -- a failing provider must not stop a trim
        _log(f"download cache: could not tell which runs are open ({ex})")
        return set()


def _forget_usage() -> None:
    """The next usage() counts again: the downloads changed."""
    global _usage_memo
    _usage_memo = (0.0, 0, 0)


def usage(max_age: float = 0.0) -> dict:
    """What the downloads hold, for the Home page -- counted again unless
    it was counted less than `max_age` seconds ago (the top bar, redrawn
    often, takes a count a few seconds old)."""
    global _usage_memo
    when, count, size = _usage_memo
    if not max_age or not when or time.monotonic() - when > max_age:
        runs = _run_folders()
        count, size = len(runs), sum(r[1] for r in runs)
        _usage_memo = (time.monotonic(), count, size)
    return {"runs": count, "bytes": size, "limit_gb": _limit_gb,
            "forced": _limit_forced, "last_trim": dict(_last_trim)}


def trim(keep: Iterable[str] = ()) -> dict:
    """Delete whole runs, the least recently used first, until the
    downloads fit the limit. Never a run of `keep` (what the caller has
    just downloaded), of an open workspace, or being downloaded -- so the
    downloads can stay over the limit, which the answer says.

    Not called for the MCP endpoint's downloads: an agent never deletes
    what the person downloaded. The next download of theirs, or the next
    start, brings the cache back under the limit.
    """
    if _limit_gb is None:
        return {}
    limit = int(_limit_gb * GB)
    runs = _run_folders()
    total = sum(r[1] for r in runs)
    if total <= limit:
        return {"removed": 0, "freed": 0, "bytes": total, "over": False}
    protected = set(keep) | _paths_in_use()
    root = artifacts_dir()
    removed = freed = 0
    for run_id, size, _last_used, active in sorted(runs, key=lambda r: r[2]):
        if total <= limit:
            break
        if active or run_id in protected:
            continue
        with _limit_lock:
            if run_id in _downloading:
                continue
            try:
                shutil.rmtree(root / run_id)
            except OSError as ex:
                _log(f"download cache: could not delete run {run_id} ({ex})")
                continue
        removed += 1
        freed += size
        total -= size
    for run_id in protected:
        _touch(root / run_id)    # in use now: the most recently used, once closed
    out = {"removed": removed, "freed": freed, "bytes": total, "over": total > limit}
    if removed:
        _log(f"download cache: deleted {removed} run(s), {freed / 1024 ** 2:,.0f} MB, "
             f"to stay under {_limit_gb:g} GB")
    if out["over"]:
        _log(f"download cache: still {total / 1024 ** 2:,.0f} MB, over its {_limit_gb:g} GB: "
             "the rest is open or being downloaded")
    _last_trim.clear()
    _last_trim.update(out, at=time.time())
    if removed:
        _forget_usage()
    return out


def trim_in_background(keep: Iterable[str] = ()) -> None:
    keep = set(keep)
    if _limit_gb is not None:
        threading.Thread(target=trim, args=(keep,), daemon=True).start()


# ---------------------------------------------------------------------------
# last known listing, per server
# ---------------------------------------------------------------------------

def _listing_path(uri: str) -> Path:
    digest = hashlib.sha256(uri.rstrip("/").encode("utf-8")).hexdigest()[:16]
    return user_cache_dir() / "mlflow_listings" / f"{digest}.json"


def save_listing(uri: str, payload: dict) -> None:
    """Best effort: failing to write a cache must never fail a listing
    that succeeded."""
    path = _listing_path(uri)
    try:
        fileio.atomic_write_text(path, json.dumps(payload))
    except (OSError, TypeError, ValueError) as ex:
        _log(f"mlflow cache: could not write {path} ({ex})")


def _artifacts_path(uri: str) -> Path:
    return _listing_path(uri).with_suffix(".artifacts.json")


def save_artifacts(uri: str, payload: dict) -> None:
    """The run -> CSV lists, apart from the runs listing: they grow one run
    at a time as runs are expanded, and the runs listing is tens of MB on a
    busy server -- far too much to rewrite on every expand."""
    path = _artifacts_path(uri)
    try:
        fileio.atomic_write_text(path, json.dumps(payload))
    except (OSError, TypeError, ValueError) as ex:
        _log(f"mlflow cache: could not write {path} ({ex})")


def load_artifacts(uri: str) -> dict:
    path = _artifacts_path(uri)
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        _log(f"mlflow cache: ignoring unreadable {path} ({ex})")
        return {}
    return raw if isinstance(raw, dict) else {}


def load_listing(uri: str):
    path = _listing_path(uri)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as ex:
        _log(f"mlflow cache: ignoring unreadable {path} ({ex})")
        return None
    return raw if isinstance(raw, dict) else None
