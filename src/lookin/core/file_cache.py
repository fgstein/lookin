"""The files Lookin read last, kept in memory: going back to a workspace
does not read its CSVs again.

One cache for the whole process -- every browser tab, every person on the
server; the MCP endpoint only borrows from it -- placed under the functions that read a file
(data_manager: the dataset CSV, the results CSVs, the .npz sidecars), so
whatever loads a file goes through it without knowing.

Never stale: an entry is keyed by the file's path, size, modification
time and inode, and by the options it was read with. A file rewritten since is
another key, read again; the old entry ages out.

Bounded in bytes, not in files: a CSV can be 5 MB or 3 GB, so "the last N
files" would not protect the machine. Past the budget, the least recently
used entries go; a file larger than the whole budget is never kept. The
budget is the user's (home_view.json's "file_cache_mb", the Home page's
cache chip, or `lookin web --cache-mb`, which wins); 0 turns the cache off.

Readers that only borrow: the MCP endpoint reads through the cache but
never fills it (see borrowing): an agent going through many workspaces must
not push out the files of the workspaces a person keeps going back to. A
file someone already opened comes from memory for the agent too; any other
is read from disk and not kept, and the order of what goes out first is
left as the person's reading made it.

Callers get a copy, never the cached object: the loading code changes the
frames it is handed (ids normalized, rows filtered), and a change made
through one workspace must not show up in another. Copying a frame already
in memory costs a fraction of what parsing its CSV did.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import os
import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

import numpy as np
import pandas as pd

MB = 1024 * 1024
# Default budget: this, or a quarter of the machine's memory if that is less.
DEFAULT_MB = 10240


# True while the code running only borrows from the cache (see borrowing).
_borrowing: contextvars.ContextVar = contextvars.ContextVar("lookin_file_cache_borrowing", default=False)


@contextlib.contextmanager
def borrowing():
    """Within it, reads use what the cache holds but add nothing to it and
    move nothing in its order: what the MCP endpoint's tools run under."""
    token = _borrowing.set(True)
    try:
        yield
    finally:
        _borrowing.reset(token)


def is_borrowing() -> bool:
    return _borrowing.get()


def _log(msg: str) -> None:
    print(f"[lookin] {msg}", flush=True)


def apply_setting(mb) -> None:
    """The budget of home_view.json ("file_cache_mb"; None for the default),
    unless `lookin web --cache-mb` set one."""
    FileCache.get().set_budget(default_mb() if mb is None else mb)


def default_mb() -> int:
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return DEFAULT_MB
    return int(max(256, min(DEFAULT_MB, total // 4 // MB)))


def _nbytes(value) -> int:
    if isinstance(value, pd.DataFrame):
        return int(value.memory_usage(deep=True, index=True).sum())
    if isinstance(value, dict):
        return int(sum(v.nbytes for v in value.values() if isinstance(v, np.ndarray)))
    return 0


def _copy(value):
    if isinstance(value, pd.DataFrame):
        return value.copy(deep=True)
    if isinstance(value, dict):
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in value.items()}
    return value


def _has_callable(value) -> bool:
    if isinstance(value, dict):
        return any(_has_callable(v) for v in value.values())
    if isinstance(value, (list, tuple, set, frozenset)):
        return any(_has_callable(v) for v in value)
    # A type (str, np.float32) is a dtype, named by its __name__ below.
    return callable(value) and not isinstance(value, type)


def options_key(**options) -> Optional[str]:
    """The read options as part of a key: the same file read with another
    dtype or other missing-value rules is another frame. None when an
    option is a function (`usecols=lambda c: ...`): what a function selects
    cannot be told from its name -- every lambda is "<lambda>" -- so such a
    read is never cached rather than mistaken for another."""
    if _has_callable(options):
        return None
    return json.dumps(options, sort_keys=True, default=lambda o: getattr(o, "__name__", None) or repr(o))


class FileCache:
    _instance: Optional["FileCache"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls) -> "FileCache":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self, budget_mb: Optional[int] = None):
        self.lock = threading.Lock()
        self.entries: OrderedDict = OrderedDict()   # key -> (value, nbytes, path)
        self.used = 0
        self.hits = 0
        self.misses = 0
        self.saved_s = 0.0      # reading time the hits did not spend
        self._read_s: dict = {}  # key -> seconds its read took
        self.budget = (default_mb() if budget_mb is None else max(0, int(budget_mb))) * MB
        # Set by `lookin web --cache-mb`: then the setting of the file and of
        # the Home page is shown but does not apply.
        self.forced = False

    # ---- the budget ------------------------------------------------------

    @property
    def budget_mb(self) -> int:
        return self.budget // MB

    def set_budget(self, mb: int, forced: bool = False) -> None:
        with self.lock:
            if self.forced and not forced:
                return
            self.forced = self.forced or forced
            self.budget = max(0, int(mb)) * MB
            self._evict()

    def clear(self) -> None:
        with self.lock:
            self.entries.clear()
            self._read_s.clear()
            self.used = 0

    def stats(self) -> dict:
        with self.lock:
            return {"files": len(self.entries), "used_mb": round(self.used / MB, 1), "budget_mb": self.budget_mb,
                    "hits": self.hits, "misses": self.misses, "saved_s": round(self.saved_s, 1),
                    "forced": self.forced}

    def _evict(self) -> None:
        """Must be called with the lock held."""
        while self.entries and self.used > self.budget:
            key, (_, nbytes, path) = self.entries.popitem(last=False)
            self._read_s.pop(key, None)
            self.used -= nbytes

    # ---- reading through it -----------------------------------------------

    def load(self, path: str, kind: str, options: Optional[str], loader: Callable[[], object],
             on_hit: Optional[Callable[[object], None]] = None):
        """`loader()`'s result for this file as it is now: from memory when
        the same file, unchanged, was read with the same options before.
        `on_hit(value)` runs on a hit (e.g. to report the progress a read
        would have reported). `options` None (see options_key): read
        from disk, never kept."""
        if self.budget <= 0 or options is None:
            return loader()
        try:
            st = os.stat(path)
        except OSError:
            return loader()          # let the loader raise what it raises
        # Size, modification time and inode: a file replaced (as editors and
        # scripts save) gets a new inode even within one clock tick.
        key = (kind, os.path.realpath(path), (st.st_size, st.st_mtime_ns, st.st_ino), options)
        borrowed = _borrowing.get()
        with self.lock:
            hit = self.entries.get(key)
            if hit is not None:
                if not borrowed:
                    self.entries.move_to_end(key)
                self.hits += 1
                self.saved_s += self._read_s.get(key, 0.0)
        if hit is not None:
            value = _copy(hit[0])
            _log(f"{os.path.basename(path)} from the file cache")
            if on_hit is not None:
                on_hit(value)
            return value
        if borrowed:
            return loader()
        t0 = time.monotonic()
        value = loader()
        elapsed = time.monotonic() - t0
        nbytes = _nbytes(value)
        with self.lock:
            self.misses += 1
            if 0 < nbytes <= self.budget and key not in self.entries:
                # Older versions of the same file are of no further use.
                for old in [k for k in self.entries if k[0] == kind and k[1] == key[1] and k[2] != key[2]]:
                    self.used -= self.entries.pop(old)[1]
                    self._read_s.pop(old, None)
                self.entries[key] = (value, nbytes, path)
                self._read_s[key] = elapsed
                self.used += nbytes
                self._evict()
                return _copy(value) if key in self.entries else value
        return value
