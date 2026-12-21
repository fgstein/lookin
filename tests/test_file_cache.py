"""The file cache (core/file_cache.py): a file read again comes from memory,
never stale, never shared by reference, and never past its budget."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from lookin.core import file_cache as fc
from lookin.core.data_manager import AppState, ColumnConfig


@pytest.fixture
def cache(monkeypatch):
    c = fc.FileCache(budget_mb=64)
    monkeypatch.setattr(fc.FileCache, "_instance", c)
    return c


def _csv(path, n=100, label="cat"):
    pd.DataFrame({"uuid": [f"u{i}" for i in range(n)], "crop": [f"c{i}.png" for i in range(n)],
                  "label": [label] * n}).to_csv(path, index=False)


def test_a_file_read_again_comes_from_memory_as_a_copy(cache, tmp_path):
    path = tmp_path / "d.csv"
    _csv(path)
    calls = []

    def loader():
        calls.append(1)
        return pd.read_csv(path)
    a = cache.load(str(path), "csv", "", loader)
    b = cache.load(str(path), "csv", "", loader)
    assert len(calls) == 1 and cache.stats()["hits"] == 1
    b.loc[0, "label"] = "dog"                      # a change through one copy ...
    c = cache.load(str(path), "csv", "", loader)
    assert c.loc[0, "label"] == "cat" and a.loc[0, "label"] == "cat"   # ... shows nowhere else


def test_a_rewritten_file_is_read_again_and_replaces_its_old_entry(cache, tmp_path):
    path = tmp_path / "d.csv"
    _csv(path, n=10)
    first = cache.load(str(path), "csv", "", lambda: pd.read_csv(path))
    _csv(path, n=20)
    os.utime(path, ns=(1, 10**18))               # another modification time, whatever the clock
    second = cache.load(str(path), "csv", "", lambda: pd.read_csv(path))
    assert len(first) == 10 and len(second) == 20
    assert cache.stats()["files"] == 1


def test_other_read_options_are_another_entry(cache, tmp_path):
    path = tmp_path / "d.csv"
    _csv(path)
    cache.load(str(path), "csv", fc.options_key(dtype={"uuid": str}), lambda: pd.read_csv(path))
    cache.load(str(path), "csv", fc.options_key(dtype=None), lambda: pd.read_csv(path))
    assert cache.stats()["files"] == 2 and cache.stats()["hits"] == 0


def test_the_budget_evicts_the_least_recently_used_and_skips_what_cannot_fit(cache, tmp_path):
    arrays = {}
    for name in "abc":
        p = tmp_path / f"{name}.npz"
        p.write_bytes(b"x")
        arrays[name] = str(p)
    big = lambda: {"x": np.zeros(30 * fc.MB // 8)}         # 30 MB each, 64 MB budget
    cache.load(arrays["a"], "npz", "", big)
    cache.load(arrays["b"], "npz", "", big)
    cache.load(arrays["a"], "npz", "", big)                 # a is now the most recent
    cache.load(arrays["c"], "npz", "", big)                 # b goes
    keys = {k[1] for k in cache.entries}
    assert keys == {os.path.realpath(arrays["a"]), os.path.realpath(arrays["c"])}
    cache.load(arrays["a"], "npz", "", lambda: {"x": np.zeros(100 * fc.MB // 8)})  # same key: a hit
    cache.set_budget(10)
    assert cache.stats()["files"] == 0 and cache.stats()["used_mb"] == 0


def test_a_budget_of_zero_keeps_nothing_and_the_command_line_wins(cache, tmp_path):
    path = tmp_path / "d.csv"
    _csv(path)
    cache.set_budget(0)
    cache.load(str(path), "csv", "", lambda: pd.read_csv(path))
    assert cache.stats()["files"] == 0
    cache.set_budget(100, forced=True)
    cache.set_budget(5)                                      # the setting of the file: ignored
    assert cache.budget_mb == 100 and cache.stats()["forced"]


def test_loading_a_dataset_twice_reads_it_once(cache, tmp_path):
    path = tmp_path / "d.csv"
    _csv(path)
    for _ in range(2):
        state = AppState()
        state.load_dataset(str(path), ColumnConfig())
        assert len(state.dataset.df) == 100
    assert cache.stats()["hits"] == 1 and cache.stats()["misses"] == 1


def test_a_borrowing_reader_uses_the_cache_but_never_fills_it_or_reorders_it(cache, tmp_path):
    paths = []
    for name in "abc":
        p = tmp_path / f"{name}.csv"
        _csv(p)
        paths.append(str(p))
    cache.load(paths[0], "csv", "", lambda: pd.read_csv(paths[0]))
    cache.load(paths[1], "csv", "", lambda: pd.read_csv(paths[1]))
    order = list(cache.entries)
    calls = []
    with fc.borrowing():
        got = cache.load(paths[0], "csv", "", lambda: calls.append(1))      # a hit: no read
        cache.load(paths[2], "csv", "", lambda: pd.read_csv(paths[2]))     # a miss: read, not kept
    assert not calls and len(got) == 100
    assert list(cache.entries) == order and cache.stats()["files"] == 2
    cache.load(paths[2], "csv", "", lambda: pd.read_csv(paths[2]))         # outside: kept again
    assert cache.stats()["files"] == 3


def test_the_mcp_tools_run_borrowing(monkeypatch):
    from lookin import mcp_server

    seen = []
    mcp_server._call(lambda: seen.append(fc._borrowing.get()))
    assert seen == [True] and fc._borrowing.get() is False


def test_a_read_with_a_function_among_its_options_is_never_cached(cache, tmp_path):
    """Every lambda is named "<lambda>": two reads selecting different
    columns must not be taken for one another."""
    from lookin.core.data_manager import _read_csv_with_progress

    path = tmp_path / "d.csv"
    pd.DataFrame({"uuid": ["a", "b"], "label": ["x", "y"], "colA": [1, 2], "colB": [3, 4]}).to_csv(path, index=False)
    first = _read_csv_with_progress(str(path), None, usecols=lambda c: c in {"uuid", "colA"})
    second = _read_csv_with_progress(str(path), None, usecols=lambda c: c in {"uuid", "colB"})
    assert list(first.columns) == ["uuid", "colA"] and list(second.columns) == ["uuid", "colB"]
    assert fc.options_key(usecols=lambda c: True) is None
    assert fc.options_key(dtype={"uuid": str}) is not None      # a type is a dtype, not a function
    assert cache.stats()["files"] == 0


def test_two_splits_read_by_different_columns_are_not_mixed_up(cache, tmp_path):
    from lookin.core.data_manager import read_dataset_split

    path = tmp_path / "d.csv"
    pd.DataFrame({"uuid": ["a", "b", "c"], "crop": ["a.png", "b.png", "c.png"], "label": ["x", "y", "x"],
                  "split": ["val", "test", "val"], "fold": ["1", "1", "2"]}).to_csv(path, index=False)
    st = AppState()
    st.load_dataset(str(path), ColumnConfig())
    assert sorted(read_dataset_split(st.dataset, "split", "val")["uuid"]) == ["a", "c"]
    assert sorted(read_dataset_split(st.dataset, "fold", "1")["uuid"]) == ["a", "b"]
