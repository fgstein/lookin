"""The size limit of the MLflow download cache (core/mlflow_cache.py trim):
whole runs go, the least recently used first, never one that is open or
being downloaded."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace

import pytest

from lookin.core import file_cache as fc
from lookin.core import mlflow_cache
from lookin.core import mlflow_client as mlf
from lookin.core.home_config import HomeConfig

GB = mlflow_cache.GB


@pytest.fixture(autouse=True)
def _cache_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def _run(run_id: str, nbytes: int, used: float, files=("eval/results.csv",)) -> None:
    """A run of `nbytes` per file, last used `used` seconds after the epoch."""
    for name in files:
        path = mlflow_cache.cached_path(run_id, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * nbytes)
    os.utime(mlflow_cache.artifacts_dir() / run_id, (used, used))


def _left() -> set:
    return {p.name for p in mlflow_cache.artifacts_dir().iterdir()}


def _limit_bytes(n: int) -> None:
    mlflow_cache.set_limit_gb(n / GB)


def test_no_limit_deletes_nothing():
    _run("r1", 100, 1000)
    assert mlflow_cache.trim() == {} and _left() == {"r1"}


def test_the_least_recently_used_runs_go_first_and_whole():
    _run("old", 100, 1000, files=("a.csv", "sub/emb.npz"))     # 200 bytes, two files
    _run("mid", 100, 2000)
    _run("new", 100, 3000)
    _limit_bytes(250)
    out = mlflow_cache.trim()
    assert _left() == {"mid", "new"}                 # 400 -> 200: one run was enough
    assert out == {"removed": 1, "freed": 200, "bytes": 200, "over": False}
    _limit_bytes(0)
    mlflow_cache.trim()
    assert _left() == set()


def test_open_kept_and_downloading_runs_stay_and_the_answer_says_it_is_over():
    for i, run_id in enumerate(("open", "kept", "busy", "part", "free")):
        _run(run_id, 100, 1000 + i)
    mlflow_cache.set_in_use(lambda: [str(mlflow_cache.cached_path("open", "eval/results.csv")), "/elsewhere/x.csv"])
    mlflow_cache._downloading["busy"] = 1
    part = mlflow_cache.artifacts_dir() / "part" / "eval" / "results.csv.part1.2"
    part.write_bytes(b"")
    try:
        _limit_bytes(0)
        out = mlflow_cache.trim(keep={"kept"})
    finally:
        mlflow_cache._downloading.clear()
    assert _left() == {"open", "kept", "busy", "part"}
    assert out["over"] and out["removed"] == 1
    # A ".part" left by a killed process long ago protects nothing.
    os.utime(part, (1, 1))
    mlflow_cache.trim(keep={"kept"})
    assert "part" not in _left()


def test_a_read_marks_its_run_used_unless_the_mcp_reads_it():
    _run("a", 100, 1000)
    _run("b", 100, 2000)
    path = str(mlflow_cache.cached_path("a", "eval/results.csv"))
    with fc.borrowing():
        mlflow_cache.mark_used(path)
    _limit_bytes(150)
    mlflow_cache.trim()
    assert _left() == {"b"}                            # the agent's read moved nothing

    _run("a", 100, 1000)
    os.utime(mlflow_cache.artifacts_dir() / "b", (2000, 2000))
    mlflow_cache.mark_used(path)                       # a tab reads it: now the most recent
    mlflow_cache.mark_used("/not/in/the/cache.csv")    # ignored
    mlflow_cache.trim()
    assert _left() == {"a"}
    assert mlflow_cache.run_of(path) == "a" and mlflow_cache.run_of("/tmp/a.csv") is None


def test_loading_a_cached_csv_marks_its_run_used(tiny_results_df):
    from lookin.core.data_manager import _read_csv_chunks

    path = mlflow_cache.cached_path("r1", "eval/results.csv")
    path.parent.mkdir(parents=True)
    tiny_results_df.to_csv(path, index=False)
    os.utime(path.parent.parent, (1000, 1000))
    _read_csv_chunks(str(path))
    assert (mlflow_cache.artifacts_dir() / "r1").stat().st_mtime > time.time() - 60


def test_a_download_registers_its_run_and_dates_it(monkeypatch):
    seen = []

    def fake_download(uri, run_id, artifact_path, dest, progress=None, total_hint=None):
        seen.append(dict(mlflow_cache._downloading))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"12345")

    monkeypatch.setattr(mlf, "download_artifact", fake_download)
    dest = mlflow_cache.download_cached("http://mlflow", "r1", "eval/results.csv", 5)
    assert seen == [{"r1": 1}] and mlflow_cache._downloading == {}
    assert dest.read_bytes() == b"12345"
    assert (mlflow_cache.artifacts_dir() / "r1").stat().st_mtime > time.time() - 60


def test_no_limit_by_default_the_command_line_wins_and_the_setting_is_kept(tmp_path):
    mlflow_cache.apply_limit_setting(None)
    assert mlflow_cache.limit_gb() is None
    mlflow_cache.set_limit_gb(20, forced=True)
    mlflow_cache.apply_limit_setting(5)
    assert mlflow_cache.limit_gb() == 20 and mlflow_cache.usage()["forced"]

    config = HomeConfig()
    assert config.download_cache_gb is None
    config.set_download_cache_gb(2.5)
    assert HomeConfig().download_cache_gb == 2.5
    config.set_download_cache_gb(None)
    assert HomeConfig().download_cache_gb is None


def test_the_web_server_protects_what_its_tabs_have_open():
    from lookin.web.server import WebApp

    app = WebApp()
    tab = app.store.get("tab1")
    tab.mode = "analysis"
    tab.current_workspace = SimpleNamespace(mount=SimpleNamespace(experiments=[
        SimpleNamespace(path="/c/r1/a.csv", embeddings_path="/c/r1/e.npz", prototypes_path=None)]))
    home = app.store.get("tab2")
    home.current_workspace = SimpleNamespace(mount=SimpleNamespace(experiments=[
        SimpleNamespace(path="/c/r2/a.csv", embeddings_path=None, prototypes_path=None)]))
    assert app.paths_in_use() == ["/c/r1/a.csv", "/c/r1/e.npz"]     # the tab on Home has nothing open
