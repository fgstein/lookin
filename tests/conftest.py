"""Shared fixtures.

Everything here builds tiny in-memory or tmp_path data, so nothing needs a
browser, a server or the bundled example dataset.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lookin.core.data_manager import AppState, ColumnConfig


@pytest.fixture
def tiny_dataset_df() -> pd.DataFrame:
    """Six crops, three classes, one column of each metadata kind."""
    return pd.DataFrame({
        "uuid": ["a", "b", "c", "d", "e", "f"],
        "crop": [f"crops/{u}.png" for u in "abcdef"],
        "label": ["cat", "cat", "dog", "dog", "bird", "bird"],
        "flag": [0, 1, 0, 1, 0, 1],                      # binary
        "site": ["north", "north", "south", "south", "east", "east"],  # categorical (3 values)
        "area": [1.5, 2.5, 3.5, 4.5, 5.5, 6.5],          # numeric
        "note": [f"free text {i}" for i in range(6)],     # high cardinality (with the cap lowered)
    })


@pytest.fixture
def tiny_results_df() -> pd.DataFrame:
    """Scores for the same six uuids: rows 0-3 predicted right, 4-5 wrong."""
    return pd.DataFrame({
        "uuid": ["a", "b", "c", "d", "e", "f"],
        "cat":  [0.8, 0.7, 0.1, 0.2, 0.1, 0.1],
        "dog":  [0.1, 0.2, 0.8, 0.7, 0.1, 0.8],
        "bird": [0.1, 0.1, 0.1, 0.1, 0.8, 0.1],
        "label": ["cat", "cat", "dog", "dog", "bird", "dog"],  # ignored as a score column
    })


@pytest.fixture
def dataset_csv(tmp_path, tiny_dataset_df):
    path = tmp_path / "dataset.csv"
    tiny_dataset_df.to_csv(path, index=False)
    return path


@pytest.fixture
def results_csv(tmp_path, tiny_results_df):
    path = tmp_path / "results_exp_results.csv"
    tiny_results_df.to_csv(path, index=False)
    return path


@pytest.fixture
def loaded_state(dataset_csv, results_csv) -> AppState:
    """An AppState with the dataset and one experiment loaded."""
    state = AppState()
    state.load_dataset(str(dataset_csv), ColumnConfig())
    state.add_experiment(str(results_csv), "exp")
    return state


@pytest.fixture
def embeddings_npz(tmp_path):
    """A sidecar covering only four of the six uuids -- partial coverage is
    normal, not an error (see Experiment.aligned_embeddings)."""
    path = tmp_path / "emb.npz"
    np.savez(
        path,
        uuid=np.array(["a", "b", "c", "d"], dtype="<U8"),
        embeddings=np.eye(4, 3, dtype=np.float32),
    )
    return path


@pytest.fixture(autouse=True)
def _stop_web_jobs():
    """Stop the background rebuilds a web test started before the next test.

    Every web job runs behind the process-wide heavy-work lock (see
    session.Job), and a test that opens every tab leaves a projection or a
    chart still computing when it returns: the next test's own job then
    waited behind it, and a test giving its job a few seconds to start
    failed now and then. Each job is asked to stop, then waited for."""
    import time

    from lookin.web import session as web_session

    jobs = []
    original = web_session.Job.__init__

    def tracking_init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        jobs.append(self)

    web_session.Job.__init__ = tracking_init
    try:
        yield
    finally:
        web_session.Job.__init__ = original
        for job in jobs:
            job.cancel()
        deadline = time.monotonic() + 60
        while any(job.busy for job in jobs) and time.monotonic() < deadline:
            time.sleep(0.05)


@pytest.fixture(autouse=True)
def _empty_file_cache():
    """Every test starts with an empty file cache (core/file_cache.py), so a
    frame read by one test is never what another one sees."""
    from lookin.core.file_cache import FileCache

    FileCache.get().clear()
    yield
    FileCache.get().clear()


@pytest.fixture(autouse=True)
def _no_download_limit():
    """No test inherits another's download cache limit or open-workspace
    provider (core/mlflow_cache.py keeps them for the process)."""
    from lookin.core import mlflow_cache

    def reset():
        mlflow_cache._limit_gb, mlflow_cache._limit_forced, mlflow_cache._in_use = None, False, None
    reset()
    yield
    reset()
