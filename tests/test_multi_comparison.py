"""Several experiments compared crop by crop (core/multi_comparison.py).

Built so every summary number can be checked by hand: seven crops, three
experiments, every pattern that matters present at least once, and one
crop missing from one experiment.
"""
from __future__ import annotations

import pandas as pd
import pytest

from lookin.core import multi_comparison as mc
from lookin.core.data_manager import AppState, ColumnConfig

CLASSES = ["cat", "dog", "bird"]


def _write_results(path, uuids, predicted, confidence=0.9):
    rows = []
    for pred in predicted:
        row = {c: (1.0 - confidence) / (len(CLASSES) - 1) for c in CLASSES}
        row[pred] = confidence
        rows.append(row)
    df = pd.DataFrame(rows, columns=CLASSES)
    df.insert(0, "uuid", list(uuids))
    df.to_csv(path, index=False)


@pytest.fixture
def state(tmp_path):
    """
        uuid  true  A     B     C     pattern
        a     cat   cat   cat   cat   111  all right
        b     cat   dog   dog   dog   000  all wrong, same class
        c     dog   cat   bird  cat   000  all wrong, split
        d     dog   dog   cat   cat   100  only A right
        e     bird  bird  bird  cat   110  only C wrong
        f     bird  cat   bird  bird  011  only A wrong
        g     cat   cat   cat   --    (not in C: excluded)
    """
    df = pd.DataFrame({"uuid": list("abcdefg"), "crop": [f"crops/{u}.png" for u in "abcdefg"],
                       "label": ["cat", "cat", "dog", "dog", "bird", "bird", "cat"]})
    df.to_csv(tmp_path / "dataset.csv", index=False)
    _write_results(tmp_path / "a.csv", list("abcdefg"), ["cat", "dog", "cat", "dog", "bird", "cat", "cat"])
    _write_results(tmp_path / "b.csv", list("abcdefg"), ["cat", "dog", "bird", "cat", "bird", "bird", "cat"])
    _write_results(tmp_path / "c.csv", list("abcdef"), ["cat", "dog", "cat", "cat", "cat", "bird"])
    st = AppState()
    st.load_dataset(str(tmp_path / "dataset.csv"), ColumnConfig())
    for name in "ABC":
        st.add_experiment(str(tmp_path / f"{name.lower()}.csv"), name)
    return st


def test_patterns_on_the_common_crops(state):
    joined = mc.build(state, ["A", "B", "C"])
    assert sorted(joined["uuid"]) == list("abcdef")
    assert dict(zip(joined["uuid"], joined[mc.COL_PATTERN])) == {
        "a": "111", "b": "000", "c": "000", "d": "100", "e": "110", "f": "011"}


def test_summary_numbers(state):
    diff = mc.compare(state, ["A", "B", "C"])
    assert diff.n_common == 6 and diff.n_excluded == 1
    assert diff.groups == {mc.GROUP_ALL_RIGHT: 1, mc.GROUP_MIXED: 3,
                           mc.GROUP_ALL_WRONG_SAME: 1, mc.GROUP_ALL_WRONG_SPLIT: 1}
    assert diff.accuracy == pytest.approx({"A": 3 / 6, "B": 3 / 6, "C": 2 / 6})
    assert diff.only_right == {"A": 1, "B": 0, "C": 0}
    assert diff.only_wrong == {"A": 1, "B": 0, "C": 1}
    assert diff.oracle_accuracy == pytest.approx(4 / 6)
    # majority: a cat ok, b dog no, c cat no, d cat no, e bird ok, f bird ok
    assert diff.majority_accuracy == pytest.approx(3 / 6)
    assert int(diff.patterns["count"].sum()) == 6
    assert diff.patterns.iloc[0]["pattern"] == "000" and diff.patterns.iloc[0]["count"] == 2


def test_shared_errors_matrix(state):
    diff = mc.compare(state, ["A", "B", "C"])
    m = diff.shared_errors
    assert m.loc["A", "A"] == 3 and m.loc["C", "C"] == 4
    assert m.loc["A", "C"] == m.loc["C", "A"] == 2       # b, c
    assert m.loc["B", "C"] == 3                           # b, c, d


def test_rows_for_groups_and_patterns(state):
    joined = mc.build(state, ["A", "B", "C"])
    assert list(mc.rows_for_group(joined, mc.GROUP_ALL_WRONG_SAME)["uuid"]) == ["b"]
    assert list(mc.rows_for_group(joined, mc.GROUP_ALL_WRONG_SPLIT)["uuid"]) == ["c"]
    assert sorted(mc.rows_for_group(joined, mc.GROUP_MIXED)["uuid"]) == ["d", "e", "f"]
    assert list(mc.rows_for_pattern(joined, "100")["uuid"]) == ["d"]
    assert sorted(mc.rows_shared_errors(joined, 0, 2)["uuid"]) == ["b", "c"]


def test_per_class_worst_first(state):
    per = mc.compare(state, ["A", "B", "C"]).per_class.set_index("label")
    assert per.loc["dog", "all_wrong"] == 1 and per.loc["dog", "mixed"] == 1
    assert per.index[0] in ("cat", "dog")       # 1 of 2 all wrong; bird has none
    assert per.loc["bird", "all_wrong"] == 0 and per.loc["bird", "oracle"] == 1.0


def test_refuses_too_few_or_unknown(state):
    with pytest.raises(ValueError):
        mc.build(state, ["A"])
    with pytest.raises(KeyError):
        mc.build(state, ["A", "nope"])


def test_against_a_baseline_on_shared_draws(state):
    joined = mc.build(state, ["A", "B", "C"])
    out = mc.against_baseline(joined, ["A", "B", "C"], "B", resamples=50)
    assert out["baseline"] == "B" and set(out["candidates"]) == {"A", "C"}
    assert out["candidates"]["A"]["accuracy"]["value"] == pytest.approx(0.0)      # 3/6 each
    assert out["candidates"]["C"]["accuracy"]["value"] == pytest.approx(-1 / 6)
    assert set(out["best_share"]) == {"A", "B", "C"} and sum(out["best_share"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="not among"):
        mc.against_baseline(joined, ["A", "B", "C"], "Z")


def test_a_uuid_repeated_in_an_experiment_counts_once(state, tmp_path):
    """Without this, a repeated uuid multiplies out across the inner joins."""
    _write_results(tmp_path / "d.csv", list("abcdefgaa"), ["cat", "dog", "cat", "dog", "bird", "cat", "cat",
                                                           "dog", "dog"])
    state.add_experiment(str(tmp_path / "d.csv"), "D")
    joined = mc.build(state, ["A", "D"])
    assert sorted(joined["uuid"]) == list("abcdefg")
    diff = mc.compare(state, ["A", "D"], joined=joined)
    assert diff.n_common == 7 and diff.n_excluded == 0 and diff.n_duplicates >= 2
