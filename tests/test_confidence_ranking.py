"""Crops ranked by a score: the same ranking in the Confidence tab's table,
its carousel and its CSV export."""
from __future__ import annotations

import io

import pandas as pd
import pytest

from lookin.core import confidence_ranking as cr
from lookin.web import render
from lookin.web.session import RequestScope
from test_decision_rule_view import _act, _data, _session


def test_rank_by_confidence_and_by_one_class_score(tmp_path):
    _data(tmp_path, 4)
    s = _session(tmp_path)
    state = s.state
    rows = cr.rank_rows(state, "exp", true_label="class_00", predicted_label="class_01")
    assert len(rows) and (rows["label"] == "class_00").all() and (rows["predicted_label"] == "class_01").all()
    assert rows[cr.RANK_COL].is_monotonic_decreasing and list(rows[cr.RANK_POSITION_COL])[:2] == [1, 2]
    by_class = cr.rank_rows(state, "exp", score_of="class_02", ascending=True)
    assert by_class[cr.RANK_COL].is_monotonic_increasing
    assert by_class[cr.RANK_COL].iloc[0] == pytest.approx(by_class["class_02"].min())
    wrong = cr.rank_rows(state, "exp", outcome=cr.OUTCOME_WRONG)
    assert not wrong["correct"].any()
    with pytest.raises(ValueError):
        cr.rank_rows(state, "exp", score_of="nope")
    out = cr.export_frame(state, "exp", rows, with_scores=True)
    assert list(out.columns[:6]) == ["rank", "uuid", "crop", "true_label", "predicted_label", "confidence"]
    assert "score:class_03" in out.columns


def test_the_confidence_tab_draws_and_exports_the_ranking(tmp_path):
    _data(tmp_path, 4)
    s = _session(tmp_path)
    view = s.view("confidence")
    _act(s, lambda: render.AppActions(s).on_tab(tab="confidence"))
    _act(s, lambda: view.on_rk(field="true", value="class_00"))
    _act(s, lambda: view.on_rk(field="pred", value="class_01"))
    with RequestScope(s):
        html = render.render_view(s, "confidence")
    assert "Ranked by score" in html and "failed to render" not in html
    downloads = []
    s.put_download = lambda data, name, kind: downloads.append((data, name)) or "k"
    s.cmd = lambda **_: None
    _act(s, view.on_rk_export)
    frame = pd.read_csv(io.BytesIO(downloads[0][0]))
    assert (frame["true_label"] == "class_00").all() and frame["rank"].iloc[0] == 1
    _act(s, lambda: view.on_rk_view(start=1))
