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


def test_predicted_as_offers_the_experiment_classes_not_the_dataset_labels(tmp_path):
    """"Predicted as" and "Rank by" used to list the dataset's true labels:
    a class only the model has could not be picked, and a class the model
    never outputs was offered and matched nothing."""
    _data(tmp_path, 4)
    dataset = pd.read_csv(tmp_path / "dataset.csv")
    dataset.loc[dataset.index[::7], "label"] = "unlabelled"      # a true class the model does not have
    dataset.to_csv(tmp_path / "dataset.csv", index=False)
    results = pd.read_csv(tmp_path / "res_results.csv")
    results["class_99"] = 0.0                                     # a class the dataset never uses
    results.loc[results.index[::5], "class_99"] = 5.0
    results.to_csv(tmp_path / "res_results.csv", index=False)
    s = _session(tmp_path)
    view = s.view("confidence")
    _act(s, lambda: render.AppActions(s).on_tab(tab="confidence"))
    assert view._predictable() == ["class_00", "class_01", "class_02", "class_03", "class_99"]
    _act(s, lambda: view.on_rk(field="pred", value="unlabelled"))
    assert view.rk_pred == ""
    _act(s, lambda: view.on_rk(field="pred", value="class_99"))
    _act(s, lambda: view.on_rk(field="score_of", value="class_99"))
    _act(s, lambda: view.on_rk(field="true", value="unlabelled"))
    assert (view.rk_pred, view.rk_score_of, view.rk_true) == ("class_99", "class_99", "unlabelled")
    rows, error = view._ranked()
    assert not error and len(rows) and (rows["predicted_label"] == "class_99").all()
    with RequestScope(s):
        html = render.render_view(s, "confidence")
    section = html[html.index("Ranked by score"):]
    predicted_as = section[section.index("Predicted as"):section.index("</select>", section.index("Predicted as"))]
    assert "class_99" in predicted_as and "unlabelled" not in predicted_as
