"""The Decision Rule tab's support-based scores in a real session: chosen,
tuned, compared, checked, applied to every tab and restored with the
workspace; and the same through the MCP tools."""
from __future__ import annotations

import pytest

from lookin.core import decision_rule as dr
from lookin.core import support_rule as sr
from lookin.web import render
from lookin.web.server import WebApp
from lookin.web.session import RequestScope
from test_decision_rule_view import _act
from test_support_rule import _data


def _session(tmp_path):
    _data(tmp_path)
    app = WebApp()
    s = app.store.get("e" * 24, create=True)
    with RequestScope(s):
        render.boot(s, {})
    sources = s.view("sources")
    sources.set_dataset_path(str(tmp_path / "ds.csv"))
    assert sources.load_dataset_now(then_experiments=[("exp", str(tmp_path / "res.csv"))])
    assert s.state.dataset.row_filter == ("split", "test")
    return s


def _html(s):
    with RequestScope(s):
        html = render.render_view(s, "decision")
    assert "failed to render" not in html
    return html


def test_a_support_rule_is_chosen_tuned_compared_and_applied(tmp_path):
    s = _session(tmp_path)
    view = s.view("decision")
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    _act(s, lambda: view.on_source(value="support"))
    # No embeddings yet: said, nothing applied.
    assert "has no embeddings" in view.ctx.support_problem and not view.ctx.usable
    assert "Attach its embeddings" in _html(s)
    ok, _note = s.prototype_source.load_embeddings_for("exp", str(tmp_path / "emb.npz"))
    assert ok
    _act(s, lambda: view.on_support_column(value="split"))
    assert view.ctx.support_set is not None and view.ctx.support_set.n_rows == 600, view.ctx.support_problem
    assert "600 support rows" in _html(s)

    _act(s, view.on_support_tune)
    assert view.support_tuned is not None and not view.error, view.error
    _act(s, view.on_support_compare)
    assert [r["method"] for r in view.support_compare] == [sr.MODEL_ROW, *sr.METHOD_KEYS]
    _act(s, view.on_support_check)
    html = _html(s)
    assert "Similarity to own class mean" in html and "Nearest sub-centre" in html and "Tuned:" in html

    before = view.ctx.before.macro_f1
    _act(s, view.on_apply)
    rule = s.state.experiments["exp"].decision_rule
    assert rule["support"]["method"] == sr.METHOD_KNN and rule["support"]["n_support"] == 600
    assert view.out.after.macro_f1 > before
    with RequestScope(s):
        assert "Biased: exp" in render.render_top(s)
    assert "support rule" in _html(s)
    metrics = s.view("metrics")
    _act(s, lambda: render.AppActions(s).on_tab(tab="metrics"))
    assert metrics._metrics_cache["exp"].macro_f1 == pytest.approx(view.out.after.macro_f1)
    mount = s.view("sources").current_mount()
    assert dr.record_to_text(rule) == mount.experiments[0].decision_rule

    # "Use" on the model's row goes back to its scores.
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    _act(s, lambda: view.on_support_use(method=sr.MODEL_ROW))
    assert view.source == "model" and view.ctx.support_set is None


def test_the_method_carries_the_support_to_the_other_experiments(tmp_path):
    s = _session(tmp_path)
    s.prototype_source.load_embeddings_for("exp", str(tmp_path / "emb.npz"))
    view = s.view("decision")
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    _act(s, lambda: view.on_source(value="support"))
    _act(s, lambda: view.on_support_column(value="split"))
    _act(s, lambda: view.on_support_method(value=sr.METHOD_CLASS_MEAN))
    _act(s, lambda: view.on_method_biases(value=False))
    view.apply_to = {"exp"}
    assert "Tune the support rule on each one" in _html(s)
    _act(s, view.on_apply_many)
    rule = s.state.experiments["exp"].decision_rule
    assert rule["support"]["method"] == sr.METHOD_CLASS_MEAN
    assert all(b == 0.0 for b in rule["biases"].values())
    assert s.state.decision_method["support"]["tune"] is True
    assert "Nearest class mean" in dr.describe_method(s.state.decision_method)


# ---- the MCP tools ---------------------------------------------------------------

@pytest.fixture
def workspace(tmp_path, monkeypatch):
    from lookin.core import agent_actions as actions
    from lookin.core import agent_tools as tools
    from lookin.core import library as lib

    lib.set_library_root(tmp_path / "library")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tools.clear_cache()
    _data(tmp_path)
    ws = actions.create_workspace("Support", dataset_path=str(tmp_path / "ds.csv"))
    actions.add_experiment(ws["id"], str(tmp_path / "res.csv"), name="exp", embeddings=str(tmp_path / "emb.npz"))
    path = next(w.path for w in lib.list_workspaces() if w.id == ws["id"])

    def split_on_test(fresh):
        fresh.mount.row_filter_col, fresh.mount.row_filter_value = "split", "test"
        return True
    lib.update_workspace(path, split_on_test)
    yield ws["id"]
    lib.set_library_root(None)
    tools.clear_cache()


def test_an_agent_tunes_compares_and_applies_a_support_rule(workspace):
    from lookin.core import agent_actions as actions
    from lookin.core import agent_tools as tools

    with pytest.raises(ValueError, match="support.method must be one of"):
        tools.tune_decision_rule(workspace, "exp", support={"method": "svm"})
    tuned = tools.tune_decision_rule(workspace, "exp", support={"method": "knn"}, fit_biases=False,
                                     compare_support_rules=True, check_support=True)
    assert tuned["support"]["method"] == "knn" and tuned["support_rows"] == 600
    assert tuned["support_tuning"]["settings_tried"] > 1
    assert [r["rule"] for r in tuned["support_rules_compared"]] == [sr.MODEL_ROW, *sr.METHOD_KEYS]
    assert [r["rows"] for r in tuned["support_compactness"]] == ["Support rows", "Tuning rows", "Evaluated rows"]
    assert set(tuned["biases"].values()) == {0.0}
    evaluated = tuned["evaluated"]["macro_f1"]
    assert evaluated["with_biases"] > evaluated["plain_argmax"]

    applied = actions.apply_decision_rule(workspace, "exp", None, support=tuned["support"])
    assert "k nearest neighbours" in applied["rule"]
    after = tools.get_metrics(workspace)
    assert after["experiments"][0]["macro_f1"] == pytest.approx(evaluated["with_biases"], abs=1e-3)
    assert any("k nearest neighbours" in w for w in after["warnings"])

    method = actions.apply_decision_method(workspace, support={"method": "class_mean"}, fit_biases=False)
    assert "Nearest class mean" in method["applied"]["exp"]["rule"], method
    assert actions.revert_decision_rule(workspace, "exp")["reverted"] is True
