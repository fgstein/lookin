"""The Decision Rule tab in a real session: it tunes on the validation rows
of the dataset CSV, applies the rule to every tab, and reverts it; past
FOCUS_MAX classes it shows the focus set."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from lookin.core import decision_rule as dr
from lookin.web import render
from lookin.web.server import WebApp
from lookin.web.session import RequestScope


def _data(tmp_path, k: int, n: int = 1500):
    rng = np.random.default_rng(0)
    labels = [f"class_{i:02d}" for i in range(k)]
    prior = np.linspace(3, 1, k)
    prior /= prior.sum()
    y = rng.choice(k, n, p=prior)
    logits = rng.normal(size=(n, k))
    logits[np.arange(n), y] += 1.5
    logits += np.log(prior)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    uuids = [f"u{i}" for i in range(n)]
    split = np.where(np.arange(n) % 3 == 0, "val", "test")
    pd.DataFrame({"uuid": uuids, "crop": [f"{u}.png" for u in uuids], "label": [labels[i] for i in y],
                  "split": split}).to_csv(tmp_path / "dataset.csv", index=False)
    results = pd.DataFrame(p, columns=labels)
    results.insert(0, "uuid", uuids)
    results.to_csv(tmp_path / "res_results.csv", index=False)


def _session(tmp_path):
    app = WebApp()
    s = app.store.get("d" * 24, create=True)
    with RequestScope(s):
        render.boot(s, {})
    sources = s.view("sources")
    sources.set_dataset_path(str(tmp_path / "dataset.csv"))
    assert sources.load_dataset_now(then_experiments=[("exp", str(tmp_path / "res_results.csv"))])
    assert s.state.dataset.row_filter == ("split", "test")
    return s


def _idle(s):
    for _ in range(3000):
        if not any(j.busy for j in list(s._jobs.values())):
            return
        time.sleep(0.02)
    raise AssertionError("still running")


def _act(s, fn):
    with RequestScope(s):
        fn()
    _idle(s)


@pytest.mark.parametrize("k", [6, 25])
def test_tune_on_validation_apply_and_revert(tmp_path, k):
    _data(tmp_path, k)
    s = _session(tmp_path)
    view = s.view("decision")
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    assert not view.error, view.error
    assert view.ctx.pool.n_rows == 500 and view.ctx.check.blocking is None
    assert view.class_focus.many == (k > 20)
    _act(s, view.on_compute)
    assert view.fit is not None and view.fit.result.objective_after > view.fit.result.objective_before
    with RequestScope(s):
        html = render.render_view(s, "decision")
    assert "failed to render" not in html and "Tuning on 500 validation rows" in html
    before = s.view("decision").ctx.before.macro_f1
    _act(s, view.on_apply)
    rule = s.state.experiments["exp"].decision_rule
    assert rule["tuned_on"] == dr.POOL_VAL and rule["n_rows"] == 500
    with RequestScope(s):
        assert "Biased: exp" in render.render_top(s)
    metrics = s.view("metrics")
    _act(s, lambda: render.AppActions(s).on_tab(tab="metrics"))
    assert not metrics.error
    shown = metrics._metrics_cache["exp"].macro_f1
    assert shown == pytest.approx(view.out.after.macro_f1)
    assert shown != pytest.approx(before)
    # the workspace mount carries the rule
    mount = s.view("sources").current_mount()
    assert dr.record_to_text(rule) == mount.experiments[0].decision_rule
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    _act(s, view.on_revert)
    assert s.state.experiments["exp"].decision_rule is None
    with RequestScope(s):
        assert "Biased" not in render.render_top(s)


def test_tuning_on_the_evaluated_rows_is_said_and_measured(tmp_path):
    _data(tmp_path, 5)
    s = _session(tmp_path)
    view = s.view("decision")
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    _act(s, lambda: view.on_pool(value=dr.POOL_TEST))
    _act(s, view.on_compute)
    assert view.fit.cross is not None
    with RequestScope(s):
        html = render.render_view(s, "decision")
    assert "Tuning on the 1,000 evaluated rows themselves" in html and "Optimism" in html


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
    _data(tmp_path, 6)
    ws = actions.create_workspace("Rule", dataset_path=str(tmp_path / "dataset.csv"))
    actions.add_experiment(ws["id"], str(tmp_path / "res_results.csv"), name="exp")
    path = next(w.path for w in lib.list_workspaces() if w.id == ws["id"])

    def split_on_test(fresh):
        fresh.mount.row_filter_col, fresh.mount.row_filter_value = "split", "test"
        return True
    lib.update_workspace(path, split_on_test)
    yield ws["id"]
    lib.set_library_root(None)
    tools.clear_cache()


def test_an_agent_tunes_applies_and_reverts(workspace):
    from lookin import mcp_server
    from lookin.core import agent_actions as actions
    from lookin.core import agent_tools as tools

    tuned = tools.tune_decision_rule(workspace, "exp")
    assert tuned["tuned_on"] == "val" and tuned["tuning_rows"] == 500 and tuned["evaluated_rows"] == 1000
    assert tuned["objective_on_tuning_rows"]["fitted"] > tuned["objective_on_tuning_rows"]["all_biases_zero"]
    assert tuned["biases"][tuned["reference_class"]] == 0.0 and "decision" in tuned["open_url"]
    applied = actions.apply_decision_rule(workspace, "exp", tuned["biases"])
    assert applied["tuning_rows"] == 500
    after = tools.get_metrics(workspace)
    assert after["experiments"][0]["macro_f1"] == pytest.approx(tuned["evaluated"]["macro_f1"]["with_biases"], abs=1e-3)
    assert any("decision rule" in w for w in after["warnings"])
    with pytest.raises(ValueError, match="no score column"):
        actions.apply_decision_rule(workspace, "exp", {"not_a_class": 1.0})
    assert actions.revert_decision_rule(workspace, "exp")["reverted"] is True
    assert actions.revert_decision_rule(workspace, "exp")["reverted"] is False
    plain = tools.get_metrics(workspace)
    assert plain["experiments"][0]["macro_f1"] == pytest.approx(tuned["evaluated"]["macro_f1"]["plain_argmax"], abs=1e-3)
    on_test = tools.tune_decision_rule(workspace, "exp", tune_on="test")
    assert on_test["cross_fit"]["held_out"] is not None and any("optimistic" in w for w in on_test["warnings"])
    assert "tune_decision_rule" in {t.__name__ for t in mcp_server.READ_TOOLS}
    assert {"apply_decision_rule", "revert_decision_rule"} <= {t.__name__ for t in mcp_server.WRITE_TOOLS}


def test_an_open_tab_follows_a_rule_applied_by_an_agent(workspace, tmp_path):
    from lookin.core import agent_actions as actions
    from lookin.core import agent_tools as tools
    from lookin.core import library as lib
    from lookin.web.views.workspaces import follow_workspace

    s = _session(tmp_path)
    s.current_workspace = next(w for w in lib.list_workspaces() if w.id == workspace)
    tuned = tools.tune_decision_rule(workspace, "exp")
    actions.apply_decision_rule(workspace, "exp", tuned["biases"])
    fresh = next(w for w in lib.list_workspaces() if w.id == workspace)
    with RequestScope(s):
        assert follow_workspace(s, fresh)
    assert s.state.experiments["exp"].decision_rule["n_rows"] == 500
    actions.revert_decision_rule(workspace, "exp")
    fresh = next(w for w in lib.list_workspaces() if w.id == workspace)
    with RequestScope(s):
        assert follow_workspace(s, fresh)
    assert s.state.experiments["exp"].decision_rule is None


def _second_results(tmp_path):
    """Another network on the same rows: its scores shifted toward class 0,
    so its own biases differ from the first one's."""
    results = pd.read_csv(tmp_path / "res_results.csv")
    cols = [c for c in results.columns if c != "uuid"]
    p = results[cols].to_numpy()
    p[:, 0] *= 3.0
    p /= p.sum(axis=1, keepdims=True)
    results[cols] = p
    results.to_csv(tmp_path / "other_results.csv", index=False)


def test_one_method_fitted_to_several_experiments_and_compared_in_metrics(tmp_path):
    _data(tmp_path, 6)
    _second_results(tmp_path)
    app = WebApp()
    s = app.store.get("e" * 24, create=True)
    with RequestScope(s):
        render.boot(s, {})
    sources = s.view("sources")
    sources.set_dataset_path(str(tmp_path / "dataset.csv"))
    assert sources.load_dataset_now(then_experiments=[("exp", str(tmp_path / "res_results.csv")),
                                                      ("other", str(tmp_path / "other_results.csv"))])
    view = s.view("decision")
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    assert view.apply_to == {"other"}
    _act(s, lambda: view.on_apply_to_all(value="all"))
    _act(s, view.on_apply_many)
    rules = {n: s.state.experiments[n].decision_rule for n in ("exp", "other")}
    assert all(rules.values())
    assert rules["exp"]["biases"] != rules["other"]["biases"]
    assert rules["exp"]["method"]["objective"] == dr.OBJ_MACRO_F1
    assert s.state.decision_method["objective"] == dr.OBJ_MACRO_F1
    with RequestScope(s):
        html = render.render_view(s, "decision")
    assert "Same method, other experiments" in html and "failed to render" not in html

    metrics = s.view("metrics")
    _act(s, lambda: render.AppActions(s).on_tab(tab="metrics"))
    _act(s, lambda: metrics.on_rule_mode(value="both"))
    keys = list(metrics._render_inputs[0])
    assert keys == ["exp", "exp · plain argmax", "other", "other · plain argmax"]
    plain = metrics._render_inputs[0]["exp · plain argmax"]
    ruled = metrics._render_inputs[0]["exp"]
    assert plain.macro_f1 != ruled.macro_f1
    with RequestScope(s):
        html = render.render_view(s, "metrics")
    assert "plain argmax" in html and "failed to render" not in html
    _act(s, lambda: metrics.on_cell(experiment="exp · plain argmax", true="class_00", pred="class_00"))

    # The Sources switch: a third experiment loaded afterwards gets its own.
    _act(s, view.on_revert_many)
    assert not s.state.experiments["exp"].decision_rule
    _act(s, lambda: sources.on_auto_rule(value=True))
    _idle(s)
    for _ in range(500):
        if not sources.auto_rule_busy:
            break
        time.sleep(0.02)
    assert all(s.state.experiments[n].decision_rule for n in ("exp", "other"))
    mount = sources.current_mount()
    assert mount.decision_auto is True and mount.decision_method["objective"] == dr.OBJ_MACRO_F1
    ok, _msg = sources.add_experiment_from_path(str(tmp_path / "other_results.csv"), "third")
    assert ok and s.state.experiments["third"].decision_rule


def test_method_round_trips_and_ignores_missing_classes():
    method = dr.normalize_method({"objective": dr.OBJ_WEIGHTED_F1, "excluded": ["b", "zz"], "locked": ["a"],
                                  "max_abs_bias": "2", "tune_on": "nonsense"})
    assert method["tune_on"] == dr.POOL_VAL and method["max_abs_bias"] == 2.0
    spec = dr.spec_for(method, ["a", "b", "c"])
    assert spec.classes == ("a", "c") and spec.locked == ("a",)
    assert "Weighted F1" in dr.describe_method(method) or "weighted" in dr.describe_method(method).lower()
