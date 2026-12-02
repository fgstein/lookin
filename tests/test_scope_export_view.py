"""The Export to Scope tab in a real session, and the Decision Rule tab's
classes out of the decision: a background class put out of the decision,
the rule applied, and the experiment written back into a tree of prediction
files that Scope reads as Lookin decides."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lookin.core import decision_rule as dr
from lookin.core import detection_export as de
from lookin.web import render
from lookin.web.server import WebApp
from lookin.web.session import RequestScope

LABELS = ["sedan", "truck", "tank", "sky"]


def _data(tmp_path: Path, n: int = 600):
    rng = np.random.default_rng(0)
    y = rng.integers(0, len(LABELS), n)
    logits = rng.normal(size=(n, len(LABELS)))
    logits[np.arange(n), y] += 1.5
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    uuids = [f"u{i}" for i in range(n)]
    split = np.where(np.arange(n) % 3 == 0, "val", "test")
    pd.DataFrame({"uuid": uuids, "crop": [f"{u}.png" for u in uuids], "label": [LABELS[i] for i in y],
                  "split": split}).to_csv(tmp_path / "dataset.csv", index=False)
    results = pd.DataFrame(p, columns=LABELS)
    results.insert(0, "uuid", uuids)
    results.to_csv(tmp_path / "res_results.csv", index=False)
    # Ten detections per image; the test rows are the pool.
    tree = tmp_path / "tree" / "INPUT"
    pool = []
    test = [i for i in range(n) if split[i] == "test"]
    for start in range(0, len(test), 10):
        image = f"site_{start // 100}/img_{start:04d}"
        lines = ["tlx,tly,brx,bry,score,old"]
        for index, i in enumerate(test[start:start + 10]):
            box = (f"{index}.5", "10", f"{index + 20}.25", "40")
            lines.append(f"{','.join(box)},0.{80 + index:02d},1.0")
            pool.append({"uuid": uuids[i], "img": f"{image}.tif", "index": index, "tlx": box[0], "tly": box[1],
                         "brx": box[2], "bry": box[3], "score": f"0.{80 + index:02d}"})
        path = tree / f"{image}.out"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")
    pd.DataFrame(pool).to_csv(tmp_path / "pool.csv", index=False)


def _session(tmp_path):
    app = WebApp()
    s = app.store.get("e" * 24, create=True)
    with RequestScope(s):
        render.boot(s, {})
    sources = s.view("sources")
    sources.set_dataset_path(str(tmp_path / "dataset.csv"))
    assert sources.load_dataset_now(then_experiments=[("exp", str(tmp_path / "res_results.csv"))])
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


def test_out_of_decision_in_the_tab_then_export_to_scope(tmp_path):
    _data(tmp_path)
    s = _session(tmp_path)
    rule_view = s.view("decision")
    _act(s, lambda: render.AppActions(s).on_tab(tab="decision"))
    _act(s, lambda: rule_view.on_out_of_decision(label="sky", value=True))
    assert rule_view.out.n_out_rows > 0
    _act(s, rule_view.on_compute)
    assert rule_view.fit is not None and rule_view.fit.result.biases[LABELS.index("sky")] == 0.0
    with RequestScope(s):
        html = render.render_view(s, "decision")
    assert "failed to render" not in html and "Out of the decision: sky" in html
    _act(s, rule_view.on_apply)
    rule = s.state.experiments["exp"].decision_rule
    assert dr.record_out_labels(rule) == ["sky"]
    merged = s.state.merged("exp")
    assert "sky" not in set(merged["predicted_label"])

    view = s.view("scope")
    _act(s, lambda: render.AppActions(s).on_tab(tab="scope"))
    assert view.background == {"sky"}  # the rule's classes out of the decision, ticked by default
    _act(s, lambda: view.on_field(which="pool_path", value=str(tmp_path / "pool.csv")))
    _act(s, lambda: view.on_field(which="tree_path", value=str(tmp_path / "tree")))
    _act(s, lambda: view.on_field(which="out_root", value=str(tmp_path / "out")))
    _act(s, lambda: view.on_target(label="sedan", value="small"))
    _act(s, lambda: view.on_target(label="truck", value="small"))
    _act(s, lambda: view.on_write())
    assert view.result is None and "Check the export" in view.message  # no write before a check
    _act(s, view.on_check)
    assert not view.error, view.error
    assert view.plan is not None and view.plan.ok, view.plan.blocking
    assert view.plan.columns == ["small", "tank"]
    assert view.plan.summary is not None and view.plan.summary.rows > 0
    with RequestScope(s):
        html = render.render_view(s, "scope")
    assert "failed to render" not in html and "Ready to write" in html and "untouched" in html
    _act(s, view.on_write)
    assert view.result is not None and view.result.verified, view.result and view.result.problems
    folder = Path(view.result.folder)
    first = (folder / "INPUT" / "site_0" / "img_0000.out").read_text().splitlines()
    assert first[0] == "tlx,tly,brx,bry,score,small,tank"
    assert first[1].startswith("0.5,10,20.25,40,0.80,")
    # a second write under the same name is refused, and says why
    _act(s, view.on_check)
    assert not view.plan.ok and any("never overwrites" in b for b in view.plan.blocking)
    with RequestScope(s):
        html = render.render_view(s, "scope")
    assert "never overwrites" in html


def test_reject_mode_is_explained_and_lowers_the_score(tmp_path):
    _data(tmp_path)
    s = _session(tmp_path)
    view = s.view("scope")
    _act(s, lambda: render.AppActions(s).on_tab(tab="scope"))
    _act(s, lambda: view.on_background(label="sky", value=True))
    _act(s, lambda: view.on_mode(value=de.MODE_REJECT))
    with RequestScope(s):
        html = render.render_view(s, "scope")
    assert "1 - P(background)" in html and "softly" in html
    for which, value in (("pool_path", tmp_path / "pool.csv"), ("tree_path", tmp_path / "tree"),
                         ("out_root", tmp_path / "out"), ("export_name", "rej")):
        _act(s, lambda w=which, v=value: view.on_field(which=w, value=str(v)))
    _act(s, view.on_check)
    assert view.plan.ok, view.plan.blocking
    _act(s, view.on_write)
    assert view.result.verified, view.result.problems
    lines = (tmp_path / "out" / "rej" / "INPUT" / "site_0" / "img_0000.out").read_text().splitlines()
    scores = [float(line.split(",")[4]) for line in lines[1:]]
    assert all(s_ <= d + 1e-9 for s_, d in zip(scores, [0.80 + i / 100 for i in range(10)]))
    assert any(s_ < d - 1e-3 for s_, d in zip(scores, [0.80 + i / 100 for i in range(10)]))


def test_an_agent_tunes_out_of_the_decision_and_exports(tmp_path, monkeypatch):
    import json

    from lookin import mcp_server
    from lookin.core import agent_actions as actions
    from lookin.core import agent_tools as tools
    from lookin.core import library as lib

    lib.set_library_root(tmp_path / "library")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    tools.clear_cache()
    try:
        _data(tmp_path)
        ws = actions.create_workspace("Scope", dataset_path=str(tmp_path / "dataset.csv"))
        actions.add_experiment(ws["id"], str(tmp_path / "res_results.csv"), name="exp")
        path = next(w.path for w in lib.list_workspaces() if w.id == ws["id"])

        def split_on_test(fresh):
            fresh.mount.row_filter_col, fresh.mount.row_filter_value = "split", "test"
            return True
        lib.update_workspace(path, split_on_test)

        tuned = json.loads(mcp_server.tune_decision_rule(ws["id"], "exp", out_of_decision=["sky"]))
        assert tuned["out_of_decision"] == ["sky"] and tuned["biases"]["sky"] == 0.0
        assert tuned["evaluated_rows_left_out"] > 0
        biases = {k: v for k, v in tuned["biases"].items() if k != "sky"}
        applied = json.loads(mcp_server.apply_decision_rule(ws["id"], "exp", biases, out_of_decision=["sky"]))
        assert applied["out_of_decision"] == ["sky"], applied

        args = dict(pool=str(tmp_path / "pool.csv"), out_root=str(tmp_path / "out"), tree=str(tmp_path / "tree"),
                    background=["sky"], mapping={"sedan": "small", "truck": "small"})
        checked = json.loads(mcp_server.check_scope_export(ws["id"], "exp", **args))
        assert checked["can_write"] is True and checked["written_columns"] == ["small", "tank"], checked
        assert "untouched" in checked["score_meaning"] and "tab=scope" in checked["open_url"]
        assert not (tmp_path / "out").exists()
        written = json.loads(mcp_server.export_to_scope(ws["id"], "exp", **args))
        assert written["verified"] is True and written["files"] == 40, written
        from mcp.server.mcpserver.exceptions import ToolError
        with pytest.raises(ToolError, match="never overwrites"):
            mcp_server.export_to_scope(ws["id"], "exp", **args)
        assert "check_scope_export" in {t.__name__ for t in mcp_server.READ_TOOLS}
        assert "export_to_scope" in {t.__name__ for t in mcp_server.WRITE_TOOLS}
    finally:
        lib.set_library_root(None)
        tools.clear_cache()
