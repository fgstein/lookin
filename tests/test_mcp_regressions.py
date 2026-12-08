"""Regressions for crashes the MCP endpoint hid behind
"Error executing tool <name>", with nothing to tell the agent what went
wrong: the wrappers that forward keyword arguments to a helper taking only
*args, a wrapper passing an argument its tool does not take, and the
replicate spread that walked a dict of groups as a list.
"""
from __future__ import annotations

import ast
import inspect
import json
import shutil
from pathlib import Path

import pytest

from lookin import mcp_server
from lookin.core import agent_actions as actions
from lookin.core import agent_tools as tools
from lookin.core import library as lib
from lookin.core import links
from lookin.core.experiment_groups import ExperimentGroups
from lookin.core.uncertainty import replicate_spread

EXAMPLE = Path(__file__).resolve().parent.parent / "src" / "lookin" / "data" / "example"


@pytest.fixture
def ws(tmp_path, monkeypatch):
    """The bundled example workspace, through the MCP wrappers."""
    lib.set_library_root(tmp_path / "library")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    links.set_base_url("http://lookin.lan:8560")
    tools.clear_cache()
    example = tmp_path / "ex"
    shutil.copytree(EXAMPLE, example)
    w = actions.create_workspace("Example", dataset_path=str(example / "dataset.csv"))
    actions.add_experiment(w["id"], str(example / "baseline_cnn_results.csv"), name="cnn")
    actions.add_experiment(w["id"], str(example / "finetuned_resnet_results.csv"), name="resnet")
    yield w["id"]
    lib.set_library_root(None)
    links.set_base_url("")
    tools.clear_cache()


# ---- the wrappers ------------------------------------------------------------

def test_every_wrapper_call_fits_its_tool():
    """A wrapper passing an argument its tool does not take raises a
    TypeError, which _call does not turn into a ToolError: the agent only
    sees "Error executing tool". Bind every _run / _run_picture / _call in
    mcp_server against the tool's signature, without running anything."""
    source = Path(mcp_server.__file__).read_text(encoding="utf-8")
    checked, bad = 0, []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("_run", "_run_picture", "_call") and node.args):
            continue
        target = ast.unparse(node.args[0])
        if target == "tool":        # the wrappers forwarding to each other
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue
        fn, args = eval(target, vars(mcp_server)), node.args[1:]
        kwargs = {k.arg: None for k in node.keywords}
        if fn is tools.for_experiments:
            # its **kwargs accept anything: what matters is the tool it runs,
            # called as tool(workspace_id, experiment, **kwargs)
            target = ast.unparse(args[0])
            fn, args = eval(target, vars(mcp_server)), [None, None]
        try:
            inspect.signature(fn).bind(*args, **kwargs)
        except TypeError as ex:
            bad.append(f"line {node.lineno}: {target}: {ex}")
        checked += 1
    assert checked > 50, checked
    assert not bad, "\n".join(bad)


def test_per_class_forwards_its_options(ws):
    """_run takes *args only: passing sort_by/top as keywords raised a
    TypeError before reaching the tool, so the agent saw no message at all."""
    out = mcp_server.get_per_class(ws, "cnn", sort_by="recall", ascending=False, top=2)
    classes = json.loads(out)["classes"]
    assert len(classes) <= 2 and classes[0]["recall"] >= classes[-1]["recall"]


def test_confusions_forwards_top(ws):
    out = json.loads(mcp_server.get_confusions(ws, "cnn", top=2))
    assert len(out["confusions"]) <= 2


# ---- the spread across a group's replicates ----------------------------------

def test_replicate_spread_reads_groups_as_objects():
    """ExperimentGroups.groups is a dict keyed by id: walking it yielded ids
    (str), and `group.id` raised AttributeError."""
    groups = ExperimentGroups()
    groups.create("run_01", ["a", "b"])
    values = {"a": {"accuracy": 0.8}, "b": {"accuracy": 0.6}}
    spread = replicate_spread(values, groups)
    assert spread[0]["group"] == "run_01" and spread[0]["members"] == ["a", "b"]
    assert spread[0]["metrics"]["accuracy"]["mean"] == pytest.approx(0.7)


def test_compare_and_uncertainty_survive_a_group(ws):
    """Both call the spread above, so both died on any workspace that groups
    its experiments -- the usual way to lay out one run's checkpoints."""
    actions.create_experiment_group(ws, "both", ["cnn", "resnet"])
    out = tools.compare_experiments_detailed(ws, "cnn", "resnet", resamples=40)
    assert out["noise_floor"], out["verdict"]
    unc = tools.get_metric_uncertainty(ws, resamples=40)
    assert unc["across_runs_of_a_group"][0]["group"] == "both"


# ---- the Gallery's order, for the agent -------------------------------------

def test_examples_errors_first_then_the_right_ones(ws):
    examples, offset = [], 0
    while offset is not None:
        out = json.loads(mcp_server.get_examples(ws, "cnn", errors_only=False, sort="errors_first",
                                                 limit=200, offset=offset))
        examples += out["examples"]
        offset = out.get("next_offset")
    wrong = [e["label"] != e["predicted_label"] for e in examples]
    n_wrong = sum(wrong)
    assert 0 < n_wrong < len(examples) and all(wrong[:n_wrong])
    confidences = [e["confidence"] for e in examples[:n_wrong]]
    assert confidences == sorted(confidences, reverse=True)
    with pytest.raises(Exception, match="errors_first needs an experiment"):
        mcp_server.get_examples(ws, "", errors_only=False, sort="errors_first")
