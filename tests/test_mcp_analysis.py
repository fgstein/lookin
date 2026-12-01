"""The MCP tools that answer "is it real" and "what if", and the ones that
write the library's notes and a decision-rule method: run on the bundled
example workspace."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lookin.core import agent_actions as actions
from lookin.core import agent_tools as tools
from lookin.core import library as lib
from lookin.core import links

EXAMPLE = Path(__file__).resolve().parent.parent / "src" / "lookin" / "data" / "example"


@pytest.fixture
def ws(tmp_path, monkeypatch):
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


def test_compare_says_whether_the_difference_is_real(ws):
    out = tools.compare_experiments_detailed(ws, "cnn", "resnet", resamples=100)
    acc = out["accuracy_delta"]
    assert acc["fixes"] >= 0 and 0 <= acc["mcnemar_p"] <= 1 and len(acc["paired_bootstrap_95"]) == 2
    assert {"macro_f1", "mcc", "macro_avg_precision"} <= set(out["deltas"])
    assert out["verdict"] in (tools.VERDICT_WITHIN_NOISE, tools.VERDICT_SAMPLING_ONLY)
    churn = [r["churn"] for r in out["per_class_change"]]
    assert churn == sorted(churn, reverse=True)
    assert all(m["moved_in"] - m["moved_out"] == m["net"] for m in out["moved_cells"])
    page = tools.compare_experiments_detailed(ws, "cnn", "resnet", top=2, offset=2, significance=False)
    assert page["offset"] == 2 and len(page["per_class_change"]) <= 2
    sub = tools.compare_experiments_detailed(ws, "cnn", "resnet", where="is_blurry == 1", significance=False)
    assert sub["n_common"] < out["n_common"]


def test_uncertainty_and_what_if(ws):
    out = tools.get_metric_uncertainty(ws, resamples=60, explain="cnn", split_column="subset")
    row = out["experiments"][0]["metrics"]["macro_f1"]
    assert row["low"] <= row["value"] <= row["high"]
    noise = out["where_the_noise_comes_from"]
    assert noise["classes"] and noise["crops"][0]["open_url"] and noise["by_column"]["values"]
    clustered = tools.get_metric_uncertainty(ws, ["cnn"], resamples=40, cluster_column="subset")
    assert clustered["experiments"][0]["n_groups"] >= 1
    plain = tools.evaluate(ws, ["cnn"])
    subset = tools.evaluate(ws, ["cnn"], where="is_blurry == 1", uncertainty=True, resamples=40)
    assert subset["experiments"][0]["n_samples"] < plain["experiments"][0]["n_samples"]
    assert "intervals_95" in subset["experiments"][0]
    labels = [c["label"] for c in tools.get_per_class(ws, "cnn", top=200)["classes"]]
    biased = tools.evaluate(ws, ["cnn"], biases={labels[0]: 5.0})
    assert biased["experiments"][0]["accuracy"] != plain["experiments"][0]["accuracy"]
    assert tools.get_metrics(ws)["experiments"][0]["experiment"] == "cnn"
    reviewed = tools.evaluate(ws, ["cnn"], reviewed_labels=True)
    assert reviewed["labels"].startswith("reviewed")
    # The workspace is read with its original labels again afterwards.
    state = tools._entry(ws).loaded.state
    assert state.use_reviewed_labels is False


def test_several_experiments_and_pages(ws):
    both = tools.for_experiments(tools.get_per_class, ws, experiments=["cnn", "resnet"], top=3)
    assert set(both["results"]) == {"cnn", "resnet"} and both["warnings"] is not None
    every = tools.for_experiments(tools.get_confusions, ws)
    assert set(every["results"]) == {"cnn", "resnet"}
    first = tools.get_examples(ws, "cnn", limit=5)
    second = tools.get_examples(ws, "cnn", limit=5, offset=first["next_offset"])
    assert {e["uuid"] for e in first["examples"]}.isdisjoint(e["uuid"] for e in second["examples"])
    label = first["examples"][0]["label"]
    cars = tools.get_examples(ws, "cnn", true_label=label, predicted_label=label, errors_only=False,
                              score_of=label, limit=5)
    scores = [e[f"score_of_{label}"] for e in cars["examples"]]
    assert scores == sorted(scores, reverse=True)
    cands = tools.find_cleaning_candidates(ws, "all_errors", "cnn", limit=3, offset=3)
    assert cands["offset"] == 3
    sl = tools.get_slices(ws, "subset", metric="macro_avg_precision", top=1, offset=1)
    assert sl["offset"] == 1


def test_exports(ws, tmp_path):
    out = tools.export_predictions(ws, "cnn", outcome="wrong")
    frame = pd.read_csv(out["path"])
    assert len(frame) == out["rows"] and not frame["correct"].any() and out["url"]
    assert frame["confidence"].is_monotonic_decreasing and any(c.startswith("score:") for c in frame.columns)
    dest = tmp_path / "preds.csv"
    tools.export_predictions(ws, "resnet", dest=str(dest), with_scores=False)
    assert dest.is_file()
    e = tools.export_embeddings(ws, "cnn", sample=20)
    with np.load(e["path"]) as data:
        assert data["embeddings"].shape[0] == 20 and len(data["uuid"]) == 20


def test_a_method_on_every_experiment_and_on_load(ws):
    out = actions.apply_decision_method(ws, tune_on="test", on_load=True)
    assert set(out["applied"]) == {"cnn", "resnet"} and out["on_load"] is True and "warning" in out
    workspace = next(w for w in lib.list_workspaces() if w.id == ws)
    assert workspace.mount.decision_auto and workspace.mount.decision_method["tune_on"] == "test"
    assert all(e.decision_rule for e in workspace.mount.experiments)
    both = tools.get_metrics(ws, decision_rules="both")
    reads = [(r["experiment"], r["read_as"]) for r in both["experiments"]]
    assert ("cnn", "plain argmax") in reads and ("cnn", "with its decision rule") in reads
    # A new experiment loaded later gets its own rule fitted.
    example = Path(workspace.mount.dataset_path).parent
    actions.add_experiment(ws, str(example / "baseline_cnn_results.csv"), name="cnn_again")
    state = tools._entry(ws).loaded.state
    assert state.experiments["cnn_again"].decision_rule


def test_notes_of_the_library(ws):
    created = actions.write_note("page:", "Shared conventions.\n\n![[ws:Example]]", title="Conventions")
    actions.write_note("ws:Example", "cnn is the baseline. See [[page:conventions]].", mode="replace")
    listed = tools.list_notes()
    assert {n["key"] for n in listed["notes"]} >= {created["key"], f"ws:{ws}"}
    page = tools.read_note("page:conventions")
    assert "cnn is the baseline" in page["markdown"]
    assert page["pointed_at_by"][0]["key"] == f"ws:{ws}"
    actions.write_note("page:conventions", "More.")
    assert "More." in tools.read_note("page:conventions", expand=False)["markdown"]
    with pytest.raises(ValueError):
        actions.write_note("page:nope", "x")
