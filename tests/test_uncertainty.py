"""Bootstrap intervals and where the noise comes from (core/uncertainty.py):
the point values must be the Metrics tab's, the exact influences a real
leave-one-out, the shares must add up, and a clustered column must widen
the interval."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lookin.core import uncertainty as un
from lookin.core.metrics import compute_metrics

LABELS = ["a", "b", "c", "rare"]


def _merged(n=600, seed=0):
    rng = np.random.default_rng(seed)
    prior = np.array([0.45, 0.3, 0.2, 0.05])
    y = rng.choice(4, n, p=prior)
    logits = rng.normal(size=(n, 4))
    logits[np.arange(n), y] += 1.4
    p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    df = pd.DataFrame(p, columns=["s0", "s1", "s2", "s3"])
    df["label"] = [LABELS[i] for i in y]
    df["predicted_label"] = [LABELS[i] for i in p.argmax(axis=1)]
    df["predicted_score"] = p.max(axis=1)
    df["correct"] = df["label"] == df["predicted_label"]
    df["uuid"] = [f"u{i}" for i in range(n)]
    df["site"] = np.where(np.arange(n) % 10 == 0, "small_site", "big_site")
    df["sequence"] = np.arange(n) // 20
    return df


COLS = ["s0", "s1", "s2", "s3"]


def test_point_values_are_the_metrics_tabs():
    df = _merged()
    problem = un.prepare(df, "label", COLS, LABELS, with_scores=True)
    mine = un.from_counts(un.counts(problem))
    mine.update(un.ranking(problem))
    ref = compute_metrics("x", df, "label", COLS, LABELS)
    for key in un.ALL_METRICS:
        assert mine[key] == pytest.approx(getattr(ref, key), abs=1e-9), key


def test_the_interval_holds_the_value_and_widens_with_clusters():
    df = _merged()
    problem = un.prepare(df, "label", COLS, LABELS)
    boot = un.bootstrap(problem, resamples=150)
    iv = boot.intervals[un.M_ACCURACY]
    assert iv.low < iv.value < iv.high and iv.se > 0
    # The Wilson-sized spread of a proportion: sqrt(p(1-p)/n).
    assert iv.se == pytest.approx(np.sqrt(iv.value * (1 - iv.value) / len(df)), rel=0.35)
    # Whole sequences failing together: resampling them widens the interval.
    df2 = df.copy()
    bad = df2["sequence"] % 3 == 0
    df2.loc[bad, "predicted_label"] = "a"
    clustered = un.bootstrap(un.prepare(df2, "label", COLS, LABELS), resamples=150,
                             clusters=df2["sequence"], cluster_col="sequence")
    assert clustered.n_clusters == df2["sequence"].nunique()
    assert clustered.design_effect(un.M_ACCURACY) > 1.5


def test_class_shares_add_up_and_the_rare_class_leads():
    df = _merged(1500)
    problem = un.prepare(df, "label", COLS, LABELS)
    boot = un.bootstrap(problem, resamples=200)
    shares = un.class_shares(problem, boot, un.M_MACRO_F1)
    assert shares["share"].sum() == pytest.approx(1.0, abs=1e-6)
    assert shares.iloc[0]["label"] == "rare"


@pytest.mark.parametrize("metric", [un.M_MACRO_F1, un.M_BALANCED_ACCURACY, un.M_ACCURACY])
def test_influence_is_an_exact_leave_one_out(metric):
    df = _merged(200, seed=3)
    problem = un.prepare(df, "label", COLS, LABELS)
    fast = un.influence(problem, metric)
    base = getattr(compute_metrics("x", df, "label", COLS, LABELS), metric)
    for i in range(0, 200, 13):
        without = getattr(compute_metrics("x", df.drop(index=i), "label", COLS, LABELS), metric)
        assert fast[i] == pytest.approx(base - without, abs=1e-9)


def test_column_shares_point_at_the_noisy_value():
    df = _merged(1000)
    problem = un.prepare(df, "label", COLS, LABELS)
    shares = un.column_shares(problem, df["site"], un.M_ACCURACY, resamples=150)
    assert set(shares["value"]) == {"small_site", "big_site"}
    assert shares["share"].sum() == pytest.approx(1.0)
    # 10% of the rows carry about 10% of the variance of a proportion.
    small = shares.set_index("value").at["small_site", "share"]
    assert 0.03 < small < 0.25


def test_paired_bootstrap_and_mcnemar():
    df = _merged(800)
    better = df["predicted_label"].copy()
    wrong = np.flatnonzero(~df["correct"].to_numpy())[:40]
    better.iloc[wrong] = df["label"].iloc[wrong]
    out = un.paired_bootstrap(df["label"].to_numpy(), df["predicted_label"].to_numpy(), better.to_numpy(),
                              LABELS, resamples=200)
    acc = out[un.M_ACCURACY]
    assert acc["value"] == pytest.approx(40 / 800) and acc["low"] > 0 and acc["p_not_positive"] == 0.0
    assert un.mcnemar_p(40, 0) < 1e-10 and un.mcnemar_p(10, 10) == 1.0
    assert un.mcnemar_p(12, 4) == pytest.approx(0.0768, abs=1e-3)


def test_the_metrics_tab_draws_the_uncertainty_section(tmp_path):
    from test_decision_rule_view import _act, _data, _idle, _session
    from lookin.web import render
    from lookin.web.session import RequestScope

    _data(tmp_path, 5)
    s = _session(tmp_path)
    view = s.view("metrics")
    _act(s, lambda: render.AppActions(s).on_tab(tab="metrics"))
    _act(s, lambda: view.on_unc(op="resamples", value="60"))
    _act(s, lambda: view.on_unc(op="ranking", value=True))
    _act(s, lambda: view.on_unc(op="compute"))
    _idle(s)
    panel = view.unc_panel
    assert not panel.error and "exp" in panel.results
    assert un.M_MACRO_AP in panel.results["exp"][1].intervals
    _act(s, lambda: view.on_unc(op="split", value="split"))
    _idle(s)
    with RequestScope(s):
        html = render.render_view(s, "metrics")
    assert "Uncertainty" in html and "Classes that make it noisy" in html and "failed to render" not in html
    _act(s, lambda: view.on_unc(op="crops"))


def test_several_candidates_share_their_draws():
    df = _merged(600)
    base = df["predicted_label"].to_numpy()
    wrong = np.flatnonzero(~df["correct"].to_numpy())
    better = df["predicted_label"].copy()
    better.iloc[wrong[:30]] = df["label"].iloc[wrong[:30]]
    out = un.multi_paired_bootstrap(df["label"].to_numpy(), base, {"better": better.to_numpy(), "same": base.copy()},
                                    LABELS, resamples=100)
    # one candidate alone gives exactly what paired_bootstrap gives
    alone = un.paired_bootstrap(df["label"].to_numpy(), base, better.to_numpy(), LABELS, resamples=100)
    assert out["candidates"]["better"][un.M_ACCURACY] == alone[un.M_ACCURACY]
    same = out["candidates"]["same"][un.M_ACCURACY]
    assert same["value"] == 0 and same["low"] == 0 and same["high"] == 0     # the same draws for everyone
    assert sum(out["best_share"].values()) == pytest.approx(1.0)
    assert out["best_share"]["better"] > 0.9 and out["resamples"] == 100
