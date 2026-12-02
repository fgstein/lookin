"""core/support_rule.py: scores recomputed from the embeddings and a labelled
support set, as the starting point of a decision rule.

The votes and the class means are checked against a brute-force
computation (leave-one-out included); the rule against the pool checks;
the record against apply, revert and a workspace's restore; and, on data
whose classes have two modes each, that a neighbour vote beats a single
prototype per class -- the reason the rule exists."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lookin.core import decision_rule as dr
from lookin.core import support_rule as sr
from lookin.core.data_manager import AppState, ColumnConfig

K_CLASSES = 4
DIM = 16


def _data(tmp_path, n=(600, 300, 300), tight_train=False, drop_embedding=None, seed=0):
    """Classes of two modes each; the "model" scores a row by its cosine with
    the class's mean direction -- one prototype for two modes, which a
    neighbour vote does not need."""
    rng = np.random.default_rng(seed)
    labels = [f"c{i}" for i in range(K_CLASSES)]
    modes = rng.normal(size=(K_CLASSES, 2, DIM))
    modes /= np.linalg.norm(modes, axis=-1, keepdims=True)
    splits = np.repeat(["train", "val", "test"], n)
    total = len(splits)
    y = rng.integers(0, K_CLASSES, total)
    mode = rng.integers(0, 2, total)
    noise = np.where(splits == "train", 0.15 if tight_train else 0.6, 0.6)[:, None]
    x = modes[y, mode] + noise * rng.normal(size=(total, DIM)) / np.sqrt(DIM) * 3
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    protos = modes.mean(axis=1)
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    logits = 8.0 * x @ protos.T
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    uuids = np.array([f"u{i}" for i in range(total)])
    pd.DataFrame({"uuid": uuids, "crop": [f"{u}.png" for u in uuids], "label": [labels[i] for i in y],
                  "split": splits}).to_csv(tmp_path / "ds.csv", index=False)
    res = pd.DataFrame(p.astype(np.float32), columns=labels)
    res.insert(0, "uuid", uuids)
    res.to_csv(tmp_path / "res.csv", index=False)
    keep = np.ones(total, dtype=bool) if drop_embedding is None else ~np.isin(uuids, drop_embedding)
    np.savez(tmp_path / "emb.npz", uuid=uuids[keep].astype("<U8"), embeddings=x[keep].astype(np.float32))
    return uuids, x, y, splits, labels


def _state(tmp_path, **kw):
    data = _data(tmp_path, **kw)
    state = AppState()
    state.load_dataset(str(tmp_path / "ds.csv"), ColumnConfig(), row_filter=("split", "test"))
    state.add_experiment(str(tmp_path / "res.csv"), "exp")
    state.experiments["exp"].load_embeddings(str(tmp_path / "emb.npz"))
    return state, data


def _settings(**kw):
    return sr.normalize_settings(dict(sr.default_settings(), split_column="split", **kw))


def test_the_vote_is_the_brute_force_vote_without_the_row_itself(tmp_path):
    state, (uuids, x, y, splits, labels) = _state(tmp_path)
    s = _settings(split_values=["train", "val"], k=7, tau=0.1, balanced=True)
    support = sr.build_support(state, "exp", s)
    query = np.array(["u0", "u700", "u1000"])           # a train row, a val row, a test row
    p = sr.score_rows(state, "exp", s, query, support=support).probabilities
    member = np.isin(splits, ["train", "val"])
    counts = np.bincount(y[member], minlength=K_CLASSES)
    for row, u in enumerate(query):
        i = int(u[1:])
        sims = x[member] @ x[i]
        idx = np.flatnonzero(member)
        if member[i]:
            sims[idx == i] = -np.inf
        top = np.argsort(-sims)[:7]
        w = np.exp((sims[top] - sims[top][0]) / 0.1)
        votes = np.bincount(y[idx[top]], weights=w, minlength=K_CLASSES) / counts
        expected = votes / votes.sum()
        expected = (1 - sr.SMOOTHING) * expected + sr.SMOOTHING / K_CLASSES
        assert p[row] == pytest.approx(expected, abs=1e-5)


def test_the_class_mean_leaves_a_support_row_out_of_its_own_mean(tmp_path):
    state, (uuids, x, y, splits, labels) = _state(tmp_path)
    s = _settings(method=sr.METHOD_CLASS_MEAN)
    support = sr.build_support(state, "exp", s)
    rows = np.array([3, 650, 1100])
    cos = sr.class_mean_similarity(state.experiments["exp"], support, rows)
    train = splits == "train"
    for r, i in enumerate(rows):
        for c in range(K_CLASSES):
            members = train & (y == c)
            if train[i]:
                members = members & (np.arange(len(y)) != i)
            mean = x[members].sum(axis=0)
            assert cos[r, c] == pytest.approx(float(x[i] @ mean / np.linalg.norm(mean)), abs=1e-5)


def test_a_support_sharing_rows_with_the_evaluated_ones_is_refused(tmp_path):
    state, _ = _state(tmp_path)
    with pytest.raises(ValueError, match="also evaluated rows"):
        dr.setup(state, "exp", dr.POOL_VAL, "split", "val", support=_settings(split_values=["train", "test"]))
    with pytest.raises(ValueError, match="also evaluated rows"):
        state.apply_decision_rule("exp", dr.make_record(
            state.experiments["exp"].score_cols, ["c0", "c1", "c2", "c3"], np.zeros(4), dr.SPACE_LOG_PROB,
            dr.POOL_VAL, support=_settings(split_values=["test"])))


def test_a_row_with_no_embedding_is_refused_not_guessed(tmp_path):
    state, _ = _state(tmp_path, drop_embedding=["u1000", "u1001"])
    with pytest.raises(ValueError, match="2 of the 300 evaluated rows have no embedding"):
        dr.setup(state, "exp", dr.POOL_VAL, "split", "val", support=_settings())


def test_the_neighbour_vote_beats_one_prototype_for_two_modes(tmp_path):
    state, _ = _state(tmp_path)
    su = dr.setup(state, "exp", dr.POOL_VAL, "split", "val")
    spec = dr.TuningSpec()
    rows = sr.compare_methods(state, "exp", _settings(), su.pool.frame, su.eval_frame, spec)
    by = {r["method"]: r for r in rows}
    assert set(by) == {sr.MODEL_ROW, *sr.METHOD_KEYS}
    assert by[sr.METHOD_KNN]["evaluated"]["macro_f1"] > by[sr.MODEL_ROW]["evaluated"]["macro_f1"] + 0.05
    assert by[sr.METHOD_SUBCENTERS]["evaluated"]["macro_f1"] > by[sr.METHOD_CLASS_MEAN]["evaluated"]["macro_f1"]
    tuned = sr.tune(state, "exp", _settings(), su.pool.frame, spec)
    plain = dr.objective_value(dr.setup(state, "exp", dr.POOL_VAL, "split", "val",
                                        support=_settings()).tuning_problem, spec, np.zeros(4))
    assert tuned.objective >= plain - 1e-12
    assert len(tuned.trials) == len(sr.K_GRID) * len(sr.TAU_GRID) * len(sr.BALANCED_GRID)


def test_applied_the_rule_is_what_every_tab_reads_and_comes_back_from_a_workspace(tmp_path):
    state, _ = _state(tmp_path)
    s = _settings(k=5, tau=0.05)
    su = dr.setup(state, "exp", dr.POOL_VAL, "split", "val", support=s)
    exp = state.experiments["exp"]
    biases = np.array([0.0, 0.2, -0.1, 0.0])
    record = dr.make_record(exp.score_cols, su.eval_problem.labels, biases, su.eval_problem.space, dr.POOL_VAL,
                            "split", "val", support=sr.record_settings(s, su.support_set, exp))
    assert record["space"] == dr.SPACE_LOG_PROB and record["support"]["embeddings_path"]
    state.apply_decision_rule("exp", record)
    merged = state.merged("exp")
    expected = dr.apply_to_frame(su.eval_frame, "label", exp.score_cols, su.eval_problem.labels,
                                 su.eval_problem.space, biases)
    got = merged.set_index("uuid").loc[expected["uuid"]]
    assert got["predicted_label"].tolist() == expected["predicted_label"].tolist()
    assert np.allclose(got[exp.score_cols].to_numpy(), expected[exp.score_cols].to_numpy(), atol=1e-6)
    assert "k nearest neighbours" in dr.describe_rule(record)

    # A workspace restores its rules before attaching its sidecars: the
    # record's embeddings path is read then.
    fresh = AppState()
    fresh.load_dataset(str(tmp_path / "ds.csv"), ColumnConfig(), row_filter=("split", "test"))
    fresh.add_experiment(str(tmp_path / "res.csv"), "exp")
    assert dr.restore(fresh, "exp", dr.record_to_text(record)) is None
    assert fresh.merged("exp")["predicted_label"].tolist() == merged["predicted_label"].tolist()
    assert state.revert_decision_rule("exp")
    assert state.experiments["exp"].decision_rule is None


def test_a_method_with_a_support_tunes_it_on_each_experiments_rows(tmp_path):
    state, _ = _state(tmp_path)
    method = dr.normalize_method({"split_column": "split", "support": dict(_settings(), tune=True),
                                  "fit_biases": False})
    assert method["support"]["tune"] is True and method["fit_biases"] is False
    assert "no bias" in dr.describe_method(method)
    fit = dr.fit_method(state, "exp", method)
    assert all(b == 0.0 for b in fit.record["biases"].values())
    assert fit.record["support"]["method"] == sr.METHOD_KNN
    assert fit.record["support"]["n_support"] == 600
    state.apply_decision_rule("exp", fit.record)
    # Without a support, biases are always fitted.
    assert dr.normalize_method({"fit_biases": False})["fit_biases"] is True


def test_a_tighter_support_than_the_evaluated_rows_is_flagged(tmp_path):
    state, _ = _state(tmp_path, tight_train=True)
    su = dr.setup(state, "exp", dr.POOL_VAL, "split", "val")
    support = sr.build_support(state, "exp", _settings())
    rows = sr.compactness(state, "exp", support, [("Tuning rows", su.pool.frame), ("Evaluated rows", su.eval_frame)])
    assert [r.name for r in rows] == ["Support rows", "Tuning rows", "Evaluated rows"]
    assert rows[0].mean > rows[2].mean
    assert "closer to their class mean" in sr.collapse_note(rows)
    state2, _ = _state(tmp_path / "loose" if (tmp_path / "loose").mkdir() is None else tmp_path)
    su2 = dr.setup(state2, "exp", dr.POOL_VAL, "split", "val")
    loose = sr.compactness(state2, "exp", sr.build_support(state2, "exp", _settings()), [("Evaluated", su2.eval_frame)])
    assert sr.collapse_note(loose) is None


def test_settings_are_normalised_and_compared_on_what_scores():
    assert sr.normalize_settings({"method": "nope"}) is None
    s = sr.normalize_settings({"method": "knn", "k": 1000, "tau": "x", "split_values": "train, val ,train"})
    assert s["k"] == sr.MAX_K and s["tau"] == sr.DEFAULT_TAU and s["split_values"] == ["train", "val"]
    assert sr.same_rule(dict(s, n_support=3, embeddings_path="/x"), s)
    assert not sr.same_rule(dict(s, k=3), s)


def test_a_support_rule_out_of_the_decision_is_what_the_scope_export_writes(tmp_path):
    """The two rules meet: a k-NN rule fitted with a class out of the
    decision, applied, then written into Scope's files -- Scope's argmax is
    the rule's decision."""
    from lookin.core import detection_export as de

    state, (uuids, x, y, splits, labels) = _state(tmp_path)
    method = dr.normalize_method({"split_column": "split", "support": _settings(k=7), "out_of_decision": ["c3"]})
    fit = dr.fit_method(state, "exp", method)
    assert fit.record["out_of_decision"] == ["c3"] and fit.record["support"]["method"] == sr.METHOD_KNN
    state.apply_decision_rule("exp", fit.record)
    merged = state.merged("exp")
    assert "c3" not in set(merged["predicted_label"])

    test = [i for i, s in enumerate(splits) if s == "test"][:50]
    tree = tmp_path / "tree"
    tree.mkdir()
    lines, pool = ["tlx,tly,brx,bry,score,old"], []
    for index, i in enumerate(test):
        lines.append(f"{index},0,{index + 5},5,0.9,1")
        pool.append({"uuid": uuids[i], "img": "img_0.tif", "index": index, "tlx": str(index), "tly": "0",
                     "brx": str(index + 5), "bry": "5", "score": "0.9"})
    (tree / "img_0.out").write_text("\n".join(lines) + "\n")
    pd.DataFrame(pool).to_csv(tmp_path / "pool.csv", index=False)
    spec = de.ExportSpec(str(tmp_path / "pool.csv"), str(tmp_path / "out"), "knn", tree_path=str(tree),
                         background=("c3",))
    plan, result = de.export_experiment(state, "exp", spec)
    assert plan.ok and result.verified, (plan.blocking, result and result.problems)
    assert not any("not tuned with the background" in w for w in plan.warnings)
    assert "k nearest neighbours" in (tmp_path / "out" / "knn" / "SOURCE.md").read_text()
    written = (tmp_path / "out" / "knn" / "img_0.out").read_text().splitlines()
    predicted = merged.set_index("uuid").loc[[uuids[i] for i in test], "predicted_label"].tolist()
    read = [["c0", "c1", "c2"][int(np.argmax([float(v) for v in line.split(",")[5:]]))] for line in written[1:]]
    assert read == predicted
