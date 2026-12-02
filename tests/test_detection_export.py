"""The detection export (core/detection_export.py): a classifier's decisions
written back into the prediction files Scope reads, every line of the source
kept as it was but its class columns -- and its score when rejection is
allowed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lookin.core import detection_export as de

LABELS = ["sedan", "truck", "tank", "sky"]


def _tree(tmp_path: Path, images: dict, name: str = "tree", ext: str = ".out", fifth: str = "score") -> Path:
    """images: relative image path (no extension) -> list of (box, score)."""
    root = tmp_path / name
    for key, rows in images.items():
        path = root / f"{key}{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"tlx,tly,brx,bry,{fifth},old_a,old_b"]
        lines += [f"{','.join(box)},{score},0.5,0.5" for box, score in rows]
        path.write_text("\n".join(lines) + "\n")
    return root


def _pool(tmp_path: Path, images: dict, prefix: str = "", drop=()) -> Path:
    rows = []
    n = 0
    for key, dets in images.items():
        for index, (box, score) in enumerate(dets):
            uid = f"u{n}"
            n += 1
            if uid in drop:
                continue
            rows.append({"uuid": uid, "img": f"{prefix}{key}.tif", "index": index, "tlx": box[0], "tly": box[1],
                         "brx": box[2], "bry": box[3], "score": score, "split": "test"})
    path = tmp_path / "pool.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _scores(n: int, seed: int = 0, labels=LABELS) -> de.ClassScores:
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(len(labels)), n)
    return de.ClassScores([f"u{i}" for i in range(n)], list(labels), p, "test scores")


IMAGES = {
    "a/img_001": [(("10.50", "20", "30.25", "40"), "0.9100"), (("1", "2", "3", "4"), "0.30")],
    "a/img_002": [],
    "b/img_003": [(("5", "6", "7", "8"), "0.75")],
}


def _read(path: Path) -> list:
    return [line.split(",") for line in path.read_text().splitlines()]


def test_classes_only_keeps_boxes_and_score_and_renormalises(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES)
    scores = _scores(3)
    spec = de.ExportSpec(str(pool), str(tmp_path / "out"), "run1", tree_path=str(tree),
                         mode=de.MODE_CLASSES_ONLY, background=("sky",),
                         targets={"sedan": "small", "truck": "big", "tank": "armed"})
    plan = de.plan_export(spec, scores, "exp")
    assert plan.ok, plan.blocking
    assert plan.columns == ["small", "big", "armed"]
    result = de.write_export(plan)
    assert result.verified, result.problems
    first = _read(Path(result.folder) / "a/img_001.out")
    assert first[0] == ["tlx", "tly", "brx", "bry", "score", "small", "big", "armed"]
    assert first[1][:5] == ["10.50", "20", "30.25", "40", "0.9100"]  # the source's text, untouched
    assert first[2][:5] == ["1", "2", "3", "4", "0.30"]
    p = scores.probabilities
    for row, i in ((first[1], 0), (first[2], 1)):
        values = np.array([float(v) for v in row[5:]])
        expected = p[i, :3] / p[i, :3].sum()
        assert np.allclose(values, expected, atol=1e-4)
    # an image with no detection stays a header-only file
    assert _read(Path(result.folder) / "a/img_002.out") == [first[0]]
    listed = Path(result.list_path).read_text().splitlines()
    assert [Path(x).name for x in listed] == ["img_001.out", "img_002.out", "img_003.out"]
    assert (Path(result.folder) / "SOURCE.md").read_text().count("detector's score, untouched") == 1
    assert "sky,background" in (Path(result.folder) / "class_mapping.csv").read_text()


def test_reject_scales_the_score_by_the_object_probability(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES)
    scores = _scores(3, seed=1)
    spec = de.ExportSpec(str(pool), str(tmp_path / "out"), "rej", tree_path=str(tree), mode=de.MODE_REJECT,
                         background=("sky",))
    plan = de.plan_export(spec, scores, "exp")
    result = de.write_export(plan)
    assert result.verified, result.problems
    rows = _read(Path(result.folder) / "a/img_001.out")
    p = scores.probabilities
    assert float(rows[1][4]) == pytest.approx(0.91 * (1 - p[0, 3]), abs=1e-4)
    values = np.array([float(v) for v in rows[1][5:]])
    assert np.allclose(values, p[0, :3], atol=1e-4)  # not renormalised: they sum to 1 - P(sky)
    assert "1 - P(background)" in (Path(result.folder) / "SOURCE.md").read_text()


def test_mapping_sums_the_fused_classes(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES)
    scores = _scores(3, seed=2)
    spec = de.ExportSpec(str(pool), str(tmp_path / "out"), "fused", tree_path=str(tree),
                         mode=de.MODE_REJECT, background=("sky",), targets={"sedan": "vehicle", "truck": "vehicle"})
    plan = de.plan_export(spec, scores, "exp")
    assert plan.columns == ["vehicle", "tank"]
    de.write_export(plan)
    rows = _read(plan.folder / "b/img_003.out")
    p = scores.probabilities[2]
    assert float(rows[1][5]) == pytest.approx(p[0] + p[1], abs=1e-4)


def test_a_detection_without_prediction_blocks(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES)
    scores = _scores(3)
    scores.uuids[1] = "someone_else"
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "x", tree_path=str(tree)), scores, "exp")
    assert not plan.ok
    assert any("have no prediction" in b and "u1" in b for b in plan.blocking)
    with pytest.raises(ValueError):
        de.write_export(plan)
    assert not (tmp_path / "out" / "x").exists()


def test_a_tree_line_the_pool_does_not_know_blocks(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES, drop=("u1",))
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "x", tree_path=str(tree)),
                          _scores(3), "exp")
    assert any("have no row in the pool" in b for b in plan.blocking)


def test_a_box_that_differs_blocks(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    other = {k: [((b[0], b[1], b[2], "999"), s) for b, s in v] for k, v in IMAGES.items()}
    pool = _pool(tmp_path, other)
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "x", tree_path=str(tree)),
                          _scores(3), "exp")
    assert any("differ from the tree's" in b for b in plan.blocking)


def test_a_pool_written_through_floats_still_matches(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    other = {k: [((str(float(b[0])) + "0", b[1], b[2], b[3]), s) for b, s in v] for k, v in IMAGES.items()}
    pool = _pool(tmp_path, other)
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "x", tree_path=str(tree)),
                          _scores(3), "exp")
    assert plan.ok, plan.blocking


def test_an_existing_export_is_refused_with_the_reason(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES)
    spec = de.ExportSpec(str(pool), str(tmp_path / "out"), "once", tree_path=str(tree))
    de.write_export(de.plan_export(spec, _scores(3), "exp"))
    again = de.plan_export(spec, _scores(3), "exp")
    assert not again.ok
    assert any("already exists" in b and "never overwrites" in b for b in again.blocking)


def test_names_with_the_image_extension_and_pools_with_a_shorter_path(tmp_path):
    tree = tmp_path / "deep" / "donnees" / "INPUT"
    for key, rows in IMAGES.items():
        path = tree / f"{key}.tif.out"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("tlx,tly,brx,bry,score,x\n" + "".join(f"{','.join(b)},{s},1\n" for b, s in rows))
    listing = tmp_path / "list.txt"
    listing.write_text("\n".join(str(p) for p in sorted(tree.rglob("*.out"), reverse=True)) + "\n")
    pool = _pool(tmp_path, IMAGES)
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "x", tree_path=str(listing)),
                          _scores(3), "exp")
    assert plan.ok, plan.blocking
    result = de.write_export(plan)
    # the list's order is kept
    assert [Path(x).name for x in Path(result.list_path).read_text().splitlines()] == [
        "img_003.tif.out", "img_002.tif.out", "img_001.tif.out"]


def test_the_legacy_fond_column_is_read_as_one_minus(tmp_path):
    tree = _tree(tmp_path, IMAGES, fifth="fond")
    pool = _pool(tmp_path, IMAGES)
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "x", tree_path=str(tree)),
                          _scores(3), "exp")
    assert plan.ok, plan.blocking
    de.write_export(plan)
    rows = _read(plan.folder / "a/img_001.out")
    assert rows[0][4] == "score"
    assert float(rows[1][4]) == pytest.approx(1 - 0.91, abs=1e-4)


def test_pool_only_rebuilds_the_files_and_refuses_absolute_paths(tmp_path):
    pool = _pool(tmp_path, IMAGES)
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "p"), _scores(3), "exp")
    assert plan.ok, plan.blocking
    result = de.write_export(plan)
    assert sorted(p.relative_to(result.folder).as_posix() for p in Path(result.folder).rglob("*.out")) == [
        "a/img_001.out", "b/img_003.out"]
    absolute = _pool(tmp_path, IMAGES, prefix="/data/")
    plan = de.plan_export(de.ExportSpec(str(absolute), str(tmp_path / "out"), "q"), _scores(3), "exp")
    assert any("absolute" in b for b in plan.blocking)


def test_a_mapping_that_does_not_fit_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not have"):
        de.build_mapping(LABELS, background=("cloud",))
    with pytest.raises(ValueError, match="every class is background"):
        de.build_mapping(["a", "b"], background=("a", "b"))
    with pytest.raises(ValueError, match="CSV header"):
        de.build_mapping(LABELS, targets={"sedan": "small,car"})


def test_mapping_csv_round_trips(tmp_path):
    mapping = de.build_mapping(LABELS, background=("sky",), targets={"sedan": "small", "truck": "small"})
    path = tmp_path / "map.csv"
    path.write_text(de.mapping_csv(mapping, LABELS))
    targets, background = de.read_mapping_csv(str(path))
    assert background == ["sky"]
    assert targets == {"sedan": "small", "truck": "small", "tank": "tank"}


def test_classes_only_warns_about_detections_the_rule_calls_background(tmp_path):
    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES)
    scores = _scores(3)
    scores.probabilities[0] = [0.1, 0.1, 0.1, 0.7]
    plan = de.plan_export(de.ExportSpec(str(pool), str(tmp_path / "out"), "x", tree_path=str(tree),
                                        background=("sky",)), scores, "exp")
    assert plan.counts["decided background by the rule"] == 1
    assert any("cannot reject" in w for w in plan.warnings)


def test_the_command_line_checks_then_writes(tmp_path, capsys):
    import json

    from lookin import cli
    from lookin.core import decision_rule as dr

    tree = _tree(tmp_path, IMAGES)
    pool = _pool(tmp_path, IMAGES)
    scores = _scores(3)
    results = pd.DataFrame(scores.probabilities, columns=LABELS)
    results.insert(0, "uuid", scores.uuids)
    results.to_csv(tmp_path / "results.csv", index=False)
    rule = dr.make_record(LABELS, LABELS, [0.0, 0.0, 2.0, 0.0], dr.SPACE_LOG_PROB, dr.POOL_VAL,
                          out_of_decision=("sky",))
    (tmp_path / "rule.json").write_text(json.dumps(rule))
    (tmp_path / "map.csv").write_text("class,out_class\nsedan,small\ntruck,small\ntank,armed\nsky,background\n")
    argv = ["scope-export", "--results", str(tmp_path / "results.csv"), "--pool", str(pool),
            "--out-root", str(tmp_path / "out"), "--name", "cli", "--tree", str(tree),
            "--class-map", str(tmp_path / "map.csv"), "--rule", str(tmp_path / "rule.json")]
    with pytest.raises(SystemExit) as stop:
        cli.main(argv + ["--check"])
    assert stop.value.code == 0 and not (tmp_path / "out" / "cli").exists()
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 0
    rows = _read(tmp_path / "out" / "cli" / "a" / "img_001.out")
    assert rows[0][5:] == ["small", "armed"]
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 1 and "never overwrites" in capsys.readouterr().err
