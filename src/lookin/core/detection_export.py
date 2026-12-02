"""Write an experiment's classification back into a detection tree Scope reads.

A detector wrote one file per image (Scope's prediction format: a header,
then one line per detection, ``tlx,tly,brx,bry,score,<class>,<class>...``).
Each detection was cropped and classified; Lookin holds those
classifications as an experiment (uuid + one score per class) and may have
changed its decisions (a decision rule, core/decision_rule.py). This module
writes a new tree of the same files, the same lines in the same order, in
which the class columns -- and, when the classifier may reject, the score --
are the experiment's as Lookin reads it. Scope then decides each box by the
argmax of the class columns, which is Lookin's decision.

The detection files are a product to transform, never data Lookin analyses:
the box and anything else that is not a class column is copied as the text
it was. What joins a line of a tree to a crop is the *pool* CSV written when
the crops were cut (``uuid, img, index, tlx, tly, brx, bry, score``): a
``.out`` file carries no uuid, and none can be derived from it. Without a
tree, the pool alone is the product: the files are rebuilt from it.

Two modes (keys, compared in code and stored with an export):

``classes_only``
    The detector decided what is an object; the classifier only names it.
    The background classes (the user picks them) are out of the decision:
    the class columns are the object classes renormalised to sum to 1, and
    ``score`` is the detector's, untouched. No detection is lost.
``reject``
    The classifier may say "nothing here". The class columns are the object
    classes' probabilities as they are (they sum to 1 - P(background)), and
    ``score = detector score x (1 - P(background))``: a detection the
    classifier finds empty is pushed down, so Scope's confidence threshold
    drops it. That rejection is soft -- a line is never removed, and a box
    whose background probability wins the argmax can keep a score above
    the threshold (P(background) = 0.4 against three classes at 0.2 halves
    its score, no more). Said wherever the mode is offered.

A class mapping fuses the model's classes into the delivered vocabulary:
probabilities of the classes sharing an output class are summed (the mass of
two fine classes is the mass of the coarse one). Every model class is either
mapped or background; a mapping that does not cover the model is refused.

Everything that could make a written line lie stops the export with the
reason (ExportPlan.blocking): a detection with no prediction, a line of a
tree the pool does not know, a pool box that differs from the tree's, a
duplicated id. An output folder that already exists is refused too: a
delivered tree is never overwritten, so a comparison can always be replayed.
"""
from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

# The modes -- keys, compared in code and stored with an export.
MODE_CLASSES_ONLY = "classes_only"
MODE_REJECT = "reject"
MODES = (
    (MODE_CLASSES_ONLY, "Classes only: the detector decides what is an object"),
    (MODE_REJECT, "Rejection allowed: background lowers the score"),
)

GEOMETRY_COLUMNS = ("tlx", "tly", "brx", "bry")
SCORE_COLUMN = "score"
# Older Scope files: the fifth column is the background probability (score =
# 1 - fond), and ';'-separated files name the corners ulx, uly, lrx, lry.
LEGACY_SCORE_COLUMN = "fond"
LEGACY_GEOMETRY_COLUMNS = ("ulx", "uly", "lrx", "lry")
POOL_COLUMNS = ("img", "index", *GEOMETRY_COLUMNS, SCORE_COLUMN)
DEFAULT_EXTENSION = ".out"
DEFAULT_DECIMALS = 4
IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
# Two box values are the same box when their texts match, or when they are
# numbers this close (a pool written through floats: 238.6 and 238.60).
BOX_TOLERANCE = 1e-4
# How many offending items a message names before saying "and N more".
NAMED = 5
# A written class name must survive a CSV header.
FORBIDDEN_IN_CLASS = (",", ";", "\n", "\r", '"')


def _named(items, n: int = NAMED) -> str:
    items = [str(i) for i in items]
    head = ", ".join(items[:n])
    return head + (f" and {len(items) - n:,} more" if len(items) > n else "")


def _log(msg: str) -> None:
    print(f"[lookin] detection export: {msg}", flush=True)


# ---- paths and image keys ---------------------------------------------------------

def strip_image_extension(text: str) -> str:
    """`a/b/img_001.png` -> `a/b/img_001`: Scope names a prediction file
    after its image with or without the image's extension
    (`img_001.png.out` and `img_001.out` both pair with `img_001.png`)."""
    lower = text.lower()
    for ext in IMAGE_EXTENSIONS:
        if lower.endswith(ext):
            return text[: -len(ext)]
    return text


def image_key(path: str) -> str:
    """The key an image is joined on: its path with forward slashes, no
    leading './', no image extension."""
    text = str(path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return strip_image_extension(text)


def tree_file_key(path: str, extension: str) -> str:
    """The image key of a prediction file: its path without the prediction
    extension, then without an image extension."""
    text = str(path).replace("\\", "/")
    if extension and text.lower().endswith(extension.lower()):
        text = text[: -len(extension)]
    return image_key(text)


# ---- the pool ---------------------------------------------------------------------

@dataclass
class PoolRow:
    uuid: str
    img: str            # image path as the pool holds it
    key: str            # image_key(img)
    index: int          # line of the detection in its image's file, 0 = first after the header
    box: tuple          # (tlx, tly, brx, bry) as text
    score: str          # the detector's score as text


@dataclass
class Pool:
    path: str
    rows: list
    by_uuid: dict
    by_line: dict       # (key, index) -> PoolRow
    keys: list          # image keys, first-seen order
    problems: list      # blocking: duplicated ids or lines


def read_pool(path: str, id_column: str = "uuid", split_column: str = "", split_value: str = "") -> Pool:
    """The pool CSV, every value read as text (the digits of a box are
    written back as they are). Raises ValueError, in words for the user,
    when the file is not a pool."""
    path = str(Path(path).expanduser())
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except FileNotFoundError:
        raise ValueError(f"The pool CSV {path} does not exist.")
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as ex:
        raise ValueError(f"The pool CSV {path} cannot be read: {ex}")
    id_column = id_column or "uuid"
    missing = [c for c in (id_column, *POOL_COLUMNS) if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is not a pool CSV: it has no {', '.join(missing)} column. A pool has one row per "
                         f"detection: {id_column}, {', '.join(POOL_COLUMNS)}.")
    if split_column:
        if split_column not in frame.columns:
            raise ValueError(f"The pool CSV {path} has no '{split_column}' column to keep the rows of "
                             f"'{split_value}'.")
        frame = frame[frame[split_column] == split_value]
    if frame.empty:
        raise ValueError(f"The pool CSV {path} holds no row"
                         f"{f' where {split_column!r} is {split_value!r}' if split_column else ''}.")
    rows, problems, bad_index = [], [], []
    for uid, img, index, tlx, tly, brx, bry, score in zip(
            frame[id_column], frame["img"], frame["index"], frame["tlx"], frame["tly"], frame["brx"], frame["bry"],
            frame[SCORE_COLUMN]):
        try:
            line = int(str(index).strip())
            if line < 0:
                raise ValueError
        except ValueError:
            bad_index.append(uid)
            continue
        rows.append(PoolRow(str(uid), str(img), image_key(img), line, (tlx, tly, brx, bry), str(score)))
    if bad_index:
        problems.append(f"{len(bad_index):,} pool row(s) have an 'index' that is not a line number (0, 1, ...): "
                        f"{_named(bad_index)}.")
    by_uuid, by_line, keys, seen = {}, {}, [], set()
    dup_ids, dup_lines = [], []
    for row in rows:
        if row.uuid in by_uuid:
            dup_ids.append(row.uuid)
        by_uuid[row.uuid] = row
        if (row.key, row.index) in by_line:
            dup_lines.append(f"{row.img} line {row.index}")
        by_line[(row.key, row.index)] = row
        if row.key not in seen:
            seen.add(row.key)
            keys.append(row.key)
    if dup_ids:
        problems.append(f"{len(dup_ids):,} id(s) appear more than once in the pool: {_named(sorted(set(dup_ids)))}.")
    if dup_lines:
        problems.append(f"{len(dup_lines):,} detection(s) appear more than once in the pool (same image, same "
                        f"line): {_named(dup_lines)}.")
    return Pool(path, rows, by_uuid, by_line, keys, problems)


# ---- a tree of prediction files -----------------------------------------------------

@dataclass
class TreeFile:
    path: str           # as found or listed (absolute)
    relative: str       # under the tree's root: where its copy goes
    key: str            # tree_file_key(relative)
    header: list
    lines: list         # each a list of the line's fields, as text
    score_is_background: bool = False   # legacy: the fifth column is 'fond'


@dataclass
class Tree:
    source: str
    root: str
    extension: str
    files: list         # in the order the consumer reads them
    problems: list      # blocking


def _split(line: str, sep: str) -> list:
    return [part.strip() for part in line.rstrip("\r\n").split(sep)]


def read_tree_file(path: str) -> TreeFile:
    """One prediction file. Raises ValueError when it is not one."""
    with open(path, encoding="utf-8", newline="") as handle:
        text = handle.read()
    raw = [line for line in text.splitlines() if line.strip()]
    if not raw:
        raise ValueError(f"{path} is empty: a prediction file has at least its header line")
    sep = ";" if raw[0].count(";") > raw[0].count(",") else ","
    header = _split(raw[0], sep)
    head = [h.lower() for h in header[:5]]
    if len(header) < 5 or (tuple(head[:4]) not in (GEOMETRY_COLUMNS, LEGACY_GEOMETRY_COLUMNS)
                           or head[4] not in (SCORE_COLUMN, LEGACY_SCORE_COLUMN)):
        raise ValueError(f"{path} is not a Scope prediction file: its header starts with "
                         f"{','.join(header[:5])!r} instead of tlx,tly,brx,bry,score")
    lines = [_split(line, sep) for line in raw[1:]]
    short = [i for i, line in enumerate(lines) if len(line) < 5]
    if short:
        raise ValueError(f"{path}: line(s) {_named(short)} have fewer than the five box and score values")
    return TreeFile(path, "", "", header, lines, head[4] == LEGACY_SCORE_COLUMN)


def _common_root(paths: list) -> str:
    if len(paths) == 1:
        return str(Path(paths[0]).parent)
    return os.path.commonpath([str(Path(p).parent) for p in paths])


def read_tree(source: str, extension: str = DEFAULT_EXTENSION) -> Tree:
    """A tree of prediction files: a folder (every file with `extension`
    under it, sorted) or a text list of their paths, one per line (the order
    is kept: it is the order the consumer reads them in). Paths in a list
    are absolute, or relative to the list's folder. Raises ValueError when
    there is nothing to read."""
    source = str(Path(source).expanduser())
    extension = extension if extension.startswith(".") else "." + extension
    base = Path(source)
    if base.is_dir():
        paths = sorted(str(p) for p in base.rglob(f"*{extension}") if p.is_file())
        root = str(base)
        if not paths:
            raise ValueError(f"The folder {source} holds no {extension} file.")
    elif base.is_file():
        paths = []
        for line in base.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            path = Path(line).expanduser()
            if not path.is_absolute():
                path = base.parent / path
            if not str(path).lower().endswith(extension.lower()):
                # Scope lists may name the image: the prediction file is the
                # same path with the prediction extension.
                path = path.with_suffix(extension)
            paths.append(str(path))
        if not paths:
            raise ValueError(f"The list {source} names no file.")
        root = _common_root(paths)
    else:
        raise ValueError(f"{source} is neither a folder of {extension} files nor a list of them.")
    files, problems, missing, unreadable, seen = [], [], [], [], {}
    for path in paths:
        if not Path(path).is_file():
            missing.append(path)
            continue
        try:
            tree_file = read_tree_file(path)
        except (ValueError, OSError, UnicodeDecodeError) as ex:
            unreadable.append(str(ex))
            continue
        tree_file.relative = Path(path).relative_to(root).as_posix()
        tree_file.key = tree_file_key(tree_file.relative, extension)
        if tree_file.key in seen:
            problems.append(f"Two files of the tree are the same image: {seen[tree_file.key]} and {path}.")
            continue
        seen[tree_file.key] = path
        files.append(tree_file)
    if missing:
        problems.append(f"{len(missing):,} file(s) the list names do not exist: {_named(missing)}.")
    if unreadable:
        problems.append(f"{len(unreadable):,} file(s) cannot be read: {_named(unreadable, 3)}.")
    return Tree(source, root, extension, files, problems)


def _match_keys(tree: Tree, pool: Pool) -> tuple:
    """{pool image key: TreeFile}, and the pool keys no file matches or
    several do. A pool key matches the file whose key is that key, or ends
    with '/' + that key: a pool can name its images relative to a root the
    tree is deeper under."""
    by_name = defaultdict(list)
    for tree_file in tree.files:
        by_name[tree_file.key.rsplit("/", 1)[-1]].append(tree_file)
    matched, unmatched, ambiguous = {}, [], []
    for key in pool.keys:
        candidates = [f for f in by_name.get(key.rsplit("/", 1)[-1], ())
                      if f.key == key or f.key.endswith("/" + key) or key.endswith("/" + f.key)]
        exact = [f for f in candidates if f.key == key]
        if exact:
            candidates = exact
        if not candidates:
            unmatched.append(key)
        elif len(candidates) > 1:
            ambiguous.append(key)
        else:
            matched[key] = candidates[0]
    return matched, unmatched, ambiguous


def _same_value(a: str, b: str) -> bool:
    if str(a).strip() == str(b).strip():
        return True
    try:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=BOX_TOLERANCE)
    except ValueError:
        return False


# ---- the class mapping ------------------------------------------------------------

@dataclass
class ClassMapping:
    """Where each model class goes: an output class, or background."""
    targets: dict       # model label -> output class (background classes absent)
    background: tuple   # model labels that mean "nothing here"

    def outputs(self, labels: list) -> list:
        """The written class columns, in the order of the model's classes."""
        return list(dict.fromkeys(self.targets[str(l)] for l in labels if str(l) not in self.background))


def build_mapping(labels: list, background=(), targets: Optional[dict] = None) -> ClassMapping:
    """The mapping of one experiment's classes: `background` lists the
    classes that mean "nothing here", `targets` gives the output class of
    the others (a class it leaves out keeps its own name). Raises
    ValueError, in words for the user, when the mapping cannot be written."""
    names = [str(l) for l in labels]
    asked = {str(b) for b in (background or ())}
    unknown_bg = sorted(asked - set(names))
    background = tuple(n for n in names if n in asked)
    if unknown_bg:
        raise ValueError(f"background class(es) the experiment does not have: {_named(unknown_bg)}")
    given = {str(k): str(v).strip() for k, v in (targets or {}).items()}
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise ValueError(f"the class mapping names class(es) the experiment does not have: {_named(unknown)}")
    out = {}
    for name in names:
        if name in background:
            continue
        target = given.get(name) or name
        bad = [c for c in FORBIDDEN_IN_CLASS if c in target]
        if bad:
            raise ValueError(f"the output class {target!r} (for {name!r}) holds {bad[0]!r}, which a CSV header "
                             f"cannot carry")
        if target.lower() in (*GEOMETRY_COLUMNS, SCORE_COLUMN):
            raise ValueError(f"the output class {target!r} (for {name!r}) is the name of a box or score column")
        out[name] = target
    if not out:
        raise ValueError("every class is background: there is no class column left to write")
    return ClassMapping(out, background)


def read_mapping_csv(path: str) -> tuple:
    """({model class: output class}, [background classes]) from a CSV with a
    'class,out_class' header ('#' starts a comment). An out_class of
    'background' marks a background class."""
    try:
        frame = pd.read_csv(Path(path).expanduser(), comment="#", dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as ex:
        raise ValueError(f"The class mapping {path} cannot be read: {ex}")
    missing = {"class", "out_class"} - set(frame.columns)
    if missing:
        raise ValueError(f"The class mapping {path} has no {', '.join(sorted(missing))} column: it needs a "
                         f"'class,out_class' header.")
    targets, background = {}, []
    for source, target in zip(frame["class"], frame["out_class"]):
        source, target = str(source).strip(), str(target).strip()
        if not source:
            continue
        if target.lower() == "background":
            background.append(source)
        else:
            targets[source] = target
    return targets, background


def mapping_csv(mapping: ClassMapping, labels: list) -> str:
    """The mapping as the CSV read_mapping_csv reads."""
    lines = ["class,out_class"]
    for label in labels:
        label = str(label)
        lines.append(f"{label},{'background' if label in mapping.background else mapping.targets[label]}")
    return "\n".join(lines) + "\n"


# ---- the scores --------------------------------------------------------------------

@dataclass
class ClassScores:
    """What a decision produces for every crop: one probability per model
    class (rows sum to 1). The export only needs this, so any rule that can
    produce it -- the per-class biases today -- is exported the same way."""
    uuids: list
    labels: list
    probabilities: np.ndarray       # (n, k)
    source: str                     # one line saying where they come from
    rule: Optional[dict] = None     # the decision rule applied, if any


def experiment_scores(state, experiment_name: str) -> ClassScores:
    """The scores of an experiment as every tab reads it: its decision rule
    applied (AppState.apply_decision_rule). Logits are turned into
    probabilities with a softmax; scores that are neither (independent
    sigmoids) are refused, since no background probability can be read
    from them."""
    from lookin.core import decision_rule as dr

    exp = state.experiments[experiment_name]
    raw = exp.raw_df if exp.raw_df is not None else exp.df
    space, reason = dr.score_space(raw[exp.score_cols].to_numpy(dtype=np.float64))
    if space is None:
        raise ValueError(f"The scores of {experiment_name} cannot be exported as class probabilities: {reason}.")
    scores = exp.df[exp.score_cols].to_numpy(dtype=np.float64)
    if space == dr.SPACE_LOGIT:
        scores = np.where(np.isnan(scores), -np.inf, scores)
        top = scores.max(axis=1, keepdims=True)
        top[~np.isfinite(top)] = 0.0
        scores = np.exp(scores - top)
    scores = np.nan_to_num(np.clip(scores, 0.0, None), nan=0.0)
    total = scores.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        probabilities = np.where(total > 0, scores / np.where(total > 0, total, 1.0), 0.0)
    rule = exp.decision_rule
    if rule:
        source = (f"experiment {experiment_name}, read with its decision rule: {dr.describe_rule(rule)} "
                  f"({rule.get('created', '')})")
    else:
        source = f"experiment {experiment_name}, scores as read (no decision rule applied)"
    labels = [str(l) for l in exp.class_labels[: len(exp.score_cols)]]
    return ClassScores(exp.df[exp.uuid_col].astype(str).tolist(), labels, probabilities, source,
                       dict(rule) if rule else None)


@dataclass
class Delivered:
    """The scores as written, for every crop: the output class columns, the
    background probability, and the decision each side reads."""
    columns: list               # written class names
    values: np.ndarray          # (n, len(columns)) as written, before rounding
    background: np.ndarray      # (n,) P(background) after the rule
    decision: np.ndarray        # (n,) column Scope's argmax picks
    # (n,) what the experiment, as Lookin reads it, decides -- the argmax over
    # every model class, mapped: an output class, or "" for background.
    lookin_decision: list


def deliver(scores: ClassScores, mapping: ClassMapping, mode: str) -> Delivered:
    """The class columns of every crop in `mode` (see the module)."""
    if mode not in dict(MODES):
        raise ValueError(f"mode must be one of {', '.join(dict(MODES))}; got {mode!r}")
    labels = scores.labels
    columns = mapping.outputs(labels)
    p = scores.probabilities
    bg_cols = [j for j, l in enumerate(labels) if l in mapping.background]
    background = p[:, bg_cols].sum(axis=1) if bg_cols else np.zeros(len(p))
    fused = np.zeros((len(p), len(columns)))
    for j, label in enumerate(labels):
        if label not in mapping.background:
            fused[:, columns.index(mapping.targets[label])] += p[:, j]
    if mode == MODE_CLASSES_ONLY:
        total = fused.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            fused = np.where(total > 0, fused / np.where(total > 0, total, 1.0), 0.0)
    decision = fused.argmax(axis=1) if len(columns) else np.zeros(len(p), dtype=np.int64)
    # Lookin's own decision: the argmax over the model's classes (the rule's
    # classes out of the decision have 0 there), then mapped.
    best = p.argmax(axis=1)
    lookin = ["" if labels[j] in mapping.background else mapping.targets[labels[j]] for j in best]
    return Delivered(columns, fused, background, decision, lookin)


def written_score(mode: str, detector_score: float, background: float) -> float:
    """The `score` a line carries: the detector's in classes_only, scaled by
    1 - P(background) in reject."""
    if mode == MODE_REJECT:
        return detector_score * max(0.0, 1.0 - background)
    return detector_score


def _format(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


# ---- planning an export ---------------------------------------------------------------

@dataclass
class ExportSpec:
    """Everything an export is made of (the tab's fields, a tool's arguments)."""
    pool_path: str
    out_root: str
    name: str
    tree_path: str = ""             # folder or list of prediction files; "" = rebuild from the pool
    extension: str = DEFAULT_EXTENSION
    id_column: str = "uuid"
    split_column: str = ""
    split_value: str = ""
    mode: str = MODE_CLASSES_ONLY
    background: tuple = ()
    targets: dict = field(default_factory=dict)
    decimals: int = DEFAULT_DECIMALS
    abspaths_prefix: str = ""


@dataclass
class _Line:
    fields: list        # the line as written, before the class columns are formatted
    uuid: str


@dataclass
class _File:
    relative: str       # under the export folder
    header: list
    lines: list         # list of _Line
    source: str = ""    # the tree file it copies, if any
    legacy: bool = False  # its fifth column is 'fond' (score = 1 - fond)


@dataclass
class DecisionSummary:
    """How the delivered decisions compare with Lookin's, on the rows the
    dataset labels (None when no dataset is loaded)."""
    rows: int
    accuracy_lookin: float
    macro_f1_lookin: float
    accuracy_delivered: float
    macro_f1_delivered: float
    n_background_rows: int      # rows labelled background (left out in classes_only)
    note: str = ""


@dataclass
class ExportPlan:
    spec: ExportSpec
    experiment: str
    columns: list = field(default_factory=list)
    files: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)
    blocking: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    mapping: Optional[ClassMapping] = None
    labels: list = field(default_factory=list)
    source: str = ""
    rule: Optional[dict] = None
    summary: Optional[DecisionSummary] = None
    # Per written line, in file order: (column Scope's argmax must read).
    expected: dict = field(default_factory=dict)    # relative -> list of decision columns

    @property
    def ok(self) -> bool:
        return not self.blocking

    @property
    def folder(self) -> Path:
        return Path(self.spec.out_root).expanduser() / self.spec.name

    @property
    def list_path(self) -> Path:
        return Path(self.spec.out_root).expanduser() / f"abspaths_{self.spec.name}.txt"


def score_meaning(mode: str) -> str:
    """What the `score` column of an export means -- said to the user
    wherever a mode is picked, and written in SOURCE.md."""
    if mode == MODE_REJECT:
        return ("score = detector score x (1 - P(background)): the classifier may reject a detection, softly. A "
                "box the classifier finds empty gets a lower score, so Scope's confidence threshold drops it; "
                "no line is removed, and a box whose background probability is the highest class can still keep "
                "a score above the threshold. The class columns sum to 1 - P(background).")
    return ("score = the detector's score, untouched: the classifier only names the object the detector found and "
            "cannot reject it. The class columns are the object classes renormalised to sum to 1.")


def check_output(spec: ExportSpec) -> Optional[str]:
    """Why the export cannot be written where asked, or None."""
    name = (spec.name or "").strip()
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        return f"The export name {spec.name!r} cannot be a folder name: use letters, digits, '-' or '_'."
    if not (spec.out_root or "").strip():
        return "Choose the folder the export is written under."
    root = Path(spec.out_root).expanduser()
    if root.exists() and not root.is_dir():
        return f"{root} is a file, not a folder."
    folder, listing = root / name, root / f"abspaths_{name}.txt"
    if folder.exists():
        count = sum(1 for _ in folder.rglob("*")) if folder.is_dir() else 1
        return (f"{folder} already exists ({count:,} item(s) in it). Lookin never overwrites a delivered tree, so "
                f"that any comparison made with it can be replayed: choose another export name, or delete or move "
                f"that folder yourself first.")
    if listing.exists():
        return (f"{listing} already exists: it is the file list of an earlier export with that name. Lookin never "
                f"overwrites one: choose another export name, or delete or move that file yourself first.")
    return None


def _uuid_and_rows(scores: ClassScores) -> dict:
    index = {}
    for i, uid in enumerate(scores.uuids):
        index[uid] = i
    return index


def plan_export(spec: ExportSpec, scores: ClassScores, experiment: str = "",
                progress: Optional[Callable[[str], None]] = None) -> ExportPlan:
    """Read and join everything, compute every line, check what can be
    checked -- and write nothing. plan.blocking says, in words for the user,
    every reason the export cannot be written as asked."""
    say = progress or (lambda _m: None)
    plan = ExportPlan(spec, experiment, labels=list(scores.labels), source=scores.source, rule=scores.rule)
    if spec.mode not in dict(MODES):
        plan.blocking.append(f"Unknown mode {spec.mode!r}: one of {', '.join(dict(MODES))}.")
        return plan
    try:
        decimals = int(spec.decimals)
        if not 1 <= decimals <= 10:
            raise ValueError
    except (TypeError, ValueError):
        plan.blocking.append("The number of decimals must be a whole number from 1 to 10.")
        return plan
    try:
        plan.mapping = build_mapping(scores.labels, spec.background, spec.targets)
    except ValueError as ex:
        plan.blocking.append(f"The class mapping cannot be used: {ex}.")
        return plan
    where = check_output(spec)
    if where:
        plan.blocking.append(where)

    say("Reading the pool...")
    try:
        pool = read_pool(spec.pool_path, spec.id_column, spec.split_column, spec.split_value)
    except ValueError as ex:
        plan.blocking.append(str(ex))
        return plan
    plan.blocking.extend(pool.problems)

    tree = None
    if (spec.tree_path or "").strip():
        say("Reading the prediction files...")
        try:
            tree = read_tree(spec.tree_path, spec.extension or DEFAULT_EXTENSION)
        except (ValueError, OSError) as ex:
            plan.blocking.append(str(ex))
            return plan
        plan.blocking.extend(tree.problems)

    say("Computing the class columns...")
    delivered = deliver(scores, plan.mapping, spec.mode)
    plan.columns = delivered.columns
    row_of = _uuid_and_rows(scores)
    if len(row_of) != len(scores.uuids):
        plan.blocking.append(f"{len(scores.uuids) - len(row_of):,} id(s) appear more than once in the results of "
                             f"{experiment}: which of their predictions to write is not defined.")

    # Detections with no prediction stop the export: their line would have
    # to be written with scores nobody computed.
    unpredicted = [row for row in pool.rows if row.uuid not in row_of]
    if unpredicted:
        plan.blocking.append(
            f"{len(unpredicted):,} detection(s) of the pool have no prediction in {experiment}: "
            f"{_named(f'{r.uuid} ({r.img} line {r.index})' for r in unpredicted)}. Every detection needs one; run "
            f"the classifier on them, or give the pool of the crops this experiment was run on.")
    unused = len(set(row_of) - set(pool.by_uuid))
    if unused:
        plan.notes.append(f"{unused:,} prediction(s) of {experiment} are not detections of this pool (another "
                          f"split, or other images): they are not written.")

    header = [*GEOMETRY_COLUMNS, SCORE_COLUMN, *delivered.columns]
    files: list = []
    say("Placing the predictions on the detections...")
    if tree is not None:
        matched, unmatched, ambiguous = _match_keys(tree, pool)
        if unmatched:
            plan.blocking.append(f"{len(unmatched):,} image(s) of the pool have no file in the tree "
                                 f"{tree.source}: {_named(unmatched)}.")
        if ambiguous:
            plan.blocking.append(f"{len(ambiguous):,} image(s) of the pool match several files of the tree: "
                                 f"{_named(ambiguous)}. Name them in the pool by a longer path.")
        pool_key_of = {id(f): k for k, f in matched.items()}
        unknown_lines, mismatched, legacy = [], [], 0
        for tree_file in tree.files:
            key = pool_key_of.get(id(tree_file))
            out_lines = []
            for index, fields in enumerate(tree_file.lines):
                row = pool.by_line.get((key, index)) if key is not None else None
                if row is None:
                    unknown_lines.append(f"{tree_file.relative} line {index}")
                    continue
                if not all(_same_value(a, b) for a, b in zip(fields[:4], row.box)):
                    mismatched.append(f"{tree_file.relative} line {index} ({','.join(fields[:4])} in the file, "
                                      f"{','.join(row.box)} in the pool)")
                    continue
                out_lines.append(_Line(list(fields[:5]), row.uuid))
            if tree_file.score_is_background:
                legacy += 1
            files.append(_File(tree_file.relative, header, out_lines, tree_file.path, tree_file.score_is_background))
        if key_lines := [r for r in pool.rows if r.key in matched and r.index >= len(matched[r.key].lines)]:
            plan.blocking.append(f"{len(key_lines):,} detection(s) of the pool point past the last line of their "
                                 f"file: {_named(f'{r.img} line {r.index}' for r in key_lines)}.")
        if unknown_lines:
            plan.blocking.append(f"{len(unknown_lines):,} line(s) of the tree have no row in the pool, so no id "
                                 f"and no prediction: {_named(unknown_lines)}. The pool must cover every "
                                 f"detection of the tree.")
        if mismatched:
            plan.blocking.append(f"{len(mismatched):,} box(es) of the pool differ from the tree's at the same "
                                 f"line: {_named(mismatched, 3)}. This pool was not cut from this tree.")
        if legacy:
            plan.warnings.append(f"{legacy:,} file(s) of the tree carry the older 'fond' column instead of "
                                 f"'score': the detector's score is read as 1 - fond, and written as 'score'.")
        empty = sum(1 for f in tree.files if not f.lines)
        if empty:
            plan.notes.append(f"{empty:,} file(s) of the tree have no detection: they are written header only.")
    else:
        by_image = defaultdict(list)
        for row in pool.rows:
            by_image[row.key].append(row)
        escaping = [k for k in by_image if k.startswith("/") or ".." in k.split("/") or ":" in k.split("/")[0]]
        if escaping:
            plan.blocking.append(f"{len(escaping):,} image path(s) of the pool are absolute or climb out with "
                                 f"'..': {_named(escaping)}. Without a tree, files are named after the pool's "
                                 f"image paths, which must be relative.")
        holes = []
        ext = spec.extension or DEFAULT_EXTENSION
        for key in pool.keys:
            rows = sorted(by_image[key], key=lambda r: r.index)
            if [r.index for r in rows] != list(range(len(rows))):
                holes.append(key)
            files.append(_File(f"{key}{ext}", header,
                               [_Line([*r.box, r.score], r.uuid) for r in rows]))
        if holes:
            plan.warnings.append(f"{len(holes):,} image(s) of the pool do not number their detections 0, 1, 2, ... "
                                 f"without a gap: {_named(holes)}. Their lines are written in the pool's order.")
        plan.notes.append("No tree given: one file per image of the pool, rebuilt from it. An image with no "
                          "detection is not in the pool, so it gets no file.")

    # Fill the class columns and the score.
    say("Writing the lines in memory...")
    n_lines = n_background = n_fused_differs = 0
    bad_scores = []
    for f in files:
        decisions = []
        for line in f.lines:
            i = row_of.get(line.uuid)
            if i is None:
                continue
            fields = line.fields
            raw_score = fields[4]
            try:
                detector = float(raw_score)
                if f.legacy:
                    detector = 1.0 - detector
            except ValueError:
                bad_scores.append(f"{f.relative}: {raw_score!r}")
                detector = float("nan")
            background = float(delivered.background[i])
            if spec.mode == MODE_REJECT or f.legacy:
                score_text = _format(written_score(spec.mode, detector, background), decimals)
            else:
                score_text = raw_score
            fields[4] = score_text
            line.fields = fields[:5] + [_format(v, decimals) for v in delivered.values[i]]
            decisions.append(int(delivered.decision[i]))
            lookin = delivered.lookin_decision[i]
            if lookin == "":
                n_background += 1
            elif delivered.columns[int(delivered.decision[i])] != lookin:
                n_fused_differs += 1
            n_lines += 1
        plan.expected[f.relative] = decisions
    if bad_scores:
        plan.blocking.append(f"{len(bad_scores):,} detection score(s) are not numbers: {_named(bad_scores)}.")
    plan.files = files

    if n_fused_differs:
        plan.warnings.append(
            f"{n_fused_differs:,} detection(s) are read by Scope as another class than Lookin's decision: the "
            f"class mapping sums fine classes, and the summed column wins where the single best fine class "
            f"belongs to another output class. That is what the mapping means; check it is what you want.")
    if spec.mode == MODE_REJECT and n_background:
        plan.notes.append(f"{n_background:,} detection(s) have a background class as Lookin's decision: their score "
                          f"is lowered, not removed (see what the score means).")
    if spec.mode == MODE_CLASSES_ONLY and n_background:
        plan.warnings.append(
            f"{n_background:,} detection(s) have a background class as the decision of the experiment as Lookin "
            f"reads it, but this mode cannot reject: Scope reads them as their best object class. Tune the rule "
            f"with the background classes out of the decision to decide among the objects only.")
    plan.counts = {
        "files": len(files),
        "lines": n_lines,
        "pool detections": len(pool.rows),
        "pool images": len(pool.keys),
        "decided background by the rule": n_background,
        "read as another class after fusion": n_fused_differs,
    }
    if tree is not None:
        plan.counts["tree files"] = len(tree.files)
    _check_rule(plan)
    return plan


def _check_rule(plan: ExportPlan) -> None:
    """Warn when the applied rule decides differently from the mode."""
    from lookin.core import decision_rule as dr

    out = set(dr.record_out_labels(plan.rule))
    background = set(plan.mapping.background) if plan.mapping else set()
    mode = plan.spec.mode
    if plan.rule and mode == MODE_CLASSES_ONLY and background and out != background:
        plan.warnings.append(
            "The decision rule applied to this experiment was not tuned with the background classes out of the "
            "decision, while this export keeps them out: the Decision Rule tab's metrics are not those of what is "
            "delivered (compare them below). Put "
            f"{_named(sorted(background))} out of the decision in the Decision Rule tab, and apply, to tune the "
            f"rule for this delivery.")
    if mode == MODE_REJECT and out:
        plan.warnings.append(
            f"The decision rule applied to this experiment keeps {_named(sorted(out))} out of the decision: their "
            f"probability is 0, so with rejection allowed no detection is rejected through them.")
    if not plan.rule:
        plan.notes.append("No decision rule is applied to this experiment: its scores are written as read.")


# ---- the decisions, compared ---------------------------------------------------------------

def summarize_decisions(plan: ExportPlan, scores: ClassScores, frame: pd.DataFrame, label_col: str,
                        uuid_col: str) -> Optional[DecisionSummary]:
    """Accuracy and macro F1 of Lookin's decision and of the delivered one,
    at the output classes, on the rows of `frame` (the dataset's labelled
    rows) that are detections of this export."""
    from lookin.core.metrics import compute_metrics

    if plan.mapping is None or frame is None or frame.empty:
        return None
    exported = {line.uuid for f in plan.files for line in f.lines}
    rows = frame[frame[uuid_col].astype(str).isin(exported)]
    if rows.empty:
        return None
    mapping = plan.mapping
    row_of = _uuid_and_rows(scores)
    index = np.array([row_of[str(u)] for u in rows[uuid_col]])
    delivered = deliver(scores, mapping, plan.spec.mode)
    background_name = "background"
    while background_name in delivered.columns:
        background_name = "_" + background_name

    def target(label):
        label = str(label)
        if label in mapping.background:
            return background_name
        return mapping.targets.get(label, label)

    truth = rows[label_col].map(target).to_numpy()
    # Lookin's decision as a one-hot score matrix: only accuracy and F1 are
    # read, and they depend on the argmax alone.
    lookin_cols = delivered.columns + [background_name]
    decided = [delivered.lookin_decision[i] or background_name for i in index]
    lookin_values = np.zeros((len(index), len(lookin_cols)))
    lookin_values[np.arange(len(index)), [lookin_cols.index(d) for d in decided]] = 1.0
    is_bg = truth == background_name
    lookin_frame = pd.DataFrame(lookin_values, columns=lookin_cols)
    lookin_frame["_truth"] = truth
    delivered_frame = pd.DataFrame(delivered.values[index], columns=delivered.columns)
    if plan.spec.mode == MODE_CLASSES_ONLY:
        lookin_frame = lookin_frame[~is_bg]
        delivered_frame = delivered_frame[~is_bg]
        note = ("Rows labelled background are left out of both: in this mode no detection can be rejected. "
                "Lookin's column decides as the applied rule does, background included unless the rule puts it "
                "out of the decision.")
    else:
        delivered_frame[background_name] = delivered.background[index]
        note = ("A rejection is counted as the background probability winning the argmax; in Scope it is a lower "
                "score, seen through its confidence threshold.")
    delivered_frame["_truth"] = truth[~is_bg] if plan.spec.mode == MODE_CLASSES_ONLY else truth
    if lookin_frame.empty:
        return None
    dcols = [c for c in delivered_frame.columns if c != "_truth"]
    lk = compute_metrics("lookin", _decided(lookin_frame, lookin_cols), "_truth", lookin_cols, lookin_cols)
    dv = compute_metrics("delivered", _decided(delivered_frame, dcols), "_truth", dcols, dcols)
    return DecisionSummary(len(lookin_frame), lk.accuracy, _macro_f1(lk), dv.accuracy, _macro_f1(dv),
                           int(is_bg.sum()), note)


def _macro_f1(metrics) -> float:
    """Macro F1 over the classes that have rows: a column some rows are
    predicted as but none is labelled (background, in classes_only) counts
    in the errors, not as a class of its own with an F1 of 0."""
    per_class = metrics.per_class
    if per_class is None or per_class.empty:
        return float("nan")
    present = per_class[per_class["support"] > 0]
    return float(present["f1"].mean()) if len(present) else float("nan")


def _decided(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    """A frame of scores with the derived columns compute_metrics reads:
    the argmax, its score, and whether it is right."""
    frame = frame.reset_index(drop=True).copy()
    values = frame[columns].to_numpy(dtype=np.float64)
    best = values.argmax(axis=1)
    frame["predicted_label"] = [columns[j] for j in best]
    frame["predicted_score"] = values[np.arange(len(values)), best]
    frame["correct"] = frame["predicted_label"] == frame["_truth"]
    return frame


# ---- writing ----------------------------------------------------------------------------

@dataclass
class ExportResult:
    folder: str
    list_path: str
    files: int
    lines: int
    verified: bool
    problems: list          # what the check after writing found (empty when verified)
    rounding_ties: int      # lines whose argmax is a tie once rounded


def write_export(plan: ExportPlan) -> ExportResult:
    """Write a planned export: into a temporary folder next to the target,
    renamed into place once complete -- an interrupted export leaves no half
    tree behind -- then read back and checked. Raises ValueError, with the
    reason, when the plan blocks or the target appeared meanwhile."""
    if plan.blocking:
        raise ValueError("The export cannot be written: " + " ".join(plan.blocking))
    where = check_output(plan.spec)
    if where:
        raise ValueError(where)
    spec = plan.spec
    root = Path(spec.out_root).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{spec.name}.writing-", dir=root))
    try:
        for f in plan.files:
            target = staging / f.relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "w", encoding="utf-8", newline="") as handle:
                handle.write(",".join(f.header) + "\n")
                for line in f.lines:
                    handle.write(",".join(line.fields) + "\n")
        (staging / "SOURCE.md").write_text(source_markdown(plan), encoding="utf-8")
        (staging / "class_mapping.csv").write_text(mapping_csv(plan.mapping, plan.labels), encoding="utf-8")
        folder = root / spec.name
        if folder.exists():
            raise ValueError(f"{folder} appeared while the export was being written: nothing was replaced.")
        os.replace(staging, folder)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    prefix = (spec.abspaths_prefix or "").rstrip("/")
    with open(plan.list_path, "w", encoding="utf-8", newline="") as handle:
        for f in plan.files:
            path = (folder / f.relative).as_posix()
            if prefix:
                path = prefix + "/" + spec.name + "/" + f.relative
            handle.write(path + "\n")
    problems, ties = verify_export(plan)
    lines = sum(len(f.lines) for f in plan.files)
    _log(f"wrote {len(plan.files):,} file(s), {lines:,} line(s) under {folder}"
         f"{'' if not problems else ' -- the check after writing found problems'}")
    return ExportResult(str(folder), str(plan.list_path), len(plan.files), lines, not problems, problems, ties)


def verify_export(plan: ExportPlan) -> tuple:
    """Read the written tree back: one header everywhere, the same files and
    the same number of lines as planned, the box of every line as it was,
    and the class Scope's argmax reads equal to the planned one. Returns
    (problems, lines whose argmax is a tie once rounded)."""
    folder = plan.folder
    problems, ties = [], 0
    header = ",".join([*GEOMETRY_COLUMNS, SCORE_COLUMN, *plan.columns])
    wrong_header, wrong_count, wrong_box, wrong_class = [], [], [], []
    extension = plan.spec.extension or DEFAULT_EXTENSION
    written = {p.relative_to(folder).as_posix() for p in folder.rglob(f"*{extension}") if p.is_file()}
    written -= {"SOURCE.md", "class_mapping.csv"}
    expected_files = {f.relative for f in plan.files}
    if written != expected_files:
        problems.append(f"The folder holds {len(written):,} file(s) where {len(expected_files):,} were written.")
    for f in plan.files:
        path = folder / f.relative
        try:
            text = path.read_text(encoding="utf-8").splitlines()
        except OSError as ex:
            problems.append(f"{path} cannot be read back: {ex}")
            continue
        if not text or text[0] != header:
            wrong_header.append(f.relative)
            continue
        body = text[1:]
        if len(body) != len(f.lines):
            wrong_count.append(f.relative)
            continue
        decisions = plan.expected.get(f.relative, [])
        for index, (line, planned) in enumerate(zip(body, f.lines)):
            fields = line.split(",")
            if fields[:4] != planned.fields[:4]:
                wrong_box.append(f"{f.relative} line {index}")
                continue
            values = np.array([float(v) for v in fields[5:]])
            if values.size == 0:
                continue
            top = values.max()
            if (values == top).sum() > 1:
                ties += 1
            if index < len(decisions) and int(values.argmax()) != decisions[index]:
                wrong_class.append(f"{f.relative} line {index}")
    if wrong_header:
        problems.append(f"{len(wrong_header):,} file(s) do not start with the header {header}: {_named(wrong_header)}.")
    if wrong_count:
        problems.append(f"{len(wrong_count):,} file(s) hold another number of lines than planned: "
                        f"{_named(wrong_count)}.")
    if wrong_box:
        problems.append(f"{len(wrong_box):,} line(s) carry another box than their source: {_named(wrong_box)}.")
    if wrong_class:
        problems.append(f"{len(wrong_class):,} line(s) are read by Scope as another class than planned, because "
                        f"rounding to {plan.spec.decimals} decimals made two classes equal: "
                        f"{_named(wrong_class)}. Export again with more decimals.")
    return problems, ties


def source_markdown(plan: ExportPlan) -> str:
    """SOURCE.md: what the tree came from and how to read it."""
    from lookin.core import decision_rule as dr

    spec = plan.spec
    mapping = plan.mapping
    rule = plan.rule
    if rule:
        tuned = ("the evaluated rows themselves (optimistic)" if dr.is_tuned_on_evaluation(rule)
                 else f"{rule.get('n_rows', 0):,} rows where '{rule.get('split_column')}' is "
                      f"'{rule.get('split_value')}'")
        labels = rule.get("labels") or {}
        out = set(rule.get("out_of_decision") or [])
        biases = ", ".join(f"{labels.get(c, c)} {'out of the decision' if c in out else f'{b:+.4f}'}"
                           for c, b in sorted((rule.get("biases") or {}).items()))
        rule_rows = (f"| decision rule | {dr.describe_rule(rule)}, tuned on {tuned}, "
                     f"{rule.get('objective') or 'set by hand'}, {rule.get('created', '')} |\n"
                     f"| biases | {biases} |\n")
    else:
        rule_rows = "| decision rule | none: the experiment's scores as read |\n"
    fused = "; ".join(f"{', '.join(l for l in plan.labels if mapping.targets.get(l) == target)} -> {target}"
                      for target in plan.columns)
    counts = "\n".join(f"| {name} | {value:,} |" if isinstance(value, int) else f"| {name} | {value} |"
                       for name, value in plan.counts.items())
    mode_label = dict(MODES)[spec.mode]
    text = f"""# {spec.name}

Written on {datetime.now():%Y-%m-%d %H:%M} by Lookin's detection export.

| | |
|---|---|
| predictions | {plan.source} |
| pool | `{spec.pool_path}` |
| tree | {f'`{spec.tree_path}`' if spec.tree_path else 'none: rebuilt from the pool'} |
{rule_rows}| mode | `{spec.mode}`: {mode_label} |
| background classes | {', '.join(mapping.background) or 'none'} |
| class columns | {', '.join(plan.columns)} |
| class mapping | {fused} (also in `class_mapping.csv`) |
| decimals | {spec.decimals} |
{counts}

## What the columns mean

* The four box values are copied from the source as they were.
* {score_meaning(spec.mode)}
* Scope decides the class of a box by the highest class column: that is Lookin's decision
  {'among the object classes' if spec.mode == MODE_CLASSES_ONLY else ''}, fused by the class mapping.
"""
    if plan.warnings:
        text += "\n## Warnings at export\n\n" + "\n".join(f"* {w}" for w in plan.warnings) + "\n"
    if plan.notes:
        text += "\n## Notes\n\n" + "\n".join(f"* {n}" for n in plan.notes) + "\n"
    return text


# ---- the whole export, in one call ---------------------------------------------------------

def export_experiment(state, experiment_name: str, spec: ExportSpec, write: bool = True,
                      progress: Optional[Callable[[str], None]] = None) -> tuple:
    """Plan (and, with `write`, write) the export of one experiment of a
    workspace: (plan, result or None). What the tab and the tools call."""
    if experiment_name not in state.experiments:
        raise ValueError(f"No experiment named {experiment_name!r} in this workspace.")
    scores = experiment_scores(state, experiment_name)
    plan = plan_export(spec, scores, experiment_name, progress)
    if plan.mapping is not None and state.dataset is not None and state.dataset.columns.has_ids():
        try:
            frame = state.merged(experiment_name)
            plan.summary = summarize_decisions(plan, scores, frame, state.dataset.columns.label_col,
                                               state.dataset.columns.uuid_col)
        except (ValueError, KeyError) as ex:
            plan.notes.append(f"The decisions could not be compared on the dataset's labels: {ex}")
    if not write or plan.blocking:
        return plan, None
    return plan, write_export(plan)


def export_results_csv(results_path: str, spec: ExportSpec, rule_path: str = "", uuid_col: str = "uuid",
                       write: bool = True, progress: Optional[Callable[[str], None]] = None) -> tuple:
    """The export of a results CSV on its own, outside any workspace (the
    `lookin scope-export` command): read like an experiment, with the
    decision rule of `rule_path` applied when given -- the JSON the Decision
    Rule tab's "Export JSON" writes. (plan, result or None)."""
    import json

    from lookin.core.data_manager import AppState

    state = AppState()
    name = Path(results_path).stem
    state.add_experiment(str(Path(results_path).expanduser()), name, uuid_col=uuid_col)
    if rule_path:
        try:
            rule = json.loads(Path(rule_path).expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            raise ValueError(f"The decision rule {rule_path} cannot be read: {ex}")
        state.apply_decision_rule(name, rule)
    scores = experiment_scores(state, name)
    plan = plan_export(spec, scores, name, progress)
    if not write or plan.blocking:
        return plan, None
    return plan, write_export(plan)
