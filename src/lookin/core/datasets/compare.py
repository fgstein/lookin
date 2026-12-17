"""Two datasets side by side: which rows they share, which classes only one
of them has, how their class and source distributions differ, and which
labels changed on the rows they share.

Any two -- a derivative and its main dataset, train and test, two versions
of one dataset. The instances (sources, splits) are compared once; the
classes are compared mapping by mapping, for every mapping both have. The
distributions come from the two profiles; the row-level part reads the id
and label columns of both files, so it needs an id column on each side.
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

from lookin.core.datasets import config as dcfg
from lookin.core.datasets.profile import _read_text_columns

TOP_CHANGES = 20


def js_divergence(p: dict, q: dict) -> float:
    """Jensen-Shannon divergence (base 2, so between 0 and 1) between two
    count distributions over the union of their keys."""
    keys = sorted(set(p) | set(q))
    a = np.array([p.get(k, 0) for k in keys], dtype=float)
    b = np.array([q.get(k, 0) for k in keys], dtype=float)
    if a.sum() == 0 or b.sum() == 0:
        return float("nan")
    a, b = a / a.sum(), b / b.sum()
    m = (a + b) / 2

    def kl(x, y):
        mask = x > 0
        return float((x[mask] * np.log2(x[mask] / y[mask])).sum())
    return max(0.0, min(1.0, (kl(a, m) + kl(b, m)) / 2))


def _distribution(counts_a: list, counts_b: list) -> dict:
    a = {k: n for k, n in counts_a}
    b = {k: n for k, n in counts_b}
    total_a, total_b = sum(a.values()) or 1, sum(b.values()) or 1
    keys = sorted(set(a) | set(b), key=lambda k: (-(a.get(k, 0) + b.get(k, 0)), k))
    rows = [{"value": k, "a": a.get(k, 0), "b": b.get(k, 0),
             "share_a": a.get(k, 0) / total_a, "share_b": b.get(k, 0) / total_b} for k in keys]
    return {
        "rows": rows,
        "only_a": [k for k in keys if k in a and k not in b],
        "only_b": [k for k in keys if k in b and k not in a],
        "js_divergence": js_divergence(a, b),
    }


def _rows(a_path, a_roles: dict, b_path, b_roles: dict) -> dict:
    """Rows shared through the id columns, and for every mapping both
    datasets have, how many shared rows changed label -- and which changes
    are the most frequent."""
    a_id, b_id = a_roles.get(dcfg.ROLE_ID), b_roles.get(dcfg.ROLE_ID)
    if not a_id or not b_id:
        return {"error": "Row-level comparison needs an id column in both datasets."}
    common_maps = [m for m in a_roles.get(dcfg.ROLE_MAPPINGS, []) if m in b_roles.get(dcfg.ROLE_MAPPINGS, [])]
    a = _read_text_columns(a_path, [a_id] + common_maps)
    b = _read_text_columns(b_path, [b_id] + common_maps)
    a = a.dropna(subset=[a_id]).drop_duplicates(subset=[a_id]).set_index(a_id)
    b = b.dropna(subset=[b_id]).drop_duplicates(subset=[b_id]).set_index(b_id)
    common = a.index.intersection(b.index)
    out = {"common": int(len(common)), "only_a": int(len(a.index.difference(b.index))),
           "only_b": int(len(b.index.difference(a.index))), "mappings": {}}
    for name in common_maps:
        la, lb = a.loc[common, name], b.loc[common, name]
        changed = (la.fillna("") != lb.fillna(""))
        pairs = Counter(zip(la[changed].fillna("(none)"), lb[changed].fillna("(none)")))
        out["mappings"][name] = {"label_changes": int(changed.sum()),
                                 "top_changes": [[x, y, int(n)] for (x, y), n in pairs.most_common(TOP_CHANGES)]}
    return out


def split_counts(cross: dict | None, split: str, what: str) -> list:
    """(value, count) of one split's column of a profile's cross table
    (class_by_split, source_by_split)."""
    if not cross:
        raise ValueError(f"No {what} by split in this profile (no split column?).")
    if split not in cross["cols"]:
        known = ", ".join(c for c in cross["cols"] if c != "(other)")
        raise ValueError(f"No split {split!r} among the values listed: {known}.")
    j = cross["cols"].index(split)
    return [(row, counts[j]) for row, counts in zip(cross["rows"], cross["counts"]) if counts[j]]


def compare_split(a_profile: dict, b_profile: dict, split: str) -> dict:
    """Sources and classes of the rows of one split only, in two datasets:
    a change confined to the test rows is diluted, sometimes invisible, in
    the whole files' shares."""
    out = {"rows_a": sum(n for _, n in split_counts(a_profile.get("source_by_split") or _split_column(a_profile), split, "rows")),
           "rows_b": sum(n for _, n in split_counts(b_profile.get("source_by_split") or _split_column(b_profile), split, "rows")),
           "same_content": a_profile.get("hash") == b_profile.get("hash")}
    if a_profile.get("source_by_split") and b_profile.get("source_by_split"):
        out["sources"] = _distribution(split_counts(a_profile["source_by_split"], split, "sources"),
                                       split_counts(b_profile["source_by_split"], split, "sources"))
    ma, mb = a_profile.get("mappings", {}), b_profile.get("mappings", {})
    out["mappings"] = {name: _distribution(split_counts(ma[name].get("class_by_split"), split, "classes"),
                                           split_counts(mb[name].get("class_by_split"), split, "classes"))
                       for name in ma if name in mb}
    out["mappings_only_a"] = [m for m in ma if m not in mb]
    out["mappings_only_b"] = [m for m in mb if m not in ma]
    for d in out["mappings"].values():
        if d["js_divergence"] is not None and math.isnan(d["js_divergence"]):
            d["js_divergence"] = None
    return out


def _split_column(profile: dict) -> dict | None:
    """The splits summary as a one-row cross table, for a file without a
    source column."""
    splits = profile.get("splits")
    if not splits:
        return None
    return {"rows": ["(all)"], "cols": [v for v, _ in splits["counts"]], "counts": [[n for _, n in splits["counts"]]]}


def compare(a_path, a_profile: dict, b_path, b_profile: dict, rows: bool = True) -> dict:
    out = {"rows_a": a_profile.get("rows"), "rows_b": b_profile.get("rows"),
           "same_content": a_profile.get("hash") == b_profile.get("hash")}
    if a_profile.get("sources") and b_profile.get("sources"):
        out["sources"] = _distribution(a_profile["sources"]["counts"], b_profile["sources"]["counts"])
    if a_profile.get("splits") and b_profile.get("splits"):
        out["splits"] = _distribution(a_profile["splits"]["counts"], b_profile["splits"]["counts"])
    ma, mb = a_profile.get("mappings", {}), b_profile.get("mappings", {})
    out["mappings"] = {name: _distribution(ma[name]["classes"]["counts"], mb[name]["classes"]["counts"])
                       for name in ma if name in mb}
    out["mappings_only_a"] = [m for m in ma if m not in mb]
    out["mappings_only_b"] = [m for m in mb if m not in ma]
    for d in out["mappings"].values():
        if d["js_divergence"] is not None and math.isnan(d["js_divergence"]):
            d["js_divergence"] = None
    if rows:
        try:
            out["overlap"] = _rows(a_path, a_profile["roles"], b_path, b_profile["roles"])
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as ex:
            out["overlap"] = {"error": f"Could not read the id columns: {ex}"}
    return out
