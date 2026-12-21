"""What an agent can ask about the datasets, as plain functions returning
JSON-ready dicts -- the dataset half of the MCP endpoint (see
lookin/mcp_server.py, and core/agent_tools.py for the workspace half, whose
two rules apply here too: answers stay small, and caveats travel with the
numbers).

A dataset is named by its file name ("dataset_A.csv" or "dataset_A"), its
path from its shared folder's name ("datasets/A/A_clean.csv"), its absolute path, or its content
hash. A dataset can carry several *mappings* -- label columns, set in the
Datasets page's settings -- and class statistics are given per mapping. A
profile that is not cached yet is computed on the spot, which reads the
whole CSV once; nothing is ever written to the shared folders.
"""
from __future__ import annotations

from lookin.core.agent_tools import DEFAULT_TOP, MAX_TOP, _clean, _ms_to_iso, _top
from lookin.core import library as lib
from lookin.core import links
from lookin.core.datasets import config as dcfg, mlflow_link, profile as prof
from lookin.core.datasets.index import DatasetIndex

# Parts of get_dataset_stats. The instance ones do not depend on a mapping;
# the mapping ones are given for each mapping asked for.
INSTANCE_SECTIONS = ("sources", "splits", "source_by_split", "columns", "quality", "leakage")
MAPPING_SECTIONS = ("classes", "class_by_source", "class_by_split")
SECTIONS = MAPPING_SECTIONS + INSTANCE_SECTIONS
DEFAULT_SECTIONS = ("classes", "sources", "splits", "quality")
MAX_CROSS_ROWS = 50
MAX_ROWS = 50

__all__ = ["list_datasets", "get_dataset", "get_dataset_stats", "compare_datasets", "find_dataset_issues",
           "get_dataset_rows", "check_split_leakage", "SECTIONS", "DEFAULT_TOP", "MAX_TOP"]


def _index() -> DatasetIndex:
    index = DatasetIndex.get()
    index.ensure_scanned()
    return index


def _resolve(key: str):
    index = _index()
    f = index.find(key)
    if f is not None:
        f = index.refresh_file(f.path) or f
    if f is None:
        same = index.ambiguous(key)
        if len(same) > 1:
            raise ValueError(f"'{key}' names {len(same)} datasets: "
                             + ", ".join(x.relative() for x in same) + ". Use the relative path.")
        folders = ", ".join(index.config.folders) or "none configured"
        raise ValueError(f"No dataset '{key}' in the shared folders ({folders}). Call list_datasets.")
    return index, f


def _iso_ns(mtime_ns) -> str | None:
    from datetime import datetime, timezone

    if not mtime_ns:
        return None
    return datetime.fromtimestamp(int(mtime_ns) / 1e9, tz=timezone.utc).isoformat(timespec="seconds")


def _provenance(index: DatasetIndex, f, p: dict | None) -> dict:
    """Which file, as it is on disk, the answer was computed from: enough
    for whoever kept an earlier answer to tell it no longer holds."""
    out = {"path": f.path, "modified": _iso_ns(f.mtime_ns), "size_bytes": f.size,
           "content_hash": (p or {}).get("hash") or index.hash_of(f.path) or None,
           "rows": (p or {}).get("rows")}
    if index.fingerprints.get(f.path) and not index.hash_of(f.path):
        # Read before, and changed since: its numbers are those of the old
        # contents until get_dataset_stats reads it again.
        out["changed_since_last_read"] = True
    before = index.previous_of(f.path)
    if before:
        out["previous_version"] = {"content_hash": before.get("hash"), "modified": _iso_ns(before.get("mtime_ns")),
                                   "rows": before.get("rows")}
    return out


# A rewrite is reported as a warning this long after it happened; past it,
# it stays in "previous_version" only.
RECENT_CHANGE_DAYS = 7


def _change_warning(prov: dict) -> list:
    from datetime import datetime, timedelta, timezone

    if prov.get("changed_since_last_read"):
        return [f"{prov['path']} was modified on {prov['modified']}, after Lookin last read it: statistics "
                f"cached for it describe the earlier contents until they are computed again (get_dataset_stats)."]
    before = prov.get("previous_version")
    if not before or not prov.get("modified"):
        return []
    if datetime.now(timezone.utc) - datetime.fromisoformat(prov["modified"]) > timedelta(days=RECENT_CHANGE_DAYS):
        return []
    rows = (f": {before['rows']:,} rows then, {prov['rows']:,} now" if before.get("rows") is not None
            and prov.get("rows") is not None else "")
    return [f"{prov['path']} was rewritten on {prov['modified']} (Lookin had read it before, modified "
            f"{before['modified']}){rows}. Conclusions drawn from the earlier version may no longer hold."]


def _run_info(link: mlflow_link.Link) -> dict | None:
    if link.run is None:
        return None
    r = link.run
    return {"link": link.status, "why": link.reason, "server": r.uri, "experiment": r.experiment,
            "run_id": r.run_id, "run_name": r.run_name, "started": _ms_to_iso(r.start_time), "user": r.user,
            "description": r.description, "params": r.params, "metrics": r.metrics, "tags": r.tags,
            "csv_artifact": r.csv_path}


def _used_by(path: str) -> list:
    return [{"id": w.id, "name": w.name, "open_url": links.link(w.id)}
            for w in lib.list_workspaces() if w.mount.dataset_path == path]


def _warnings(p: dict) -> list:
    return [(f"[{i['mapping']}] " if i.get("mapping") else "") + i["message"]
            for i in prof.all_issues(p) if i["severity"] != prof.SEVERITY_INFO]


LIST_DEFAULT_LIMIT = 50


def list_datasets(contains: str = "", group: str = "", health: str = "", limit: int = LIST_DEFAULT_LIMIT,
                  offset: int = 0) -> dict:
    index = _index()
    out = []
    files = index.files
    if contains:
        files = [f for f in files if contains.lower() in f.relative().lower()]
    if group:
        files = [f for f in files if f.group() == group or f.group().startswith(group.rstrip("/") + "/")]
    matching = 0
    offset = max(0, int(offset or 0))
    limit = max(1, min(int(limit or LIST_DEFAULT_LIMIT), 500))
    for f in files:
        p = index.profile_of(f.path)
        if health and (p is None or prof.health(p) != health):
            continue
        matching += 1
        if matching <= offset or len(out) >= limit:
            continue
        link = index.link(f.path)
        entry = {"name": f.name, "path": f.relative(), "group": f.group(), "modified": _iso_ns(f.mtime_ns),
                 "derived_from": index.by_path[f.parent].relative() if f.parent else None, "size_bytes": f.size,
                 "mlflow": link.status or None, "mlflow_run": link.run.label() if link.run else None,
                 "open_url": links.dataset_link(f.path)}
        if p is not None:
            entry.update(rows=p["rows"], mappings={name: m["classes"]["n"] for name, m in p["mappings"].items()},
                         health=prof.health(p), issues=len(prof.all_issues(p)))
        else:
            entry["stats"] = "not computed yet (get_dataset_stats computes them)"
        out.append(entry)
    groups = sorted({f.group() for f in index.files})
    return _clean({"folders": index.config.folders, "label_columns": index.config.columns.get(dcfg.ROLE_MAPPINGS),
                   "total": len(index.files), "matching": matching, "count": len(out), "offset": offset,
                   "next_offset": offset + len(out) if offset + len(out) < matching else None,
                   "groups": groups if not (contains or group) else None, "datasets": out})


def get_dataset(dataset: str) -> dict:
    index, f = _resolve(dataset)
    p = index.profile_of(f.path)
    link = index.link(f.path)
    out = {
        "name": f.name, "path": f.path, "relative_path": f.relative(), "group": f.group(), "folder": f.root,
        "size_bytes": f.size, "content_hash": index.hash_of(f.path) or None,
        "derived_from": index.by_path[f.parent].relative() if f.parent else None,
        "derivatives": [index.by_path[c].relative() for c in f.children],
        "columns_setting": index.columns_for(f.path),
        "columns_overridden": f.path in index.config.overrides,
        "mlflow": _run_info(link),
        "used_by_workspaces": _used_by(f.path),
        "open_url": links.dataset_link(f.path),
    }
    out["file"] = prov = _provenance(index, f, p)
    out["warnings"] = _change_warning(prov)
    if p is not None:
        out.update(rows=p["rows"], columns=p["columns"], roles=p["roles"], mappings=list(p["mappings"]),
                   health=prof.health(p))
    return _clean(out)


def _cross(table: dict, top: int) -> dict:
    rows = table["rows"][:min(top, MAX_CROSS_ROWS)]
    return {"columns": table["cols"], "rows": [[r] + table["counts"][i] for i, r in enumerate(rows)],
            "rows_total": len(table["rows"])}


def _mapping_stats(m: dict, wanted: list, top: int) -> dict:
    out = {}
    if "classes" in wanted:
        c = m["classes"]
        out["classes"] = {"count": c["n"], "labelled_rows": c["labelled"], "unlabelled_rows": c["missing"],
                          "imbalance_max_over_min": c["imbalance"], "normalized_entropy": c["entropy"],
                          f"classes_under_{c['rare_min']}_rows": c["rare"],
                          "largest": c["counts"][:top], "smallest": c["counts"][::-1][:top]}
    for key in ("class_by_source", "class_by_split"):
        if key in wanted and m.get(key):
            out[key] = _cross(m[key], top)
    return out


def get_dataset_stats(dataset: str, mapping: str | None = None, sections: list | None = None,
                      top: int = DEFAULT_TOP) -> dict:
    index, f = _resolve(dataset)
    top = _top(top)
    p = index.compute(f.path)
    wanted = [s for s in (sections or DEFAULT_SECTIONS) if s in SECTIONS]
    roles = p["roles"]
    out = {"name": f.name, "rows": p["rows"],
           "roles": {k: roles.get(k) for k in (*dcfg.SINGLE_ROLES, dcfg.ROLE_MAPPINGS, dcfg.ROLE_GROUPS)},
           "configured_columns_missing": roles.get("missing", []),
           "health": prof.health(p), "open_url": links.dataset_link(f.path)}
    out["file"] = prov = _provenance(index, f, p)
    out["warnings"] = _change_warning(prov) + _warnings(p)
    if mapping is not None and mapping not in p["mappings"]:
        raise ValueError(f"'{f.name}' has no mapping '{mapping}'; it has: "
                         + (", ".join(p["mappings"]) or "none") + ".")
    if any(s in MAPPING_SECTIONS for s in wanted):
        names = [mapping] if mapping is not None else list(p["mappings"])
        out["mappings"] = {name: _mapping_stats(p["mappings"][name], wanted, top) for name in names}
    for key in ("sources", "splits"):
        if key in wanted and p.get(key):
            out[key] = {"count": p[key]["n"], "missing": p[key]["missing"], "values": p[key]["counts"][:top]}
    if "source_by_split" in wanted and p.get("source_by_split"):
        out["source_by_split"] = _cross(p["source_by_split"], top)
    if "leakage" in wanted and p.get("leakage") is not None:
        out["leakage"] = p["leakage"]
    if "columns" in wanted:
        cols = []
        for c in p.get("column_profiles", []):
            item = {k: c.get(k) for k in ("name", "kind", "missing", "unique")}
            if c.get("kind") == "numeric":
                item.update({k: c.get(k) for k in ("min", "max", "mean", "std")})
            elif c.get("top"):
                item["top"] = c["top"][:5]
            cols.append(item)
        out["columns"] = cols
    if "quality" in wanted:
        out["quality"] = p.get("quality", {})
    return _clean(out)


def _share_changes(d: dict, top: int) -> dict:
    rows = sorted(d["rows"], key=lambda r: -abs(r["share_b"] - r["share_a"]))[:top]
    return {"js_divergence": d["js_divergence"], "only_in_a": d["only_a"][:top], "only_in_b": d["only_b"][:top],
            "largest_share_changes": [{"value": r["value"], "a": r["a"], "b": r["b"],
                                       "share_a": r["share_a"], "share_b": r["share_b"]} for r in rows]}


def compare_datasets(dataset_a: str, dataset_b: str, top: int = DEFAULT_TOP, split: str = "") -> dict:
    index, a = _resolve(dataset_a)
    _, b = _resolve(dataset_b)
    top = _top(top)
    result = index.compare(a.path, b.path, split=split)
    prov_a = _provenance(index, a, index.profile_of(a.path))
    prov_b = _provenance(index, b, index.profile_of(b.path))
    out = {"a": a.relative(), "b": b.relative(), "file_a": prov_a, "file_b": prov_b,
           "warnings": _change_warning(prov_a) + _change_warning(prov_b), "rows_a": result["rows_a"], "rows_b": result["rows_b"],
           "same_content": result["same_content"], "open_url": links.dataset_link(a.path, b.path),
           "mappings_only_in_a": result["mappings_only_a"], "mappings_only_in_b": result["mappings_only_b"]}
    for key in ("sources", "splits"):
        if result.get(key):
            out[key] = _share_changes(result[key], top)
    out["mappings"] = {name: _share_changes(d, top) for name, d in result["mappings"].items()}
    if "overlap" in result:
        ov = dict(result["overlap"])
        for name, m in ov.get("mappings", {}).items():
            out["mappings"].setdefault(name, {})["label_changes_on_shared_rows"] = m["label_changes"]
            out["mappings"][name]["top_label_changes"] = [{"from": x, "to": y, "rows": n}
                                                          for x, y, n in m["top_changes"][:top]]
        ov.pop("mappings", None)
        out["rows_by_id"] = ov
    if split:
        out["split"] = split
        out["note"] = (f"Rows of split {split!r} only, in both files. The rows shared by id and their label changes "
                       f"are not compared in this mode: call without split for them.")
    return _clean(out)


def find_dataset_issues(dataset: str | None = None) -> dict:
    """Issues of one dataset, or of every dataset whose stats are cached."""
    index = _index()
    if dataset:
        _, f = _resolve(dataset)
        p = index.compute(f.path)
        prov = _provenance(index, f, p)
        return _clean({"name": f.name, "file": prov, "warnings": _change_warning(prov),
                       "health": prof.health(p), "issues": prof.all_issues(p)})
    out, pending = [], []
    for f in index.files:
        p = index.profile_of(f.path)
        if p is None:
            pending.append(f.relative())
            continue
        issues = prof.all_issues(p)
        if issues:
            out.append({"name": f.relative(), "health": prof.health(p), "issues": issues})
    order = {prof.SEVERITY_ERROR: 0, prof.SEVERITY_WARNING: 1, "ok": 2}
    out.sort(key=lambda d: order.get(d["health"], 3))
    return _clean({"datasets_with_issues": out, "not_computed_yet": pending,
                   "warnings": [f"{len(pending)} datasets have no stats yet; name one to compute it."] if pending else []})


def check_split_leakage(dataset: str, group_columns: list | None = None, examples: int = 5) -> dict:
    """Values of group columns (an image id, a sequence id) whose rows sit in
    more than one split."""
    import pandas as pd

    from lookin.core.datasets.leakage import split_leakage

    index, f = _resolve(dataset)
    p = index.compute(f.path)
    roles = p["roles"]
    split = roles[dcfg.ROLE_SPLIT]
    if not split:
        raise ValueError(f"'{f.name}' has no split column (the settings name '"
                         f"{index.columns_for(f.path).get(dcfg.ROLE_SPLIT)}'): there is nothing to leak across.")
    cols = list(dict.fromkeys(group_columns or roles.get(dcfg.ROLE_GROUPS) or []))
    if not cols:
        raise ValueError("Name the group columns (e.g. the column of the source image, or of a sequence): none is "
                         "set in the Datasets settings. Columns of this file: " + ", ".join(p["columns"]) + ".")
    unknown = [c for c in cols if c not in p["columns"]]
    if unknown:
        raise ValueError(f"No column {', '.join(map(repr, unknown))} in '{f.name}'. Columns: " + ", ".join(p["columns"]) + ".")
    frame = pd.read_csv(f.path, usecols=[split, *cols], dtype=str, keep_default_na=False, na_values=[""])
    leaks = split_leakage(frame, split, cols, examples=max(1, min(int(examples or 5), MAX_ROWS)))
    prov = _provenance(index, f, p)
    return _clean({"name": f.name, "file": prov, "warnings": _change_warning(prov), "split_column": split,
                   "leaks_found": any(x["groups_across_splits"] for x in leaks), "columns": leaks,
                   "open_url": links.dataset_link(f.path)})


def get_dataset_rows(dataset: str, label: str | None = None, mapping: str | None = None,
                     source: str | None = None, split: str | None = None, limit: int = DEFAULT_TOP) -> dict:
    import pandas as pd

    index, f = _resolve(dataset)
    p = index.compute(f.path)
    roles = p["roles"]
    limit = max(1, min(int(limit or DEFAULT_TOP), MAX_ROWS))
    if label is not None:
        if mapping is None:
            if len(roles[dcfg.ROLE_MAPPINGS]) != 1:
                raise ValueError("Say which mapping the label is in: " + (", ".join(roles[dcfg.ROLE_MAPPINGS]) or "none") + ".")
            mapping = roles[dcfg.ROLE_MAPPINGS][0]
        if mapping not in roles[dcfg.ROLE_MAPPINGS]:
            raise ValueError(f"'{f.name}' has no mapping '{mapping}'.")
    df = pd.read_csv(f.path, keep_default_na=False, na_values=[""], dtype=str)
    mask = pd.Series(True, index=df.index)
    for value, col, what in ((label, mapping, "label"), (source, roles[dcfg.ROLE_SOURCE], "source"),
                             (split, roles[dcfg.ROLE_SPLIT], "split")):
        if value is None:
            continue
        if not col:
            raise ValueError(f"This dataset has no {what} column.")
        mask &= df[col] == str(value)
    picked = df[mask]
    prov = _provenance(index, f, p)
    return _clean({"name": f.name, "file": prov, "warnings": _change_warning(prov), "matching": int(len(picked)), "shown": int(min(limit, len(picked))),
                   "rows": picked.head(limit).fillna("").to_dict(orient="records")})
