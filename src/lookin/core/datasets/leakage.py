"""Leakage across splits: rows that belong together sitting in two splits.

Crops cut from one image, frames of one sequence, views of one object: when
some of them are in the training split and others in the test split, the
test score measures memory as much as generalisation. A *group column* names
what rows belong together (an image id, a sequence id); a value of it found
in two or more splits is a leak.

Used by the dataset profile (profile.py, for the group columns of the
settings: an issue on the Datasets page and in find_dataset_issues) and by
the MCP tool check_split_leakage (any columns, on the spot).
"""
from __future__ import annotations

import pandas as pd

EXAMPLES = 5


def split_leakage(frame: pd.DataFrame, split_col: str, group_cols: list, examples: int = EXAMPLES) -> list:
    """One entry per group column: how many of its values span two splits
    or more, the rows they hold, the count per pair of splits, and a few
    examples (most rows first). Rows with an empty group value or split are
    left out: an empty value groups nothing."""
    out = []
    for col in group_cols:
        part = frame[[col, split_col]].dropna()
        part = part[(part[col].astype(str) != "") & (part[split_col].astype(str) != "")]
        counts = part.groupby([col, split_col]).size().unstack(fill_value=0)
        n_splits = (counts > 0).sum(axis=1)
        leaking = counts[n_splits >= 2]
        pairs: dict = {}
        splits = list(counts.columns)
        for i, a in enumerate(splits):
            for b in splits[i + 1:]:
                n = int(((leaking[a] > 0) & (leaking[b] > 0)).sum()) if len(leaking) else 0
                if n:
                    pairs[f"{a} & {b}"] = n
        top = leaking.assign(_rows=leaking.sum(axis=1)).sort_values("_rows", ascending=False).head(examples)
        out.append({
            "column": col,
            "groups": int(len(counts)),
            "groups_across_splits": int(len(leaking)),
            "rows_involved": int(leaking.to_numpy().sum()) if len(leaking) else 0,
            "by_split_pair": pairs,
            "examples": [{"value": str(value), "rows_by_split": {str(s): int(n) for s, n in row.items()
                                                                if s != "_rows" and n}}
                         for value, row in top.iterrows()],
        })
    return out
