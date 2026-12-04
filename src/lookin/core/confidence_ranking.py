"""Crops ranked by a score: "the cars the model is surest about", "the cars
an experiment calls trucks, most confident first", "the crops that score
highest for 'truck' whatever they were predicted as".

One function, rank_rows, behind the Confidence tab's "Ranked by score"
section, the confusion-matrix carousels (which open most confident first)
and the agent's get_examples / export_predictions -- so a ranking read in a
table, browsed in the carousel and exported to a CSV is the same ranking.
order_rows, beside it, is the Gallery's "Order" and the `sort` of the
agent's get_examples / make_mosaic.

What is ranked is either the confidence of the prediction (the predicted
class's score, `predicted_score` in AppState.merged) or one named class's own
score column, whichever class the crop was predicted as: the second is how
"the crops most like a truck" is asked, including the ones the model still
called something else.
"""
from __future__ import annotations

import pandas as pd

from lookin.core import dataset_filter as dsf

# Which rows -- keys, compared in code and taken by the MCP tools.
OUTCOME_ALL = "all"
OUTCOME_CORRECT = "correct"
OUTCOME_WRONG = "wrong"
OUTCOMES = (OUTCOME_ALL, OUTCOME_CORRECT, OUTCOME_WRONG)

# The column holding the value ranked on, added to the frame rank_rows returns.
RANK_COL = "rank_score"
RANK_POSITION_COL = "rank"


# Orders the Gallery, get_examples and make_mosaic put crops in. Keys,
# compared in code, taken by the MCP tools and stored in snapshots.
ORDER_DATASET = "dataset_order"
ORDER_MOST_CONFIDENT = "most_confident"
ORDER_LEAST_CONFIDENT = "least_confident"
ORDER_ERRORS_FIRST = "errors_first"
ORDERS = (ORDER_MOST_CONFIDENT, ORDER_LEAST_CONFIDENT, ORDER_ERRORS_FIRST, ORDER_DATASET)


def order_rows(rows: pd.DataFrame, order: str, score_col: str = "predicted_score") -> pd.DataFrame:
    """`rows` of an experiment's merged frame in `order`: the dataset's own
    order, highest `score_col` first, lowest first, or the errors first --
    most confident first -- then the right ones, most confident first too.
    The surest errors lead because they are the ones worth a look (a
    mislabel, or a real blind spot); a hesitant error is just hard. Rows
    without a score go last. Raises ValueError on an unknown order."""
    if order not in ORDERS:
        raise ValueError(f"sort must be one of {', '.join(ORDERS)}; got {order!r}.")
    if order == ORDER_DATASET or rows.empty:
        return rows
    if order == ORDER_ERRORS_FIRST:
        return rows.sort_values(["correct", score_col], ascending=[True, False], kind="stable",
                                na_position="last")
    return rows.sort_values(score_col, ascending=order == ORDER_LEAST_CONFIDENT, kind="stable",
                            na_position="last")


def predictable_labels(experiment) -> list:
    """The classes `experiment` can predict -- one per score column, in
    text order, each once. Not the dataset's labels: a model may have
    classes the dataset never uses, and the dataset classes the model
    cannot output."""
    labels = {str(lab) for lab in experiment.class_labels[: len(experiment.score_cols)]}
    return sorted(labels)


def score_column(experiment, label) -> str:
    """The score column of `label` in `experiment` (its first, when a label
    is mapped to two); ValueError when the experiment has none."""
    for col, lab in zip(experiment.score_cols, experiment.class_labels[: len(experiment.score_cols)]):
        if str(lab) == str(label):
            return col
    raise ValueError(f"The experiment has no score column for class {label!r}.")


def rank_rows(state, experiment_name: str, true_label=None, predicted_label=None,
              outcome: str = OUTCOME_ALL, where: str = "", score_of=None, ascending: bool = False,
              raw: bool = False) -> pd.DataFrame:
    """The experiment's merged rows matching every condition, ranked on
    their confidence (`score_of` None) or on the score of class `score_of`,
    highest first unless `ascending`. Adds RANK_COL (the value ranked on)
    and RANK_POSITION_COL (1 for the first). Labels compare as text: they
    come from the user's CSV. `where` is a query in the Filter tab's
    language (core/dataset_filter.py). `raw`: the scores as read, whatever
    decision rule is applied. Raises ValueError, in words for the user."""
    if state.dataset is None:
        raise ValueError("No dataset is loaded.")
    if experiment_name not in state.experiments:
        raise ValueError(f"No experiment {experiment_name!r} is loaded.")
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {', '.join(OUTCOMES)}; got {outcome!r}.")
    cols = state.dataset.columns
    experiment = state.experiments[experiment_name]
    frame = state.raw_merged(experiment_name) if raw else state.merged(experiment_name)
    mask = pd.Series(True, index=frame.index)
    if true_label is not None and str(true_label) != "":
        mask &= frame[cols.label_col].astype(str) == str(true_label)
    if predicted_label is not None and str(predicted_label) != "":
        mask &= frame["predicted_label"].astype(str) == str(predicted_label)
    if outcome == OUTCOME_CORRECT:
        mask &= frame["correct"].astype(bool)
    elif outcome == OUTCOME_WRONG:
        mask &= ~frame["correct"].astype(bool)
    if where:
        mask &= dsf.query_mask(frame, where).reindex(frame.index, fill_value=False)
    rows = frame[mask].copy()
    if score_of is not None and str(score_of) != "":
        rows[RANK_COL] = rows[score_column(experiment, score_of)].astype(float)
    else:
        rows[RANK_COL] = rows["predicted_score"].astype(float)
    rows = rows.sort_values(RANK_COL, ascending=ascending, kind="stable", na_position="last")
    rows[RANK_POSITION_COL] = range(1, len(rows) + 1)
    return rows


def export_frame(state, experiment_name: str, rows: pd.DataFrame, with_scores: bool = False,
                 metadata: bool = True) -> pd.DataFrame:
    """The columns a ranked (or any merged) list is exported with: rank,
    uuid, crop, true label, prediction, confidence, the ranked value,
    correct; then the dataset's metadata columns, and every class's score
    when `with_scores` (named by class label, `score:<label>`)."""
    cols = state.dataset.columns
    experiment = state.experiments[experiment_name]
    out = pd.DataFrame(index=rows.index)
    if RANK_POSITION_COL in rows:
        out[RANK_POSITION_COL] = rows[RANK_POSITION_COL]
    if cols.uuid_col and cols.uuid_col in rows:
        out[cols.uuid_col] = rows[cols.uuid_col]
    if cols.crop_col in rows:
        out[cols.crop_col] = rows[cols.crop_col]
    out["true_label"] = rows[cols.label_col]
    out["predicted_label"] = rows["predicted_label"]
    out["confidence"] = rows["predicted_score"]
    if RANK_COL in rows:
        out[RANK_COL] = rows[RANK_COL]
    out["correct"] = rows["correct"].astype(bool)
    if metadata:
        for c in state.dataset.metadata_columns():
            if c in rows and c not in out:
                out[c] = rows[c]
    if with_scores:
        for col, label in zip(experiment.score_cols, experiment.class_labels[: len(experiment.score_cols)]):
            name = f"score:{label}"
            if name not in out and col in rows:
                out[name] = rows[col]
    return out.reset_index(drop=True)
