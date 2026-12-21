"""The MCP endpoint: Lookin, drivable by an AI agent.

`lookin web` serves it at /mcp, on the same host and port as the interface,
so whatever can reach the interface can reach it -- an agent such as
OpenCode is pointed at http://<host>:<port>/mcp as a "remote" MCP server.

An agent can do what a person does in the interface: read every number,
build and organise workspaces, add experiments and MLflow runs, save views,
record review decisions, export a dataset for training, and have charts,
mosaics of crops and reports made. The work is done in core/ --
agent_tools.py (reading), agent_actions.py (changing), agent_outputs.py
(pictures and files); this module only describes those functions to the
model and puts them on the HTTP route. The descriptions are written for a
model that has never seen Lookin: they are the only documentation it gets.

Transport: MCP's Streamable HTTP, stateless and answering in plain JSON.
Every tool is a single request and a single answer, so there is no session
to keep and no event stream to hold open. A chart or a mosaic comes back as
an image beside its JSON.

Host-header checking is off. The SDK turns it on for a server bound to
localhost and would then refuse every request that arrives through a port
forward or a gateway under another name -- which is exactly how this server
is reached. The endpoint exposes nothing the interface on the same port
does not, and refuses cross-site requests the way the interface does (see
web/server.py). `lookin web --mcp-read-only` serves the reading tools only;
`--no-mcp` turns the endpoint off.
"""
from __future__ import annotations

import json
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from lookin import __version__
from lookin.core import agent_actions as actions
from lookin.core import agent_outputs as outputs
from lookin.core import agent_tools
from lookin.core.datasets import agent as dataset_tools

MCP_PATH = "/mcp"

INSTRUCTIONS = """\
Lookin is a visual explorer for image classification results. Its data is organised in workspaces:
one workspace = one labelled dataset (a CSV with one row per image crop: an id, the crop's path, a
label, metadata columns) plus the experiments (model runs, each a results CSV of class scores)
evaluated on it. Workspaces sit in named groups on Lookin's Home page.

Typical reading: list_workspaces, then get_metrics on a workspace to compare its experiments, then
drill down with get_per_class, get_confusions, get_slices, get_calibration, compare_experiments
(two experiments), compare_several_experiments (up to 8: what they share, where they part),
get_examples or find_cleaning_candidates. plot_chart and make_mosaic return pictures; generate_report
writes a whole report. Typical building: create_workspace (with its dataset), then add_experiment
(a local results CSV) or search_mlflow_runs + add_mlflow_run; add_run_selection adds a selection of runs
the user saved (list_run_selections).

Decision rule: tune_decision_rule finds one bias per class to add to an experiment's log-scores
before the argmax (favouring rare classes while every crop keeps exactly one class), fitted on the
dataset's validation rows and scored on the evaluated ones; apply_decision_rule makes the workspace read
the experiment that way everywhere, revert_decision_rule undoes it. With `support`, the biases go on
scores recomputed from the embeddings and a labelled support set (k nearest neighbours, the network
mixed with them, nearest class mean or k-means sub-centre) instead of the network's own. While one is
applied, every answer about that experiment says so in its warnings.

Scope (an object-detection evaluation tool) reads one prediction file per image; check_scope_export and
export_to_scope write an experiment's decisions back into such files, boxes untouched, so Scope reads them.

apply_decision_method fits one method to several experiments at once (each on its own rows) and can make the
workspace fit it to every experiment as it loads; get_metrics(decision_rules='both') shows every experiment
with and without its rule. evaluate answers "what if" -- other biases, a subset of crops, reviewed labels --
without changing the workspace.

Is a difference real? get_metric_uncertainty gives bootstrap intervals and says where the noise comes from
(classes, crops, a column, repeated runs); compare_experiments gives the paired interval of a change and a
verdict. For anything Lookin does not compute, export_predictions writes every crop with its scores as a CSV
(export_embeddings the embeddings). Long lists page with offset / next_offset.

Notes: list_notes, read_note and write_note reach every workspace's notes and the library pages common to
all of them, without opening a workspace.

Datasets on their own: the CSVs of the team's shared dataset folders, whether or not a workspace uses
them. list_datasets, then get_dataset (file, the MLflow run it came from, derivatives) and
get_dataset_stats (sources, splits, checks, and per mapping -- a label column; a dataset can have
several -- class balance); compare_datasets puts two side by side.

Experiment groups: several experiments of a workspace (typically the checkpoints of one training run) can
be put in a named group. A group only changes how charts are drawn -- its members share one color and
one legend entry, the group's name -- never a number: every tool still reports each experiment under
its own name. get_workspace lists the groups; whether charts draw them is the workspace's
"experiment_groups_shown" switch (show_experiment_groups), and plot_chart can override it per chart.

Metrics are only comparable within one workspace: two workspaces usually have different datasets.
Embeddings are the exception: one model run on several datasets (experiments of different workspaces
whose prototypes are identical) can be compared in one embedding space -- compare_embedding_spaces,
find_neighbours_across, plot_embedding_comparison; set_embedding_comparison saves which ones a
workspace compares. Two different models are always refused.
Every answer carries a "warnings" list -- report those to the user along with the numbers -- and an
"open_url" that opens the same thing in Lookin's interface; give it to the user. Crops carry their own
open_url. Files are written on the machine running Lookin; a "url" next to a path downloads it.
Class labels, column names and ids are case-sensitive and used exactly as Lookin returns them.
"""

WorkspaceId = Annotated[str, Field(description="Workspace id (e.g. 'lkw-3kq9xd') or exact workspace name.")]
ExperimentName = Annotated[str, Field(description=(
    "Experiment name, as listed by get_workspace or get_metrics -- or the MLflow run id it comes from, or a "
    "prefix of its name, when either names exactly one experiment."))]
# For the tools that change an experiment (remove, rename, recolour, regroup, revert): the exact name
# only -- a run id or a prefix is resolved by the reading tools, never guessed for a change.
ExactExperimentName = Annotated[str, Field(description=(
    "The experiment's exact name, as listed by get_workspace or get_metrics."))]
Experiments = Annotated[list[str] | None, Field(
    description="Experiment names to include. Omit for every experiment of the workspace.")]
Top = Annotated[int, Field(description="Maximum number of rows to return.", ge=1, le=agent_tools.MAX_TOP)]
Where = Annotated[str, Field(description=(
    "Optional condition on the dataset's columns, written like a pandas query: "
    "\"width >= 32 and site in ['north', 'west']\", \"`object size`.between(0.2, 0.8)\", "
    "\"crop.str.contains('cam2/')\". Backticks around a column name with spaces."))]
SaveTo = Annotated[str, Field(description=(
    "Optional path (a file or a folder) on the machine running Lookin to also write the PNG to. "
    "Omit to only receive the image."))]
Dest = Annotated[str, Field(description=(
    "Optional path (a file or a folder) on the machine running Lookin. Omit to write into Lookin's "
    "exports folder, which the answer's url downloads from."))]
Confirm = Annotated[str, Field(description="The same id again, to confirm the deletion.")]
Offset = Annotated[int, Field(description=(
    "Skip this many rows first, to page through a long list: pass the previous answer's next_offset."), ge=0)]
OneOrMany = Annotated[str, Field(description=(
    "One experiment. Leave empty and use `experiments` to get several in one answer."))]
DecisionRules = Annotated[str, Field(description=(
    "How an experiment with a decision rule applied is read: 'applied' (as every tab reads it), 'plain' (its "
    "scores as in its results CSV, plain argmax) or 'both' (one row each). No effect on an experiment without "
    "a rule."))]

# Set by build_server(read_only=True): the picture tools then refuse save_to.
_read_only = False


def _call(tool, *args, **kwargs):
    """Call a tool function; its failures become a message the model reads.

    The tool functions raise ValueError (and MlflowError) for every failure
    they expect -- an unknown workspace, an experiment that is not
    downloaded -- with a message meant to be read. The SDK only passes a
    message on to the model for a ToolError: anything else counts as a crash
    and the model sees "Error executing tool <name>" and nothing more, which
    leaves it unable to correct the call.
    """
    from mcp.server.mcpserver.exceptions import ToolError

    from lookin.core.mlflow_client import MlflowError

    from lookin.core.file_cache import borrowing

    try:
        # An agent reads through the file cache without filling it: the
        # files kept are those of the people using the interface.
        with borrowing():
            return tool(*args, **kwargs)
    except (ValueError, KeyError, MlflowError, OSError) as ex:
        raise ToolError(str(ex)) from ex


def _json(result) -> str:
    """Compact, because left to itself the SDK indents a returned dict,
    which roughly doubles what a model with a small context has to read."""
    return json.dumps(result, separators=(",", ":"), ensure_ascii=False)


def _run(tool, *args, **kwargs) -> str:
    return _json(_call(tool, *args, **kwargs))


def _run_picture(tool, *args, **kwargs) -> list:
    from mcp.server.mcpserver import Image

    answer, png = _call(tool, *args, **kwargs)
    return [_json(answer), Image(data=png, format="png")]


def _refuse(message: str):
    raise ValueError(message)


def _no_save_in_read_only(save_to: str) -> None:
    if save_to and _read_only:
        from mcp.server.mcpserver.exceptions import ToolError
        raise ToolError("This Lookin serves its MCP endpoint read-only: nothing can be written, save_to included.")


# ---- reading ---------------------------------------------------------------

def list_workspaces() -> str:
    """List every workspace in Lookin's library: id, name, group, tags, dataset, the names of its
    experiments, whether their files are downloaded, and the link that opens it. Start here."""
    return _run(agent_tools.list_workspaces)


def get_workspace(workspace_id: WorkspaceId) -> str:
    """Describe one workspace without computing anything: its dataset (path, columns, split, row
    filter, dataset filter, review version), its experiments (with their MLflow run when they come from
    one, whether they are downloaded, and `trainhub`: where TrainHub -- the tool that launches the
    trainings and inferences -- shows that run, with links), and its saved snapshots with their links."""
    return _run(agent_tools.get_workspace, workspace_id)


def get_dataset_summary(workspace_id: WorkspaceId) -> str:
    """What a workspace's dataset holds: row count (before and after its filter), its columns grouped
    by kind (numeric, categorical, binary), and its classes with their counts, largest first."""
    return _run(agent_tools.get_dataset_summary, workspace_id)


def get_column_stats(
    workspace_id: WorkspaceId,
    column: Annotated[str, Field(description="A column of the dataset, as get_dataset_summary lists it.")],
    top: Top = agent_tools.DEFAULT_TOP,
) -> str:
    """One dataset column: for a numeric one its range, mean, quantiles and a 20-bin histogram; for
    a categorical one its most frequent values with their counts; missing values in both."""
    return _run(agent_tools.get_column_stats, workspace_id, column, top)


def get_metrics(workspace_id: WorkspaceId, experiments: Experiments = None,
                decision_rules: DecisionRules = "applied") -> str:
    """Summary metrics of each experiment of a workspace, one row per experiment: accuracy,
    balanced accuracy, macro and weighted F1, MCC, Cohen's kappa, ROC AUC, average precision and
    F1-max (each macro and weighted), log loss, Brier score, ECE and MCE. F1-max is the best F1 a
    per-class threshold on that class's own score could reach (one-vs-rest), whereas F1 is measured
    on the argmax prediction. Use it to find the best experiment. Each row also carries crop_set,
    "<crops>:<hash>" of the crops it is scored on: two experiments with the same crop_set -- in this
    workspace or another -- are scored on exactly the same crops, so comparing their numbers is fair.
    The first call on a workspace loads its CSVs and can take a while."""
    return _run(agent_tools.get_metrics, workspace_id, experiments, decision_rules)


def get_per_class(
    workspace_id: WorkspaceId,
    experiment: OneOrMany = "",
    experiments: Experiments = None,
    sort_by: Annotated[str, Field(description="Column to sort by: one of " + ", ".join(
        agent_tools.PER_CLASS_COLUMNS) + ".")] = "f1",
    ascending: Annotated[bool, Field(
        description="True puts the lowest values first (the worst classes, when sorting by a score).")] = True,
    top: Top = agent_tools.DEFAULT_TOP,
) -> str:
    """Per-class metrics of one experiment: precision, recall, specificity, F1, support, ROC AUC,
    average precision and F1-max for each class. Precision, recall and F1 are those of the argmax
    prediction; ROC AUC, average precision and F1-max rank the rows by the class's own score column
    alone (one-vs-rest), F1-max being the highest F1 over every threshold on that score -- the top of
    the class's precision-recall curve. By default the classes with the lowest F1 come first.
    With `experiments` (or no experiment at all), every one of them in one answer, under "results"."""
    return _run(agent_tools.for_experiments, agent_tools.get_per_class, workspace_id, experiment, experiments,
                sort_by=sort_by, ascending=ascending, top=top)


def get_confusions(workspace_id: WorkspaceId, experiment: OneOrMany = "", experiments: Experiments = None,
                   top: Top = agent_tools.DEFAULT_TOP) -> str:
    """The most frequent mistakes of one experiment: (true label -> predicted label) pairs with
    their count and the share of the true class they represent, most frequent first. This is the
    confusion matrix without its diagonal, reduced to its largest cells. With `experiments` (or no
    experiment at all), every one of them in one answer, under "results"."""
    return _run(agent_tools.for_experiments, agent_tools.get_confusions, workspace_id, experiment, experiments,
                top=top)


def compare_experiments(
    workspace_id: WorkspaceId,
    baseline: Annotated[str, Field(description="Name of the reference experiment.")],
    candidate: Annotated[str, Field(description=(
        "Name of the experiment compared against the baseline. Leave empty and use `candidates` for several."))] = "",
    top: Top = agent_tools.DEFAULT_TOP,
    offset: Offset = 0,
    where: Where = "",
    significance: Annotated[bool, Field(description=(
        "Also resample the common crops (paired bootstrap) for an interval on the change of every metric."))] = True,
    resamples: Annotated[int, Field(description="Bootstrap resamples.", ge=20, le=5000)] = 200,
    cluster_column: Annotated[str, Field(description=(
        "Optional dataset column whose rows are not independent (an image, a sequence, a site): resample whole "
        "groups of it, which widens the intervals honestly."))] = "",
    candidates: Annotated[list[str] | None, Field(description=(
        "Several experiments to compare with the baseline at once (up to 7): every one is scored on the same "
        "resampled crops, so their intervals can be compared with each other -- separate calls cannot. Returns, "
        "per candidate and metric, the change with its 95% interval and p_not_positive, the share of resamples "
        "where each experiment (baseline included) has the best macro F1, and the noise floor once. Takes "
        "where, resamples and cluster_column; the per-class and crop details need one candidate."))] = None,
    sort: Annotated[str, Field(description=(
        "Order of per_class_change: churn (fixes + regressions, default: a class with 50 fixed and 50 broken "
        "has net 0 but changed most), net (|fixes - regressions|), regressions or fixes."))] = "churn",
) -> str:
    """Compare two experiments of the same workspace crop by crop, on their common crops, and say whether the
    difference is real. Returns: both accuracies with 95% Wilson intervals; accuracy_delta with the fixes
    (baseline wrong, candidate right), regressions (the reverse), the exact McNemar p-value and a paired
    bootstrap interval; deltas of macro F1, weighted F1, balanced accuracy and MCC, each with its paired
    bootstrap interval and p_not_positive (share of resamples where the candidate is not better), and of
    macro AP (point value); per_class_change (fixes, regressions, net, churn, McNemar p, AP change);
    moved_pairs (true class, baseline's prediction -> candidate's, count) and moved_cells (crops moved into and
    out of each confusion cell -- a cell gaining 12 and losing 12 reads 0 in a plain difference);
    noise_floor (the spread of each metric across the runs of an experiment group holding either one, when
    such repeated runs exist); and a verdict: within_sampling_noise, resolved_sampling_only,
    below_noise_floor or resolved (verdict_means explains it). `where` restricts to a subset of crops."""
    if candidates:
        return _run(agent_tools.compare_candidates, workspace_id, baseline, candidates=list(candidates), where=where,
                    resamples=resamples, cluster_column=cluster_column)
    if not candidate:
        return _run(_refuse, "Give a candidate, or several with `candidates`.")
    return _run(agent_tools.compare_experiments_detailed, workspace_id, baseline, candidate, top, offset, where,
                significance, resamples, cluster_column, sort)


def compare_several_experiments(
    workspace_id: WorkspaceId,
    experiments: Annotated[list[str] | None, Field(description=(
        "2 to 8 experiment names, in the order the patterns are written. Omit for the workspace's first 8."))] = None,
    crops: Annotated[str, Field(description=(
        "Optional: also list the crops of one group -- all_right, mixed, all_wrong_same (every experiment wrong "
        "and all predicting the same class: the likeliest labelling errors), all_wrong_split -- or of one "
        "pattern such as '101' (one character per experiment, 1 = right). Most confident first."))] = "",
    top: Top = agent_tools.DEFAULT_TOP,
    offset: Offset = 0,
    baseline: Annotated[str, Field(description=(
        "Optional: one of the experiments to measure the others against, all on the same resampled crops "
        "(as compare_experiments with candidates): adds against_baseline."))] = "",
    resamples: Annotated[int, Field(description="With baseline: bootstrap resamples.", ge=20, le=5000)] = 200,
) -> str:
    """Compare 2 to 8 experiments of a workspace crop by crop, on the crops they all cover: what they have in
    common and where they part. Returns the four groups (right in all; right in some; wrong in all, same
    class; wrong in all, different classes), per experiment its accuracy and the crops only it gets right
    (what it brings) and only it gets wrong (what it costs), the share at least one gets right (the ceiling
    of a perfect pick among them) beside the plurality vote, the most frequent patterns (one character per
    experiment, 1 = right: an UpSet plot as data), the shared errors of every pair, and the classes they all
    get wrong most often. For two experiments, compare_experiments says more (intervals, a verdict)."""
    return _run(agent_tools.compare_several_experiments, workspace_id, experiments=experiments, crops=crops,
                top=top, offset=offset, baseline=baseline, resamples=resamples)


def get_slices(
    workspace_id: WorkspaceId,
    column: Annotated[str, Field(description="Dataset column to slice by (a sensor, a site, a crop size...).")],
    experiments: Experiments = None,
    metric: Annotated[str, Field(description="One of " + ", ".join(agent_tools.SLICE_METRICS) + ". "
                                 "The per-class ones (" + ", ".join(agent_tools.CLASS_SLICE_METRICS)
                                 + ") need class_label.")] = "accuracy",
    class_label: Annotated[str | None, Field(description="The class a per-class metric is about.")] = None,
    binning: Annotated[str, Field(description="auto (numeric columns with many values in quantile bins, "
                                  "the rest one slice per value), values or quantile.")] = "auto",
    bins: Annotated[int, Field(description="Number of quantile bins.", ge=2, le=50)] = 10,
    min_rows: Annotated[int, Field(description="Slices with fewer rows are flagged 'small' and never ranked "
                                   "first.", ge=0)] = 30,
    sort: Annotated[str, Field(description="worst (worst metric first), value (column order) or size.")] = "worst",
    top: Top = agent_tools.DEFAULT_TOP,
    offset: Offset = 0,
) -> str:
    """Score every experiment again on each slice of a dataset column: "94% overall, except 61% on
    this sensor". Each slice has its row count, number of classes and, for accuracy, a 95% Wilson
    interval -- a low number on a handful of rows is noise, say so when reporting it."""
    return _run(agent_tools.get_slices, workspace_id, column, experiments, metric, class_label, binning, bins,
                min_rows, sort, top, offset)


def get_calibration(
    workspace_id: WorkspaceId,
    experiments: Experiments = None,
    target_accuracy: Annotated[float | None, Field(description=(
        "Optional: also find the most permissive confidence threshold whose accepted predictions reach "
        "this accuracy (e.g. 0.99), and the share of crops it keeps."), ge=0, le=1)] = None,
    threshold: Annotated[float | None, Field(description=(
        "Optional: what accepting only predictions above this confidence keeps, and at what accuracy."),
        ge=0, le=1)] = None,
    fit_temperature: Annotated[bool, Field(description=(
        "Also fit temperature scaling and report log loss and ECE before and after (slower)."))] = False,
) -> str:
    """Whether a model's confidence can be believed and what refusing to answer buys: ECE, MCE, the
    confidence gap (mean confidence minus accuracy; positive is over-confident), AURC and excess AURC
    (area under the risk-coverage curve, and what it costs above a perfect ranking of the errors)."""
    return _run(agent_tools.get_calibration, workspace_id, experiments, target_accuracy, threshold,
                fit_temperature)


Objective = Annotated[str, Field(description=(
    "What the biases maximise: macro_f1 (every counted class once), weighted_f1 (every counted class by "
    "its number of rows) or balanced_accuracy (mean recall of every class)."))]
Classes = Annotated[list[str] | None, Field(description=(
    "macro_f1 and weighted_f1 only: the classes whose F1 counts in the objective. Omit for every class. "
    "A class left out may lose much of its F1 -- leave it out only when it does not matter."))]
Locked = Annotated[list[str] | None, Field(description="Classes whose bias stays 0.")]
OutOfDecision = Annotated[list[str] | None, Field(description=(
    "Background classes ('nothing here', false alarm) put out of the decision: never predicted, the rule "
    "decides among the other classes, and rows labelled with them are left out of the tuning and the numbers. "
    "Omit for none."))]
MaxAbsBias = Annotated[float | None, Field(description="No bias goes past this, either way. Omit for no bound.",
                                           gt=0)]
TuneOn = Annotated[str, Field(description=(
    "'val' (default): the validation rows of the dataset CSV -- the rows where split_column equals "
    "split_value, which the other tools never use; the experiment's results CSV must hold predictions for "
    "them. 'test': the evaluated rows themselves, which makes every number after it optimistic; only to "
    "explore, and say so to the user."))]
SplitColumn = Annotated[str, Field(description=(
    "tune_on='val': the dataset column naming the split. Omit for the column the workspace filters its "
    "rows on (usually 'split')."))]
SplitValue = Annotated[str, Field(description="tune_on='val': the value of the validation rows.")]
Support = Annotated[dict | None, Field(description=(
    "Optional: score the experiment from a labelled support set instead of the network's own scores, then put "
    "the biases on those scores. Reads the experiment's embeddings sidecar (every evaluated and tuning row "
    "needs an embedding, and so do the support rows). An object: method -- 'knn' (the k most similar support "
    "rows vote, weight exp((cos_j - cos_1)/tau)), 'knn_model' (alpha * the network's probabilities + "
    "(1 - alpha) * the knn vote), 'class_mean' (softmax of the cosine with each class's support mean / tau) or "
    "'subcenters' (the same with the closest of `centers` k-means centres per class); split_column (default: "
    "the workspace's split column) and split_values (default ['train']): the dataset rows used as support; k "
    "(1-100, default 10), tau (default 0.05), alpha (0-1, default 0.5), balanced (knn votes divided by each "
    "class's support size, default false), centers (1-16, default 3). The support may not share a row with "
    "the evaluated rows; a tuning row that is also a support row is scored without itself (leave-one-out). "
    "Pass back the 'support' object tune_decision_rule returned. Omit for the network's own scores."))]
TuneSupport = Annotated[bool, Field(description=(
    "With support: first pick k, tau, balanced and alpha (the temperature alone for class_mean / subcenters) "
    "by grid search maximising the objective of the plain argmax on the tuning rows. false: use support's "
    "values as given."))]
FitBiases = Annotated[bool, Field(description=(
    "With support: also fit per-class biases on top of its scores (default). false: the support rule's plain "
    "argmax, every bias 0. Without support, biases are always fitted."))]


def tune_decision_rule(
    workspace_id: WorkspaceId,
    experiment: ExperimentName,
    objective: Objective = "macro_f1",
    classes: Classes = None,
    locked: Locked = None,
    max_abs_bias: MaxAbsBias = None,
    tune_on: TuneOn = "val",
    split_column: SplitColumn = "",
    split_value: SplitValue = "val",
    top: Top = agent_tools.DEFAULT_TOP,
    support: Support = None,
    tune_support: TuneSupport = True,
    fit_biases: FitBiases = True,
    compare_support_rules: Annotated[bool, Field(description=(
        "With support: also tune every support rule (knn, knn_model, class_mean, subcenters) on the same support "
        "and score each one's plain argmax on the evaluated rows, beside the network's own scores -- the class "
        "mean is the baseline a knn has to beat. Slower."))] = False,
    check_support: Annotated[bool, Field(description=(
        "With support: also report how close the support, tuning and evaluated rows sit to their class's "
        "support mean (each row left out of it). Training rows much tighter than the evaluated rows were pulled "
        "onto their class centres and make a poor support; a warning says so."))] = False,
    out_of_decision: OutOfDecision = None,
) -> str:
    """Find one bias per class that, added to the experiment's log-scores before the argmax
    (prediction = argmax_c(log p_c + b_c)), maximises an objective -- the deployable way to favour rare
    classes, since every crop still gets exactly one class (unlike a separate threshold per class). The
    biases are fitted on the tuning rows, then scored on the evaluated rows (those every other tool uses):
    accuracy, balanced accuracy, macro/weighted F1, MCC and kappa with every bias at 0 (plain argmax) and
    with the biases, per-class F1 changes, and the one-vs-rest F1-max and AP as a ceiling no such rule
    reaches. With tune_on='test', also cross_fit: the objective fitted on half the rows and scored on
    the other half, which measures the optimism. Biases are defined up to a common constant: one class
    (reference_class) stays 0. With support, the scores are those of a support-based rule (k nearest
    neighbours, ...) computed from the embeddings: 'plain_argmax' in 'evaluated' is still the network's own,
    'with_biases' the support rule plus its biases, and the answer gives the 'support' settings to pass to
    apply_decision_rule. With out_of_decision (background classes), the rule decides among the other classes
    only, and rows labelled background are left out of the tuning and of every number. Changes nothing;
    apply_decision_rule makes the workspace use them."""
    return _run(agent_tools.tune_decision_rule, workspace_id, experiment, objective, classes, locked,
                max_abs_bias, tune_on, split_column, split_value, top, support, tune_support, fit_biases,
                compare_support_rules, check_support, out_of_decision)


def get_confidence(workspace_id: WorkspaceId, experiment: OneOrMany = "", experiments: Experiments = None) -> str:
    """Margin (top score minus second score) and normalised entropy of one experiment's predictions,
    for the right and the wrong ones apart: does the model hesitate where it errs? With `experiments`
    (or no experiment at all), every one of them in one answer, under "results"."""
    return _run(agent_tools.for_experiments, agent_tools.get_confidence, workspace_id, experiment, experiments)


def get_examples(
    workspace_id: WorkspaceId,
    experiment: Annotated[str, Field(description=(
        "Experiment whose predictions to show. Empty for dataset rows only."))] = "",
    true_label: Annotated[str | None, Field(description="Only crops with this ground-truth label.")] = None,
    predicted_label: Annotated[str | None, Field(description="Only crops predicted as this label.")] = None,
    errors_only: Annotated[bool, Field(description="Only misclassified crops (needs an experiment).")] = True,
    where: Where = "",
    sort: Annotated[str, Field(description=(
        "most_confident, least_confident, errors_first (the misclassified crops first, most confident first, "
        "then the right ones -- for when errors_only is False) or dataset_order. Ranks on score_of's score "
        "when given, else the confidence."))] = "most_confident",
    limit: Top = agent_tools.DEFAULT_TOP,
    offset: Offset = 0,
    score_of: Annotated[str | None, Field(description=(
        "Rank by this class's own score instead of the confidence (the predicted class's score): e.g. the crops "
        "that look most like 'truck', whatever they were predicted as. Needs an experiment."))] = None,
) -> str:
    """Individual crops: uuid, label, prediction, confidence, crop path, a few metadata columns and a
    link that opens the crop in Lookin. By default an experiment's errors, most confident first -- a
    confident error is often a labelling mistake. Combine true_label and predicted_label to look inside
    one cell of the confusion matrix; set errors_only=False for every crop (e.g. the most confident cars:
    true_label='car', predicted_label='car'). Page on with next_offset; export_predictions writes them all."""
    return _run(agent_tools.get_examples, workspace_id, experiment, true_label, predicted_label, errors_only,
                where, sort, limit, offset, score_of)


def find_cleaning_candidates(
    workspace_id: WorkspaceId,
    source: Annotated[str, Field(description=(
        "confident_errors (wrong and confident), margin (scores prefer another class than the label by "
        "at least min_margin), all_errors (every error, most confident first) or consensus (several "
        "experiments agree on the same other class)."))] = "confident_errors",
    experiment: Annotated[str, Field(description="The experiment to read (every source but consensus).")] = "",
    limit: Top = agent_tools.DEFAULT_TOP,
    min_margin: Annotated[float, Field(description="For source=margin.")] = 0.0,
    min_agreeing: Annotated[int, Field(description="For source=consensus: experiments that must agree.",
                                       ge=2)] = 2,
    class_label: Annotated[str | None, Field(description="Only candidates of this class.")] = None,
    match: Annotated[str, Field(description="label (the crop is annotated class_label) or suggestion "
                                "(the evidence suggests class_label).")] = "label",
    offset: Offset = 0,
) -> str:
    """Crops whose annotation deserves a second look, most suspicious first, each with what the
    evidence suggests instead -- the Cleaning tab's search. Decide on them with
    record_review_decisions."""
    return _run(agent_tools.find_cleaning_candidates, workspace_id, source, experiment, limit, min_margin,
                min_agreeing, class_label, match, offset)


def find_similar(
    workspace_id: WorkspaceId,
    experiment: Annotated[str, Field(description="An experiment with embeddings.")],
    uuid: Annotated[str, Field(description="The crop to search from.")],
    k: Top = agent_tools.DEFAULT_TOP,
) -> str:
    """The crops nearest to one crop in an experiment's embedding space (cosine similarity), and how
    many share its label. A crop whose neighbours are mostly another class is mislabelled or genuinely
    ambiguous."""
    return _run(agent_tools.find_similar, workspace_id, experiment, uuid, k)


def get_review(
    workspace_id: WorkspaceId,
    version: Annotated[str, Field(description="A review version. Empty for the active one.")] = "",
) -> str:
    """The review of a workspace's dataset: its versions (parent, frozen or not, how many decisions of
    its own), the active one, and for one version its counts by status and reason and its batches."""
    return _run(agent_tools.get_review, workspace_id, version)


def get_snapshot(snapshot_id: Annotated[str, Field(description="A snapshot id (e.g. 'lk-7f3a2b').")]) -> str:
    """One saved view of a workspace: name, description, the view state it restores (tab, filters and
    settings of each tab) and the link that opens it."""
    return _run(agent_tools.get_snapshot, snapshot_id)


def search_mlflow_runs(
    filter: Annotated[str, Field(description=(
        "MLflow search filter, e.g. \"metrics.val_acc > 0.9 and params.backbone = 'vit'\". "
        "Empty for every run."))] = "",
    experiment_names: Annotated[list[str] | None, Field(description=(
        "MLflow experiment names to search. Omit for the experiments shown on Lookin's Home page."))] = None,
    server: Annotated[str | None, Field(description=(
        "Tracking URI of one MLflow server. Omit for every server configured in Lookin."))] = None,
    max_results: Annotated[int, Field(description="Maximum number of runs to return.", ge=1,
                                      le=agent_tools.MAX_RUNS)] = agent_tools.DEFAULT_MAX_RUNS,
) -> str:
    """Search training runs on the MLflow servers configured in Lookin, most recent first: run id
    and name, experiment, status, start time, params, metrics, the Lookin workspaces each run is
    already part of, and where TrainHub shows it (`trainhub`, when a TrainHub is configured)."""
    return _run(agent_tools.search_mlflow_runs, filter, experiment_names, server, max_results)


def get_mlflow_run_links(
    run_ids: Annotated[list[str], Field(description="MLflow run ids, e.g. from TrainHub or search_mlflow_runs.")],
) -> str:
    """For each MLflow run id: the Lookin workspaces made from it (id, name, group, experiment name,
    open_url), where TrainHub -- the tool that launches and monitors the trainings and inferences --
    shows it (a run it launched, a run directory of its checkpoints, an inference made with a checkpoint;
    each with a link), and the link that offers to put the run in a new workspace. The MLflow run id is
    the only link between the two tools: no tag is needed."""
    return _run(agent_tools.get_mlflow_run_links, run_ids)


def get_run_config(
    run_ids: Annotated[list[str], Field(description="MLflow run ids (one or several).")],
    server: Annotated[str | None, Field(description="Tracking URI; omit when one server is configured.")] = None,
    params_matching: Annotated[list[str] | None, Field(description=(
        "Return the params whose name contains one of these (case ignored). Omit for the params about data: "
        "csv, dataset, data, label, split, class."))] = None,
    checkpoints: Annotated[bool, Field(description=(
        "Also look for checkpoint files among the run's artifacts (.ckpt, .pt, .pth, .safetensors, .onnx) -- a "
        "walk of its artifact tree, slower on large runs."))] = True,
) -> str:
    """What one or several MLflow runs were trained or evaluated on, from MLflow itself (the authority, not a
    config file on disk): the dataset CSV the run recorded (in the param the Home page reads it from) and, when
    that file is in the shared dataset folders, its content hash and rows; the params about data and labels;
    the results CSVs and .npz it logged; its checkpoint artifacts and has_checkpoint; where TrainHub shows it.
    With several runs, runs_by_dataset groups the runs that used the same dataset file -- "do these two runs
    have the same test data?"."""
    return _run(agent_tools.get_run_config, run_ids, server=server, params_matching=params_matching,
                checkpoints=checkpoints)


def list_mlflow_run_files(
    run_id: Annotated[str, Field(description="An MLflow run id.")],
    server: Annotated[str | None, Field(description="Tracking URI; omit when one server is configured.")] = None,
) -> str:
    """The results CSVs one MLflow run logged, and the embeddings / prototypes .npz beside them --
    what add_mlflow_run can add."""
    return _run(agent_tools.list_mlflow_run_files, run_id, server)


class ComparedExperiment(BaseModel):
    workspace: str = Field(description="Workspace id or exact name the experiment belongs to.")
    experiment: str = Field(description="Experiment name in that workspace (it must have embeddings and prototypes).")


Members = Annotated[list[ComparedExperiment] | None, Field(description=(
    "The experiments to compare, possibly from different workspaces -- the same model run on different "
    "datasets. The first is the reference unless `reference` says otherwise. Omit to use the comparison "
    "saved in the workspace (see set_embedding_comparison)."))]
Reference = Annotated[int | None, Field(description=(
    "Index in `members` of the reference every other member is measured against (and projected onto, "
    "with mode=reference). Omit for the saved one, or the first."), ge=0)]


def _members(members) -> list | None:
    return [m.model_dump() if isinstance(m, BaseModel) else dict(m) for m in members] if members else None


def compare_embedding_spaces(
    workspace_id: WorkspaceId,
    members: Members = None,
    reference: Reference = None,
    sort: Annotated[str, Field(description=(
        "Order of the per-class rows, worst first: coverage, agreement, centroid, accuracy_drop or "
        "support."))] = "coverage",
    top: Top = agent_tools.DEFAULT_TOP,
    pairwise: Annotated[bool, Field(description=(
        "Also measure every pair of members (domain AUC and coverage matrices, on 1,000 crops each): with "
        "many datasets, which resemble which. Slower: n(n-1)/2 classifiers."))] = False,
    probe: Annotated[bool, Field(description=(
        "Also train a linear probe on each member's own crops (probe_accuracy: how separable its classes "
        "are in this dataset). A few seconds per member."))] = False,
) -> str:
    """Compare one model's embedding space across several datasets (experiments of possibly different
    workspaces). First checks the members come from the same model -- their imported prototypes must be
    identical -- and refuses otherwise (compared=false, refused=why). Then, for every member against the
    reference: domain_auc (cross-validated AUC of a linear classifier telling the two datasets apart from
    the embeddings; 0.5 = indistinguishable, 1 = always told apart), coverage (share of the member's crops
    with a reference crop as close as reference crops usually are to each other), the median similarity to
    the nearest reference crop, label_agreement (share of crops whose 10 nearest reference crops mostly
    carry the same label; compare with the same measure inside the reference -- a gap suggests the two
    datasets were labelled differently), per class (centroid similarity, similarity to the model's
    prototype, accuracy in each dataset, coverage, agreement), and the crops outside the reference and
    the label disagreements, each with a link. Measured on samples of a few thousand crops."""
    return _run(agent_tools.compare_embedding_spaces, workspace_id, _members(members), reference, sort, top,
                pairwise, probe)


def list_saved_views(
    workspace_id: WorkspaceId,
    tab: Annotated[str, Field(description="embeddings or embcompare; empty for both.")] = "",
) -> str:
    """The views saved in a workspace's Embeddings and Compare embeddings tabs: computed projections (and
    comparisons, with their measures) kept so that they reopen at once. Each with its settings, when it
    was computed, whether its data changed since (out_of_date) and whether it keeps positions only (a
    UMAP or t-SNE view: showing more crops needs a new run). Views are saved from the tabs."""
    return _run(agent_tools.list_saved_views, workspace_id, tab)


def rename_saved_view(
    workspace_id: WorkspaceId,
    view_id: Annotated[str, Field(description="A saved view's id (lv-...), as list_saved_views gives it.")],
    name: str,
) -> str:
    """Rename a saved view of the Embeddings or Compare embeddings tab."""
    return _run(actions.rename_saved_view, workspace_id, view_id, name)


def delete_saved_view(
    workspace_id: WorkspaceId,
    view_id: Annotated[str, Field(description="A saved view's id (lv-...).")],
    confirm: Confirm,
) -> str:
    """Delete a saved view of the Embeddings or Compare embeddings tab (the data it was computed from is
    not touched)."""
    return _run(actions.delete_saved_view, workspace_id, view_id, confirm)


def get_class_separability(
    workspace_id: WorkspaceId,
    experiment: Annotated[str, Field(description="An experiment with embeddings.")],
    top: Top = agent_tools.DEFAULT_TOP,
) -> str:
    """How separable the classes are in an experiment's embedding space, for a linear classifier: a
    multinomial logistic regression trained on the embeddings alone, scored by 5-fold cross-validation
    (probe_accuracy), beside the model's own accuracy on the same crops. A probe well below the model
    means the head relies on more than a linear boundary; a probe well above it means the embeddings
    hold information the head does not use. Lists the classes the probe separates worst (F1) and its
    most frequent mistakes. Classes are sampled to 200 crops each."""
    return _run(agent_tools.get_class_separability, workspace_id, experiment, top)


def find_neighbours_across(
    workspace_id: WorkspaceId,
    experiment: ExperimentName,
    uuid: Annotated[str, Field(description="The crop to search from, in that experiment.")],
    target_workspace: Annotated[str, Field(description="Workspace id or name to search in (may be the same).")],
    target_experiment: Annotated[str, Field(description="Experiment of that workspace to search in.")],
    k: Top = agent_tools.DEFAULT_TOP,
) -> str:
    """The k crops of another experiment (typically the same model on another dataset) nearest to one crop,
    by cosine similarity of their embeddings, exact over the whole target, with how many share the crop's
    label. Refused when the two experiments' prototypes differ (two different models)."""
    return _run(agent_tools.find_neighbours_across, workspace_id, experiment, uuid, target_workspace,
                target_experiment, k)


# ---- pictures and files ----------------------------------------------------

def plot_chart(
    workspace_id: WorkspaceId,
    chart: Annotated[Literal[outputs.CHART_KINDS], Field(description=(
        "per_class (a metric per class, one bar per experiment), roc_pr (ROC and precision-recall "
        "curves), confusion_matrix (one experiment, counts in the cells), confusion_overview (where the "
        "errors are across a many-class matrix), reliability and confidence_histogram (one experiment's "
        "calibration), risk_coverage, column (one dataset column's distribution), slices (a metric per "
        "slice of a column) or projection (a 2D map of one experiment's embeddings)."))],
    experiments: Experiments = None,
    metric: Annotated[str, Field(description=(
        "per_class: f1, precision, recall, specificity, roc_auc, average_precision, f1_max or support "
        "(default f1). "
        "slices: as get_slices (default accuracy)."))] = "",
    target: Annotated[str, Field(description="roc_pr: a class label, or empty for the macro-average.")] = "",
    column: Annotated[str, Field(description="column and slices: the dataset column.")] = "",
    classes: Annotated[list[str] | None, Field(description=(
        "per_class and confusion_matrix: the classes to show. Omitted past 20 classes, the most confused "
        "are shown."))] = None,
    class_label: Annotated[str | None, Field(description="slices: the class a per-class metric is about.")] = None,
    binning: Annotated[str, Field(description="slices: auto, values or quantile.")] = "auto",
    bins: Annotated[int, Field(description="slices: quantile bins.", ge=2, le=50)] = 10,
    min_rows: Annotated[int, Field(description="slices: the small-slice floor.", ge=0)] = 30,
    method: Annotated[str, Field(description="projection: pca, umap, tsne or umap_circle.")] = "pca",
    max_points: Annotated[int, Field(description="projection: crops drawn (sampled beyond).", ge=100,
                                     le=outputs.MAX_PROJECTION_POINTS)] = outputs.DEFAULT_PROJECTION_POINTS,
    color_by: Annotated[str, Field(description="projection: a dataset column to colour by; empty for the "
                                   "class.")] = "",
    save_to: SaveTo = "",
    groups: Annotated[bool | None, Field(description=(
        "Experiment groups, for this chart only: true draws each group's experiments in one colour under one "
        "legend entry (and leaves AUC/AP/AURC out of the legend), false draws every experiment on its own. "
        "Omit to follow the workspace's switch."))] = None,
) -> list:
    """Draw one chart of a workspace exactly as its tab in Lookin draws it, and return it as a PNG
    image, with a JSON note (title, caveats, link to the tab)."""
    _no_save_in_read_only(save_to)
    return _run_picture(outputs.plot_chart, workspace_id, chart, experiments, metric, target, column, classes,
                        class_label, binning, bins, min_rows, method, max_points, color_by, save_to, groups)


def make_mosaic(
    workspace_id: WorkspaceId,
    experiment: Annotated[str, Field(description=(
        "Experiment whose predictions frame the crops (green right, red wrong) and caption them. "
        "Empty for dataset crops only."))] = "",
    uuids: Annotated[list[str] | None, Field(description="Exactly these crops, in this order.")] = None,
    true_label: Annotated[str | None, Field(description="Only crops with this ground-truth label.")] = None,
    predicted_label: Annotated[str | None, Field(description="Only crops predicted as this label.")] = None,
    errors_only: Annotated[bool, Field(description="Only misclassified crops (needs an experiment).")] = False,
    where: Where = "",
    sort: Annotated[str, Field(description=(
        "most_confident, least_confident, errors_first (the misclassified crops first, most confident first, "
        "then the right ones) or dataset_order -- the Gallery's Order."))] = "most_confident",
    limit: Annotated[int, Field(description="Crops in the mosaic.", ge=1, le=400)] = 48,
    columns: Annotated[int, Field(description="Crops per row; 0 for a square-ish grid.", ge=0, le=40)] = 0,
    tile_size: Annotated[int, Field(description="Tile edge in pixels.", ge=48, le=512)] = 160,
    caption: Annotated[str, Field(description="Under each crop: none, label, prediction "
                                  "(label -> prediction (confidence)) or uuid.")] = "label",
    lut: Annotated[str, Field(description=(
        "Display mapping for dim (greyscale, 16-bit) crops: none, minmax, percentile (2-98% stretch, the "
        "usual choice) or equalize. Display only; files are never changed."))] = "",
    roll_column: Annotated[str, Field(description=(
        "A dataset column holding each crop's roll in radians: crops are turned upright by whole quarter "
        "turns."))] = "",
    title: Annotated[str, Field(description="A title over the mosaic.")] = "",
    save_to: SaveTo = "",
) -> list:
    """A mosaic of crops as one PNG image -- the Gallery as a picture: named by uuid, or picked like
    get_examples picks them (a confusion cell, the errors of a class, a metadata condition)."""
    _no_save_in_read_only(save_to)
    return _run_picture(outputs.make_mosaic, workspace_id, experiment, uuids, true_label, predicted_label,
                        errors_only, where, sort, limit, columns, tile_size, caption, lut, roll_column, True,
                        title, save_to)


def plot_embedding_comparison(
    workspace_id: WorkspaceId,
    members: Members = None,
    reference: Reference = None,
    mode: Annotated[Literal["joint", "reference"], Field(description=(
        "joint: the projection is fitted on every member (equal samples); reference: fitted on the reference "
        "alone and the others placed onto it (not with tsne)."))] = "joint",
    method: Annotated[str, Field(description="pca, umap, umap_circle or tsne.")] = "pca",
    color_by: Annotated[Literal["experiment", "class", "correct"], Field(description=(
        "experiment (one color per member), class (true label) or correct (right / wrong / no label). "
        "Each member keeps its own marker."))] = "experiment",
    display: Annotated[Literal["overlay", "panels"], Field(description=(
        "overlay: one map; panels: one panel per member on the same axes, the others in grey."))] = "overlay",
    max_points: Annotated[int, Field(description="Crops drawn per member (sampled beyond).", ge=10,
                                     le=outputs.MAX_PROJECTION_POINTS)] = outputs.DEFAULT_PROJECTION_POINTS,
    save_to: SaveTo = "",
    sampling: Annotated[Literal["real", "balanced"], Field(description=(
        "How each member's fit set is drawn: real (at random, classes in their real proportions) or "
        "balanced (per_class crops from every class). Every other crop drawn is placed onto that fit "
        "(pca, umap; tsne draws its fit set only)."))] = "real",
    fit_points: Annotated[int, Field(description=(
        "sampling=real: crops per member the projection is fitted on; 0 for max_points."), ge=0)] = 0,
    per_class: Annotated[int, Field(description="sampling=balanced: crops per class and member; 0 for 100.",
                                    ge=0)] = 0,
) -> list:
    """The Compare embeddings map as a PNG: several experiments of one model (different datasets) projected
    into one 2D space, the model's prototypes as stars. Refused for experiments of different models."""
    _no_save_in_read_only(save_to)
    return _run_picture(outputs.plot_embedding_comparison, workspace_id, _members(members), reference, mode, method,
                        color_by, display, max_points, save_to, sampling, fit_points, per_class)


def generate_report(
    workspace_id: WorkspaceId,
    experiments: Experiments = None,
    format: Annotated[Literal["html", "pptx", "md"], Field(description=(
        "html (one self-contained web page), pptx (a slide deck) or md (one Markdown file, charts embedded "
        "as images)."))] = "html",
    baseline: Annotated[str, Field(description="With candidate: add the head-to-head comparison.")] = "",
    candidate: Annotated[str, Field(description="With baseline: add the head-to-head comparison.")] = "",
    per_class: Annotated[bool, Field(description="Include the per-class tables.")] = True,
    confusion: Annotated[bool, Field(description="Include the confusion matrices.")] = True,
    dest: Dest = "",
    per_class_charts: Annotated[bool, Field(description=(
        "Include bar charts of per-class F1, precision, recall and average precision, one bar per experiment."
    ))] = True,
    notes: Annotated[bool, Field(description="Include the workspace's notes (see get_notes), first.")] = True,
) -> str:
    """Write the Metrics tab's report: provenance (dataset, split, review version), the workspace's notes,
    summary metrics, per-class charts and tables, confusion matrices and optionally a comparison. A
    snapshot of the workspace is saved with it so its figures can be reopened. Returns the file's path
    and download url."""
    return _run(outputs.generate_report, workspace_id, experiments, format, baseline, candidate, per_class,
                confusion, dest, True, per_class_charts, notes)


def get_notes(workspace_id: WorkspaceId) -> str:
    """Read the workspace's notes: free text its users wrote about it (decisions, caveats, what was tried),
    as Markdown. A note usually starts with the workspace's name as a title and a "Performance summary"
    written by Lookin between <!-- lookin:recap --> markers. Read them before drawing conclusions about a
    workspace: they often say what its numbers cannot."""
    return _run(agent_tools.get_notes, workspace_id)


# ---- changing the library ---------------------------------------------------

def create_workspace(
    name: Annotated[str, Field(description="The workspace's name.")],
    dataset_path: Annotated[str, Field(description=(
        "The dataset CSV, a path on the machine running Lookin. Can be set later."))] = "",
    group: Annotated[str, Field(description="Home group to put it in (created if new).")] = "",
    description: str = "",
    tags: list[str] | None = None,
    uuid_col: Annotated[str | None, Field(description="Id column. Omit to guess it from the values.")] = None,
    crop_col: Annotated[str | None, Field(description="Crop path column. Omit to guess.")] = None,
    label_col: Annotated[str | None, Field(description="Label column. Omit to guess.")] = None,
    image_root: Annotated[str | None, Field(description="Folder relative crop paths start from.")] = None,
    row_filter_col: Annotated[str, Field(description="Keep only rows where this column...")] = "",
    row_filter_value: Annotated[str, Field(description="...equals this value (e.g. split = test).")] = "",
    split_kind: Annotated[str, Field(description="test, train or other: what the pool is.")] = "test",
) -> str:
    """Create a workspace. The dataset's id, crop and label columns are guessed from its values (or
    read from a lookin.toml beside it) unless given; the answer says which was used."""
    return _run(actions.create_workspace, name, dataset_path, group, description, tags, uuid_col, crop_col,
                label_col, image_root, row_filter_col, row_filter_value, split_kind)


def update_workspace(
    workspace_id: WorkspaceId,
    name: str | None = None,
    description: str | None = None,
    tags: list[str] | None = None,
    group: Annotated[str | None, Field(description="Move it to this Home group (created if new).")] = None,
    dataset_path: Annotated[str | None, Field(description="Another dataset CSV (its filter is cleared).")] = None,
    uuid_col: str | None = None,
    crop_col: str | None = None,
    label_col: str | None = None,
    image_root: str | None = None,
    row_filter_col: str | None = None,
    row_filter_value: str | None = None,
    split_kind: Annotated[str | None, Field(description="test, train or other.")] = None,
    review_version: Annotated[str | None, Field(description="The review version the workspace records.")] = None,
) -> str:
    """Change a workspace: only what is given changes. Its id, snapshots and experiments stay."""
    return _run(actions.update_workspace, workspace_id, name, description, tags, group, dataset_path, uuid_col,
                crop_col, label_col, image_root, row_filter_col, row_filter_value, split_kind, review_version)


def duplicate_workspace(workspace_id: WorkspaceId, name: str = "") -> str:
    """Copy a workspace -- dataset, experiments, snapshots -- under a new id, next to the original."""
    return _run(actions.duplicate_workspace, workspace_id, name)


def delete_workspace(workspace_id: WorkspaceId, confirm: Confirm) -> str:
    """Delete a workspace and its snapshots from the library. The dataset and results files themselves
    are not touched. Ask the user first."""
    return _run(actions.delete_workspace, workspace_id, confirm)


def rename_group(group: Annotated[str, Field(description="A Home group's current name.")], new_name: str) -> str:
    """Rename a group of the Home page."""
    return _run(actions.rename_group, group, new_name)


def add_experiment(
    workspace_id: WorkspaceId,
    results_csv: Annotated[str, Field(description=(
        "A results CSV on the machine running Lookin: an id column plus one score column per class, named "
        "after the class."))],
    name: Annotated[str, Field(description="Its name in the workspace; default from the file name.")] = "",
    embeddings: Annotated[str, Field(description="Optional embeddings .npz (found beside the CSV by name "
                                     "otherwise).")] = "",
    prototypes: Annotated[str, Field(description="Optional prototypes .npz (found beside the CSV by name "
                                     "otherwise).")] = "",
    group: Annotated[str, Field(description=(
        "Optional experiment group to put it in: an existing group's id or name, or a new name to make "
        "one."))] = "",
) -> str:
    """Add a local results CSV to a workspace as an experiment."""
    return _run(actions.add_experiment, workspace_id, results_csv, name, embeddings, prototypes, group)


def add_mlflow_run(
    workspace_id: WorkspaceId,
    run_id: Annotated[str, Field(description="The MLflow run id.")],
    server: Annotated[str | None, Field(description="Tracking URI; omit when one server is configured.")] = None,
    csv_path: Annotated[str, Field(description="Which CSV of the run, when it logged several.")] = "",
    name: str = "",
    download: Annotated[bool, Field(description="Fetch its files now.")] = True,
    group: Annotated[str, Field(description=(
        "Optional experiment group to put it in: an existing group's id or name, or a new name to make "
        "one. Adding the checkpoints (CSVs) of one run one by one with the same group draws them as one "
        "series in the charts."))] = "",
) -> str:
    """Add an MLflow run's results CSV (and its embeddings/prototypes) to a workspace, as dropping the
    run on it on Lookin's Home page does. A run that records another dataset than the workspace's is
    refused; an empty workspace takes the run's dataset."""
    return _run(actions.add_mlflow_run, workspace_id, run_id, server, csv_path, name, download, group)


def list_run_selections() -> str:
    """The MLflow run selections the user saved under a name in Lookin's runs dialog -- typically reference
    runs added to many workspaces: each with its runs (server, run id, CSV when only one of the run's CSVs
    is meant). add_run_selection adds one to a workspace."""
    return _run(agent_tools.list_run_selections)


def add_run_selection(
    workspace_id: WorkspaceId,
    selection: Annotated[str, Field(description="A saved selection's name, as list_run_selections gives it.")],
    download: Annotated[bool, Field(description="Fetch the files now.")] = True,
    group: Annotated[str, Field(description=(
        "Optional experiment group to put them in: an existing group's id or name, or a new name."))] = "",
) -> str:
    """Add every run of a saved selection to a workspace, as add_mlflow_run does for each. A run that cannot
    be added (several CSVs and none chosen, another dataset) is listed under problems; the others are added."""
    return _run(actions.add_run_selection, workspace_id, selection=selection, download=download, group=group)


def remove_experiment(workspace_id: WorkspaceId, name: ExactExperimentName) -> str:
    """Take an experiment out of a workspace. Its files are not deleted."""
    return _run(actions.remove_experiment, workspace_id, name)


def rename_experiment(workspace_id: WorkspaceId, name: ExactExperimentName, new_name: str) -> str:
    """Rename an experiment of a workspace."""
    return _run(actions.rename_experiment, workspace_id, name, new_name)


def set_experiment_color(
    workspace_id: WorkspaceId,
    name: ExactExperimentName,
    color: Annotated[str, Field(description="'#rrggbb', or empty for its palette colour.")] = "",
) -> str:
    """The colour an experiment is drawn in, in every chart."""
    return _run(actions.set_experiment_color, workspace_id, name, color)


def apply_decision_rule(
    workspace_id: WorkspaceId,
    name: ExperimentName,
    biases: Annotated[dict[str, float] | None, Field(description=(
        "Class label -> bias on its log-score, e.g. the 'biases' tune_decision_rule returned (or edited "
        "values). A class not given stays 0. May be omitted with support (every bias 0)."))],
    tune_on: TuneOn = "val",
    split_column: SplitColumn = "",
    split_value: SplitValue = "val",
    objective: Objective = "macro_f1",
    classes: Classes = None,
    locked: Locked = None,
    max_abs_bias: MaxAbsBias = None,
    support: Support = None,
    out_of_decision: OutOfDecision = None,
) -> str:
    """Make the workspace read an experiment as if its network carried per-class biases on its logits:
    its scores become softmax(log p + b) in every tab, chart, report and tool, and it shows a badge
    saying so. Records the rows the biases were tuned on (pass the same tune_on, split_column,
    split_value, objective and classes as the tune_decision_rule call they came from: the tuning rows
    are read again to check them and to record the objective). With support (the 'support' object
    tune_decision_rule returned), its scores are first replaced by the support rule's, recomputed from the
    embeddings, and the biases go on those; its confidence is then the rule's (the share of the vote for
    knn). With out_of_decision, those classes get probability 0 everywhere (bias -inf) and the others are
    renormalised; give no bias for them. Replaces a rule already applied; revert_decision_rule undoes it."""
    return _run(actions.apply_decision_rule, workspace_id, name, biases, tune_on, split_column, split_value,
                objective, classes, locked, max_abs_bias, support, out_of_decision)


def revert_decision_rule(workspace_id: WorkspaceId, name: ExactExperimentName) -> str:
    """Read an experiment with the scores of its results CSV again, without the decision rule
    apply_decision_rule gave it."""
    return _run(actions.revert_decision_rule, workspace_id, name)


GroupKey = Annotated[str, Field(description="An experiment group's id or exact name, as get_workspace lists them.")]


def create_experiment_group(
    workspace_id: WorkspaceId,
    name: Annotated[str, Field(description="The group's name -- what chart legends will show. Unique among the "
                               "workspace's groups.")],
    experiments: Annotated[list[str], Field(description=(
        "The experiments to put in it (names as get_workspace lists them); each leaves the group it was in."))],
    color: Annotated[str, Field(description="'#rrggbb', or empty for a palette colour.")] = "",
) -> str:
    """Put several experiments of a workspace in a new experiment group. While groups are shown, every
    chart draws the group's members in one colour under one legend entry, the group's name -- e.g. the
    checkpoints of one training run drawn as that run. Only the drawing changes: each member keeps its
    own name, its own numbers in every table and tool answer, and its own colour (which comes back when
    it leaves the group or groups are hidden)."""
    return _run(actions.create_experiment_group, workspace_id, name, experiments, color)


def set_experiment_group(
    workspace_id: WorkspaceId,
    experiment: ExactExperimentName,
    group: Annotated[str, Field(description="An existing group's id or name; empty to take the experiment out of "
                                "its group.")] = "",
) -> str:
    """Move one experiment into an existing experiment group, or out of any. A group left with no
    experiment disappears."""
    return _run(actions.set_experiment_group, workspace_id, experiment, group)


def rename_experiment_group(workspace_id: WorkspaceId, group: GroupKey, new_name: str) -> str:
    """Rename an experiment group: every chart's legend shows the new name. Its experiments keep their
    own names."""
    return _run(actions.rename_experiment_group, workspace_id, group, new_name)


def set_experiment_group_color(
    workspace_id: WorkspaceId,
    group: GroupKey,
    color: Annotated[str, Field(description="'#rrggbb', or empty for a palette colour.")] = "",
) -> str:
    """The colour every experiment of a group is drawn in, in every chart."""
    return _run(actions.set_experiment_group_color, workspace_id, group, color)


def delete_experiment_group(workspace_id: WorkspaceId, group: GroupKey) -> str:
    """Dissolve an experiment group. Its experiments stay in the workspace, each drawn on its own again;
    nothing is deleted."""
    return _run(actions.delete_experiment_group, workspace_id, group)


def show_experiment_groups(
    workspace_id: WorkspaceId,
    shown: Annotated[bool, Field(description="True: charts draw the groups. False: charts draw every experiment "
                                 "on its own, exactly as with no group; the groups are kept.")],
) -> str:
    """The workspace's switch for experiment groups -- the "Draw experiment groups" checkbox of the
    Metrics, Calibration and Sources tabs."""
    return _run(actions.show_experiment_groups, workspace_id, shown)


def group_experiments_by_run(workspace_id: WorkspaceId) -> str:
    """Make one experiment group per MLflow run, named after the run, from its experiments that are in
    no group yet -- for a run with at least two of them (its checkpoints). Experiments already in a
    group are left where they are. Refused when there is nothing to group."""
    return _run(actions.group_experiments_by_run, workspace_id)


def download_workspace(workspace_id: WorkspaceId) -> str:
    """Fetch every MLflow file a workspace needs onto the machine running Lookin."""
    return _run(actions.download_workspace, workspace_id)


def set_dataset_filter(
    workspace_id: WorkspaceId,
    query: Where = "",
    conditions: Annotated[list[dict] | None, Field(description=(
        "Conditions, all of which a row must meet: {\"column\": c, \"op\": op, ...} with op in, not_in "
        "(+ \"values\": [...]), range (+ \"min\", \"max\"), contains, not_contains, regex (+ \"text\"), "
        "missing or present."))] = None,
) -> str:
    """The workspace's dataset filter (the Filter tab): every number, chart and tab then works on the
    rows it keeps. Both empty clears it. Checked against the dataset before it is saved."""
    return _run(actions.set_dataset_filter, workspace_id, query, conditions)


def create_snapshot(
    workspace_id: WorkspaceId,
    name: str,
    description: str = "",
    tags: list[str] | None = None,
    tab: Annotated[str, Field(description=(
        "The tab it opens on: sources, statistics, gallery, metrics, calibration, confidence, compare, "
        "embeddings, prototypes or cleaning."))] = "",
    from_snapshot: Annotated[str, Field(description="Copy this snapshot's view.")] = "",
    view_state: Annotated[dict | None, Field(description="A view state as get_snapshot returns it.")] = None,
) -> str:
    """Save a view of a workspace as a snapshot -- an id and a link anyone with the library can open."""
    return _run(actions.create_snapshot, workspace_id, name, description, tags, tab, from_snapshot, view_state)


def update_snapshot(snapshot_id: str, name: str | None = None, description: str | None = None,
                    tags: list[str] | None = None) -> str:
    """Rename a snapshot or change its description or tags; its id and view stay."""
    return _run(actions.update_snapshot, snapshot_id, name, description, tags)


def delete_snapshot(snapshot_id: str, confirm: Confirm) -> str:
    """Delete a snapshot. Its link stops working. Ask the user first."""
    return _run(actions.delete_snapshot, snapshot_id, confirm)


def set_embedding_comparison(
    workspace_id: WorkspaceId,
    members: Annotated[list[ComparedExperiment] | None, Field(description=(
        "The experiments the workspace's Compare embeddings tab compares (at least two, the same model). "
        "Saved as references to them. Empty to clear."))] = None,
    reference: Annotated[int, Field(description="Index of the reference in `members`.", ge=0)] = 0,
) -> str:
    """Save which experiments a workspace compares in its Compare embeddings tab (and which is the
    reference). Refused unless every member is readable and has the reference's prototypes."""
    return _run(actions.set_embedding_comparison, workspace_id, _members(members), reference)


def export_workspace(
    workspace_id: WorkspaceId,
    dest: Dest = "",
    include_embeddings: Annotated[bool, Field(description="Include embeddings (much larger).")] = False,
) -> str:
    """Write a self-contained .zip of a workspace -- its dataset, results and snapshots -- for another
    machine (import_workspace reads it back)."""
    return _run(actions.export_workspace, workspace_id, dest, include_embeddings)


def import_workspace(
    zip_path: Annotated[str, Field(description="An exported workspace .zip on the machine running Lookin.")],
    group: str = "",
) -> str:
    """Import an exported workspace into the library."""
    return _run(actions.import_workspace, zip_path, group)


def record_review_decisions(
    workspace_id: WorkspaceId,
    uuids: Annotated[list[str], Field(description="The crops decided on.")],
    status: Annotated[str, Field(description="ok (keep), relabel, exclude or uncertain.")],
    new_label: Annotated[str, Field(description="For relabel: the corrected class.")] = "",
    reason: Annotated[str, Field(description=(
        "Optional: blurred, radiometry, occluded, truncated, multiple_objects, wrong_crop, not_an_object, "
        "duplicate or ambiguous."))] = "",
    note: str = "",
) -> str:
    """Record review decisions on crops, in the active review version, as the decision bar under a crop
    does. Saved at once beside the dataset CSV, which itself is never modified. Several uuids form one
    batch, undoable with undo_review_batch."""
    return _run(actions.record_review_decisions, workspace_id, uuids, status, new_label, reason, note)


def undo_review_batch(workspace_id: WorkspaceId, batch_id: str) -> str:
    """Undo one batch of decisions (get_review lists them)."""
    return _run(actions.undo_review_batch, workspace_id, batch_id)


def create_review_version(
    workspace_id: WorkspaceId,
    name: Annotated[str, Field(description="Lowercase letters, digits, underscores (e.g. v3). Empty for "
                               "the next one.")] = "",
    parent: Annotated[str, Field(description="The version it inherits from; default the active one.")] = "",
    note: str = "",
    independent: Annotated[bool, Field(description="Start empty instead (a second reviewer).")] = False,
) -> str:
    """Start a new review version, made active: it inherits what its parent decided and records only
    what it changes."""
    return _run(actions.create_review_version, workspace_id, name, parent, note, independent)


def write_notes(
    workspace_id: WorkspaceId,
    text: Annotated[str, Field(description=(
        "Markdown: headings (#), **bold**, *italic*, lists (- or 1.), [links](https://...), `code`, > quotes."))],
    mode: Annotated[Literal["append", "replace"], Field(description=(
        "append: add the text at the end of the notes (the default -- keeps what people wrote). "
        "replace: the text becomes the whole notes; read them with get_notes first and keep what should "
        "stay, including the <!-- lookin:recap --> markers."))] = "append",
) -> str:
    """Write the workspace's notes -- what its Notes tab shows and what every report it exports starts
    with. Say who wrote what you add (e.g. a heading "Agent findings, <date>")."""
    return _run(actions.write_notes, workspace_id, text, mode)


def regenerate_notes_recap(workspace_id: WorkspaceId) -> str:
    """Rewrite the "Performance summary" at the top of the workspace's notes from the current numbers
    (accuracy, macro F1, macro AP and rows per experiment) -- after experiments were added or labels
    reviewed. Only the part between the <!-- lookin:recap --> markers changes; a workspace with no notes
    gets them started, titled with its name. Returns the recap written."""
    return _run(actions.regenerate_notes_recap, workspace_id)


def export_reviewed_dataset(
    workspace_id: WorkspaceId,
    versions: Annotated[list[str] | None, Field(description="Review versions to add columns for; default "
                                                "the active one.")] = None,
    dest: Annotated[str, Field(description="A path for the CSV; default beside the dataset.")] = "",
    drop_excluded: Annotated[bool, Field(description="Leave the excluded rows out.")] = False,
    include_reason: bool = True,
    excluded_uuids: Annotated[bool, Field(description="Also write the excluded uuids to a .txt.")] = False,
) -> str:
    """Write the dataset CSV out again -- every row and column, unchanged -- plus label_review_<v>,
    review_status_<v> and review_reason_<v> columns per version: what a training run reads (filter
    status != exclude, read the reviewed label). The versions exported are frozen."""
    return _run(actions.export_reviewed_dataset, workspace_id, versions, dest, drop_excluded, include_reason,
                excluded_uuids)


DatasetName = Annotated[str, Field(description=(
    "Dataset file name ('train.csv' or 'train'), its path from its shared folder's name "
    "('datasets/train/train_clean.csv'), its absolute path, or its content hash."))]


# ---- datasets: the shared folders ---------------------------------------------

def list_datasets(
    contains: Annotated[str, Field(description="Only datasets whose path contains this text (case ignored).")] = "",
    group: Annotated[str, Field(description=(
        "Only datasets in this folder (a 'groups' value of an earlier answer) or below it."))] = "",
    health: Annotated[str, Field(description=(
        "Only datasets whose computed statistics have this health: ok, warning or error."))] = "",
    limit: Annotated[int, Field(description="Datasets per answer.", ge=1, le=500)] = dataset_tools.LIST_DEFAULT_LIMIT,
    offset: Offset = 0,
) -> str:
    """List the dataset CSVs of the shared dataset folders (independently of any workspace): name,
    path, folder (group), modification time, the main dataset it is derived from (if any), whether an
    MLflow run is linked to it, and -- when its statistics are already computed -- rows, classes and
    health (ok / warning / error). There can be hundreds: narrow with contains or group (an unfiltered
    answer lists the folders under "groups") and page with offset / next_offset."""
    return _run(dataset_tools.list_datasets, contains=contains, group=group, health=health, limit=limit,
                offset=offset)


def get_dataset(dataset: DatasetName) -> str:
    """Describe one dataset without reading it: path, size, content hash, the main dataset it
    derives from and its own derivatives, the MLflow run it came from (with how sure the link is:
    hash-matched: by content hash; name-matched: by file name and size only; parent-matched: the run of its main dataset) and that run's
    params, metrics and tags, and the workspaces that use it."""
    return _run(dataset_tools.get_dataset, dataset)


Mapping = Annotated[str | None, Field(description=(
    "A mapping: one of the dataset's label columns, as listed by get_dataset. Omit for every mapping."))]


def get_dataset_stats(
    dataset: DatasetName,
    mapping: Mapping = None,
    sections: Annotated[list[str] | None, Field(description=(
        "Parts to return. Per mapping: " + ", ".join(dataset_tools.MAPPING_SECTIONS) + ". For the rows "
        "whatever their labels: " + ", ".join(dataset_tools.INSTANCE_SECTIONS) + ". "
        "Omit for classes, sources, splits and quality."))] = None,
    top: Top = agent_tools.DEFAULT_TOP,
) -> str:
    """Statistics of one dataset. A dataset can carry several mappings (label columns: several
    labellings of the same rows, not every row labelled in each); per mapping: class balance (count,
    max/min ratio, normalized entropy, rare classes, largest and smallest classes) and the class x
    source and class x split tables. For the rows themselves: the distribution of the source and
    split columns, source_by_split (which sources each split's rows come from), every other column, the
    checks (duplicate ids, rows, images; split_leakage for the group columns of the settings) and leakage
    (its details). Every answer carries `file` -- path, modification time, size, content hash, rows -- and
    warns when the file was rewritten recently or since Lookin last read it. The first call on a dataset
    reads the whole CSV."""
    return _run(dataset_tools.get_dataset_stats, dataset, mapping=mapping, sections=sections, top=top)


def compare_datasets(
    dataset_a: Annotated[str, Field(description="The reference dataset (same naming as get_dataset).")],
    dataset_b: Annotated[str, Field(description="The dataset compared against it.")],
    top: Top = agent_tools.DEFAULT_TOP,
    split: Annotated[str, Field(description=(
        "Optional: compare the rows of this split only (e.g. 'test'), in both files -- a change confined to the "
        "test rows is diluted in the whole files' shares. Leaves out the rows shared by id."))] = "",
) -> str:
    """Compare two datasets: row counts; sources and splits; for every mapping both have, the classes
    only one of them has, the Jensen-Shannon divergence of the class distributions and the largest
    changes of share; and through their id columns how many rows they share and, per mapping, which
    labels changed on the shared rows. With split, sources and classes of that split's rows only."""
    return _run(dataset_tools.compare_datasets, dataset_a, dataset_b, top=top, split=split)


def check_split_leakage(
    dataset: DatasetName,
    group_columns: Annotated[list[str] | None, Field(description=(
        "Columns whose rows must all sit in one split: the source image of a crop, a sequence, an object id. "
        "Omit for the group columns set in the Datasets settings."))] = None,
    examples: Annotated[int, Field(description="Example values per column, most rows first.", ge=1, le=50)] = 5,
) -> str:
    """Leakage across splits: for each group column, how many of its values have rows in two splits or more
    (crops of one image both in train and in test, ...), the rows they hold, the count for each pair of
    splits, and examples with their rows per split. A leak makes the test score partly a memory score.
    The group columns set in the settings are also checked by find_dataset_issues (code split_leakage)."""
    return _run(dataset_tools.check_split_leakage, dataset, group_columns=group_columns, examples=examples)


def find_dataset_issues(
    dataset: Annotated[str | None, Field(description=(
        "One dataset to check. Omit to list the issues of every dataset whose statistics are computed."))] = None,
) -> str:
    """The problems found in a dataset, worst first: missing crop files, duplicate ids, rows without
    a label, duplicate rows, heavy imbalance, classes absent from a split, classes that come from a
    single source."""
    return _run(dataset_tools.find_dataset_issues, dataset)


def get_dataset_rows(
    dataset: DatasetName,
    label: Annotated[str | None, Field(description="Only rows with this label (in `mapping`).")] = None,
    mapping: Annotated[str | None, Field(description=(
        "The label column `label` is looked up in; needed when the dataset has several."))] = None,
    source: Annotated[str | None, Field(description="Only rows with this value in the source column.")] = None,
    split: Annotated[str | None, Field(description="Only rows with this value in the split column.")] = None,
    limit: Annotated[int, Field(description="Maximum number of rows to return.", ge=1,
                                le=dataset_tools.MAX_ROWS)] = agent_tools.DEFAULT_TOP,
) -> str:
    """A few rows of a dataset, every column as text, optionally filtered by label (in one mapping),
    source and split, with how many rows match in total."""
    return _run(dataset_tools.get_dataset_rows, dataset, label, mapping, source, split, limit)


def evaluate(
    workspace_id: WorkspaceId,
    experiments: Experiments = None,
    biases: Annotated[dict[str, float] | None, Field(description=(
        "Optional class label -> bias added to that class's log-score before the argmax, tried instead of any "
        "decision rule (e.g. the 'biases' tune_decision_rule returns, edited). Applied to every listed experiment."
        ))] = None,
    decision_rules: DecisionRules = "applied",
    where: Where = "",
    reviewed_labels: Annotated[bool, Field(description=(
        "Score against the labels as corrected by the review decisions (relabels applied, excluded crops "
        "dropped), instead of the original labels."))] = False,
    review_version: Annotated[str, Field(description=(
        "With reviewed_labels: the review version to read (get_review lists them). Empty for the active one."))] = "",
    uncertainty: Annotated[bool, Field(description="Also give each metric a 95% bootstrap interval.")] = False,
    resamples: Annotated[int, Field(description="Bootstrap resamples.", ge=20, le=5000)] = 200,
) -> str:
    """get_metrics under hypotheses, changing nothing in the workspace: what the metrics would be with other
    biases, with or without the decision rule, on a subset of crops (`where`), against the reviewed labels --
    several of these can be asked side by side, where set_dataset_filter and apply_decision_rule would change
    the workspace for everyone."""
    return _run(agent_tools.evaluate, workspace_id, experiments, biases, decision_rules, where, reviewed_labels,
                review_version, uncertainty, resamples)


def get_metric_uncertainty(
    workspace_id: WorkspaceId,
    experiments: Experiments = None,
    resamples: Annotated[int, Field(description="Bootstrap resamples (200 is enough for a 95% interval).",
                                    ge=20, le=5000)] = 200,
    cluster_column: Annotated[str, Field(description=(
        "Optional dataset column whose crops are not independent (an image, a sequence, a site): resample whole "
        "groups of it -- a cluster bootstrap -- and report the design effect (how much the row-by-row interval "
        "understated the variance)."))] = "",
    with_ranking: Annotated[bool, Field(description="Also macro AP and ROC-AUC (slower: a sort per class per "
                                                    "resample).")] = False,
    explain: Annotated[str, Field(description=(
        "Optional experiment to explain: which classes carry the variance of `metric`, which crops move it most "
        "(the exact leave-one-out effect of each crop -- check their labels first), and, with split_column, "
        "which values of a column."))] = "",
    metric: Annotated[str, Field(description="For explain: macro_f1, balanced_accuracy or accuracy.")] = "macro_f1",
    split_column: Annotated[str, Field(description="For explain: a dataset column to split the variance by.")] = "",
    where: Where = "",
    top: Top = agent_tools.DEFAULT_TOP,
) -> str:
    """How much each experiment's metrics would move on another draw of the evaluated crops: a 95% bootstrap
    interval and standard error for accuracy, balanced accuracy, macro and weighted F1, MCC (and macro AP and
    ROC-AUC with with_ranking). Experiments of one experiment group are read as repeated runs: their spread
    (across_runs_of_a_group) is the training noise, which resampling the test crops does not measure. Two
    experiments are only told apart by a difference larger than both; compare_experiments gives the paired
    interval of a difference, which is narrower than two separate ones."""
    return _run(agent_tools.get_metric_uncertainty, workspace_id, experiments, resamples, cluster_column,
                with_ranking, explain, metric, split_column, where, top)


def list_notes(
    query: Annotated[str, Field(description="Optional words every listed note must contain.")] = "",
    top: Top = agent_tools.MAX_TOP,
) -> str:
    """Every note of Lookin's library, without opening a workspace: the library pages (notes common to every
    workspace -- conventions, decisions, a glossary) and each workspace's notes, most recently changed first,
    with the key read_note and write_note take."""
    return _run(agent_tools.list_notes, query, top)


def read_note(
    key: Annotated[str, Field(description="'page:<page id>' or 'ws:<workspace id or name>', as list_notes gives.")],
    expand: Annotated[bool, Field(description="Write the notes it includes (![[...]]) out in place.")] = True,
) -> str:
    """One note as Markdown, with the notes it points at and the notes pointing at it."""
    return _run(agent_tools.read_note, key, expand)


def export_predictions(
    workspace_id: WorkspaceId,
    experiment: ExperimentName,
    dest: Dest = "",
    where: Where = "",
    true_label: Annotated[str | None, Field(description="Only crops with this ground-truth label.")] = None,
    predicted_label: Annotated[str | None, Field(description="Only crops predicted as this label.")] = None,
    outcome: Annotated[str, Field(description="all, correct or wrong.")] = "all",
    score_of: Annotated[str | None, Field(description=(
        "Rank by this class's score; omit to rank by the confidence (the predicted class's score).") )] = None,
    ascending: Annotated[bool, Field(description="Lowest first.")] = False,
    with_scores: Annotated[bool, Field(description="One column per class score, 'score:<label>'.")] = True,
    decision_rules: Annotated[str, Field(description="'applied' or 'plain': see get_metrics.")] = "applied",
) -> str:
    """Write one experiment's crops as a CSV, ranked: rank, uuid, crop, true_label, predicted_label,
    confidence, rank_score, correct, review_status and review_new_label (when the dataset is being reviewed),
    the dataset's metadata columns, and every class's score -- the table for any statistic Lookin does not
    compute. Returns its path and a download url."""
    return _run(agent_tools.export_predictions, workspace_id, experiment, dest, where, true_label, predicted_label,
                outcome, score_of, ascending, with_scores, decision_rules)


def export_embeddings(
    workspace_id: WorkspaceId,
    experiment: ExperimentName,
    dest: Dest = "",
    where: Where = "",
    sample: Annotated[int | None, Field(description="Keep at most this many crops, drawn at random.", ge=1)] = None,
) -> str:
    """Write one experiment's embeddings as an .npz with arrays uuid, embeddings (N x D, L2-normalised),
    label, predicted_label and confidence -- the evaluated crops that have one. Returns its path and a
    download url."""
    return _run(agent_tools.export_embeddings, workspace_id, experiment, dest, where, sample)


def apply_decision_method(
    workspace_id: WorkspaceId,
    experiments: Experiments = None,
    objective: Objective = "macro_f1",
    excluded: Annotated[list[str] | None, Field(description=(
        "macro_f1 and weighted_f1 only: classes left out of the objective (the rest count)."))] = None,
    locked: Locked = None,
    max_abs_bias: MaxAbsBias = None,
    tune_on: TuneOn = "val",
    split_column: SplitColumn = "",
    split_value: SplitValue = "val",
    on_load: Annotated[bool | None, Field(description=(
        "Also fit and apply this method to every experiment loaded from now on that has no rule (true), or stop "
        "doing so (false). Omit to leave it as it is."))] = None,
    support: Support = None,
    tune_support: TuneSupport = True,
    fit_biases: FitBiases = True,
    out_of_decision: OutOfDecision = None,
) -> str:
    """Fit the same decision-rule method -- tuning rows, objective, classes -- to several experiments, each on
    its own rows (each gets biases of its own: the same biases would not suit another network), and apply it:
    every tool then reads them through their rule. The method becomes the workspace's. A class an experiment
    does not have is ignored for it. With support, each experiment is scored by that support rule from its
    own embeddings (its settings tuned on its own rows with tune_support), then biased unless fit_biases is
    false. revert_decision_rule undoes one experiment's rule."""
    return _run(actions.apply_decision_method, workspace_id, experiments, objective, excluded, locked, max_abs_bias,
                tune_on, split_column, split_value, on_load, support, tune_support, fit_biases, out_of_decision)


ScopePool = Annotated[str, Field(description=(
    "Path of the pool CSV on the machine running Lookin: one row per detection, with columns uuid (the crop "
    "id the experiment's results use), img (its image), index (its line in that image's prediction file, 0 = "
    "first after the header), tlx, tly, brx, bry (its box) and score (the detector's). A prediction file "
    "carries no id: this is what joins a crop to its line."))]
ScopeOutRoot = Annotated[str, Field(description=(
    "Folder on the machine running Lookin the export is written under: <out_root>/<name>/ and "
    "<out_root>/abspaths_<name>.txt."))]
ScopeName = Annotated[str, Field(description=(
    "Name of the export: its folder. Omit for the experiment's name. An existing folder or list of that name "
    "is never overwritten: the export is refused."))]
ScopeTree = Annotated[str, Field(description=(
    "The detector's prediction files to transform: a folder (every file with `extension` under it) or a "
    "text list of their paths (order kept). Omit to rebuild one file per image from the pool."))]
ScopeMode = Annotated[Literal["classes_only", "reject"], Field(description=(
    "'classes_only': the detector decides what is an object, the classifier only names it -- score stays the "
    "detector's, class columns are the object classes renormalised to sum to 1. 'reject': the classifier may "
    "say there is nothing -- score = detector score x (1 - P(background)), a soft rejection Scope's "
    "confidence threshold applies; no line is ever removed."))]
ScopeBackground = Annotated[list[str] | None, Field(description=(
    "The experiment's classes that mean 'no object' (e.g. background, FA): never written as a column."))]
ScopeMapping = Annotated[dict[str, str] | None, Field(description=(
    "Model class -> output class written in its place; classes sharing an output class have their "
    "probabilities summed. A class not given keeps its own name."))]
ScopeMappingCsv = Annotated[str, Field(description=(
    "Optional path of a 'class,out_class' CSV (out_class 'background' marks a background class), read before "
    "`mapping` and `background`, which override it."))]


def check_scope_export(
    workspace_id: WorkspaceId,
    experiment: ExperimentName,
    pool: ScopePool,
    out_root: ScopeOutRoot = "",
    name: ScopeName = "",
    tree: ScopeTree = "",
    extension: Annotated[str, Field(description="Extension of the prediction files.")] = ".out",
    id_column: Annotated[str, Field(description="The pool's id column.")] = "uuid",
    split_column: Annotated[str, Field(description="Keep only pool rows where this column ...")] = "",
    split_value: Annotated[str, Field(description="... equals this value.")] = "",
    mode: ScopeMode = "classes_only",
    background: ScopeBackground = None,
    mapping: ScopeMapping = None,
    mapping_csv: ScopeMappingCsv = "",
    decimals: Annotated[int, Field(description="Decimals of the written scores.", ge=1, le=10)] = 4,
    abspaths_prefix: Annotated[str, Field(description=(
        "Root written in the file list instead of out_root, for a consumer that mounts the data elsewhere."))] = "",
) -> str:
    """Plan an export of one experiment to Scope, the object-detection evaluation tool, and write nothing.
    A detector wrote one prediction file per image ('tlx,tly,brx,bry,score,<class>,...', one line per
    detection); each detection was cropped and classified into this experiment. The export would write the
    same files, same lines in the same order, boxes untouched, with the experiment's class probabilities --
    as Lookin reads it, decision rule applied -- in place of the class columns, so Scope (which names a box
    after its highest class column) reads Lookin's decision. Answers what would block the export (a detection
    with no prediction, a tree line the pool does not know, a box that differs, an existing output...), the
    warnings, the counts, the written columns, what the score means in this mode, and accuracy/macro F1 on the
    labelled crops as the rule decides and as Scope will read it."""
    return _run(agent_tools.check_scope_export, workspace_id, experiment, pool, out_root, name, tree, extension, id_column,
                split_column, split_value, mode, background, mapping, mapping_csv, decimals, abspaths_prefix)


def export_to_scope(
    workspace_id: WorkspaceId,
    experiment: ExperimentName,
    pool: ScopePool,
    out_root: ScopeOutRoot,
    name: ScopeName = "",
    tree: ScopeTree = "",
    extension: Annotated[str, Field(description="Extension of the prediction files.")] = ".out",
    id_column: Annotated[str, Field(description="The pool's id column.")] = "uuid",
    split_column: Annotated[str, Field(description="Keep only pool rows where this column ...")] = "",
    split_value: Annotated[str, Field(description="... equals this value.")] = "",
    mode: ScopeMode = "classes_only",
    background: ScopeBackground = None,
    mapping: ScopeMapping = None,
    mapping_csv: ScopeMappingCsv = "",
    decimals: Annotated[int, Field(description="Decimals of the written scores.", ge=1, le=10)] = 4,
    abspaths_prefix: Annotated[str, Field(description=(
        "Root written in the file list instead of out_root, for a consumer that mounts the data elsewhere."))] = "",
) -> str:
    """Write the export check_scope_export plans (same arguments): the prediction files under
    <out_root>/<name>/, abspaths_<name>.txt beside it, SOURCE.md and class_mapping.csv inside it, then read
    it all back to check it. Refuses -- writing nothing -- with every reason when anything would block it;
    an existing export of that name is never overwritten. Call check_scope_export first and show the user its
    warnings and what the score means."""
    return _run(agent_tools.export_to_scope, workspace_id, experiment, pool, out_root, name, tree, extension, id_column,
                split_column, split_value, mode, background, mapping, mapping_csv, decimals, abspaths_prefix)


def write_note(
    key: Annotated[str, Field(description=(
        "'ws:<workspace id or name>' for a workspace's notes, 'page:<page id>' for a library page, or 'page:' "
        "with a title to start a new page."))],
    text: Annotated[str, Field(description=(
        "Markdown. [[ws:<id or name>]] or [[page:<id>]] links to another note; the same with ! in front, alone "
        "on its line, shows it in place."))],
    mode: Annotated[str, Field(description="append (default) or replace.")] = "append",
    title: Annotated[str, Field(description="For a new page: its title.")] = "",
) -> str:
    """Write a note of the library: a workspace's notes (as write_notes) or a library page, common to every
    workspace and shown on Lookin's Home page."""
    return _run(actions.write_note, key, text, mode, title)


READ_TOOLS = (
    list_workspaces, get_workspace, get_dataset_summary, get_column_stats, get_metrics, get_per_class,
    get_confusions, compare_experiments, compare_several_experiments, get_slices, get_calibration, get_confidence, tune_decision_rule,
    get_examples,
    find_cleaning_candidates, find_similar, get_review, get_snapshot, search_mlflow_runs, list_mlflow_run_files, get_run_config,
    get_mlflow_run_links, plot_chart, make_mosaic, get_notes,
    compare_embedding_spaces, find_neighbours_across, plot_embedding_comparison, get_class_separability,
    list_saved_views,
    list_datasets, get_dataset, get_dataset_stats, compare_datasets, find_dataset_issues, get_dataset_rows,
    check_split_leakage,
    evaluate, get_metric_uncertainty, list_notes, read_note, check_scope_export, list_run_selections,
)
WRITE_TOOLS = (
    generate_report, create_workspace, update_workspace, duplicate_workspace, delete_workspace, rename_group,
    add_experiment, add_mlflow_run, add_run_selection, remove_experiment, rename_experiment, set_experiment_color,
    apply_decision_rule, revert_decision_rule,
    create_experiment_group, set_experiment_group, rename_experiment_group, set_experiment_group_color,
    delete_experiment_group, show_experiment_groups, group_experiments_by_run,
    download_workspace, set_dataset_filter, create_snapshot, update_snapshot, delete_snapshot,
    export_workspace, import_workspace, record_review_decisions, undo_review_batch, create_review_version,
    export_reviewed_dataset, write_notes, regenerate_notes_recap, set_embedding_comparison,
    rename_saved_view, delete_saved_view,
    export_predictions, export_embeddings, apply_decision_method, write_note, export_to_scope,
)
TOOLS = READ_TOOLS + WRITE_TOOLS
DESTRUCTIVE_TOOLS = (delete_workspace, delete_snapshot, remove_experiment, undo_review_batch, delete_saved_view)
# The tools that reach outside Lookin, to the MLflow and TrainHub servers the user configured.
OPEN_WORLD_TOOLS = (search_mlflow_runs, list_mlflow_run_files, get_run_config, get_mlflow_run_links, add_mlflow_run,
                    add_run_selection, download_workspace)


def build_server(read_only: bool = False):
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    global _read_only
    _read_only = read_only
    server = MCPServer("lookin", title="Lookin", version=__version__, instructions=INSTRUCTIONS,
                       log_level="WARNING")
    for tool in READ_TOOLS if read_only else TOOLS:
        reads = tool in READ_TOOLS
        # structured_output=False: for a str return the SDK would otherwise
        # send the same JSON a second time, as {"result": "<the text>"}.
        server.add_tool(tool, structured_output=False, annotations=ToolAnnotations(
            read_only_hint=reads, destructive_hint=tool in DESTRUCTIVE_TOOLS if not reads else None,
            open_world_hint=tool in OPEN_WORLD_TOOLS))
    return server
