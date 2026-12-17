"""Chapter: two experiments, the same crops."""
from __future__ import annotations

from lookin.core.manual.model import (
    Bullets, Callout, Equation, Heading, HowToRead, ManualPage, Para, Table,
    CALLOUT_EXAMPLE, CALLOUT_PITFALL, CALLOUT_TIP, CALLOUT_WARNING,
)

CHAPTER = ("comparison", "Comparing experiments")

PAGES = (
    ManualPage(
        id="fixes-regressions",
        title="Fixes, regressions and the net",
        summary=(
            "Two experiments scored on the same crops split every crop into four buckets: both right, "
            "both wrong, fixed by the candidate, broken by the candidate. The difference in accuracy "
            "is exactly (fixes - regressions) / N -- and the two counts separately say far more than "
            "their difference."
        ),
        shown_in="Compare tab (\"Compare two experiments\")",
        blocks=(
            Heading("The four outcomes"),
            Table(
                headers=("Outcome", "Baseline", "Candidate", "Read as"),
                rows=(
                    ("Both right", "correct", "correct", "the shared floor"),
                    ("Fix", "wrong", "correct", "what the candidate bought"),
                    ("Regression", "correct", "wrong", "what it cost"),
                    ("Both wrong", "wrong", "wrong", "what neither model can do"),
                ),
                weights=(2, 2, 2, 3),
            ),
            Equation(
                r"\mathrm{accuracy}_{B} - \mathrm{accuracy}_{A} = \frac{F - R}{N}",
                where=(
                    (r"F", "fixes: crops the baseline got wrong and the candidate got right"),
                    (r"R", "regressions: crops the baseline got right and the candidate got wrong"),
                    (r"N", "crops scored by both"),
                ),
                note="The headline delta, decomposed into the two movements that produced it.",
            ),
            Heading("Why the two counts matter more than the net"),
            Para(
                "A net of +40 built from 45 fixes and 5 regressions is a better model. The same net "
                "built from 400 fixes and 360 regressions is a *different* model that happens to score "
                "slightly higher -- it has changed its behaviour on 760 crops, and nothing guarantees "
                "the trade holds on the next batch. The second case is also far more fragile: a "
                "re-run with a different seed can flip the sign."
            ),
            Callout(CALLOUT_TIP, "This is a paired comparison, and that is why it is sensitive", (
                Para(
                    "Comparing two accuracies computed separately throws away the fact that the two "
                    "models saw the same crops. Counting fixes and regressions keeps it: the crops "
                    "both models handle identically cancel out, and what remains is exactly the "
                    "evidence about the difference. It is the same logic as McNemar's test, whose "
                    "statistic is built from $F$ and $R$ alone."
                ),
            )),
            Callout(CALLOUT_PITFALL, "Only the crops both experiments scored", (
                Para(
                    "The comparison joins on the crop id, so a crop missing from either results CSV "
                    "is absent from all four buckets. If the two experiments were run on different "
                    "subsets, the $N$ here is the intersection, and it is not the $N$ either "
                    "experiment's own accuracy was computed over."
                ),
            )),
        ),
        see_also=("delta-confusion", "per-class-change", "rates-and-uncertainty", "slice-comparison"),
        keywords=("fix", "regression", "net", "paired", "mcnemar", "diff", "baseline", "candidate"),
    ),

    ManualPage(
        id="delta-confusion",
        title="The delta confusion matrix",
        summary=(
            "The candidate's confusion matrix minus the baseline's, cell by cell. It shows where the "
            "predictions moved rather than how many moved: which confusions were repaired, which were "
            "created, and whether an improvement on one class was paid for by another."
        ),
        shown_in="Compare tab (\"Where the change landed\")",
        blocks=(
            Equation(
                r"\Delta_{a,b} = M^{B}_{a,b} - M^{A}_{a,b}",
                where=(
                    (r"M^{A}", "the baseline's confusion matrix"),
                    (r"M^{B}", "the candidate's"),
                    (r"a, b", "true class, predicted class"),
                ),
            ),
            HowToRead((
                ("A positive diagonal cell", "the candidate gets more of this class right"),
                ("A negative diagonal cell", "it gets fewer right -- a class-level regression"),
                ("A negative off-diagonal cell", "a confusion that was repaired: fewer $a$ called $b$"),
                ("A positive off-diagonal cell", "a confusion that was created"),
                ("A row summing to zero", "the class's support is unchanged, as it must be -- only the distribution across columns moved"),
                ("Colour", "green for an improvement, red for a deterioration, whichever side of the diagonal the cell is on"),
            )),
            Para(
                "The three views above the matrix answer three different questions: the *net* view "
                "shows $\\Delta$ as above; the *fixes* view shows only the crops the candidate "
                "repaired, in the cell they used to occupy; the *regressions* view shows only the "
                "crops it broke, in the cell they moved to."
            ),
            Callout(CALLOUT_TIP, "The pattern to look for", (
                Para(
                    "A change concentrated in one symmetric pair of cells -- fewer $a$ called $b$, "
                    "fewer $b$ called $a$ -- is a genuine improvement in separating two classes. A "
                    "change concentrated in one *column* is the model deciding to predict that class "
                    "more often, which lifts its recall and lowers its precision and may or may not "
                    "be what you wanted."
                ),
            )),
        ),
        see_also=("fixes-regressions", "confusion-matrix", "per-class-change"),
        keywords=("delta", "difference matrix", "confusion delta", "net", "where changed"),
    ),

    ManualPage(
        id="per-class-change",
        title="Per-class fixes and regressions",
        summary=(
            "The same fix/regression counts, broken down by the crop's true class. A flat net can hide "
            "a model that traded one class for another, and this is the table that shows it."
        ),
        shown_in="Compare tab (per-class change table)",
        blocks=(
            Table(
                headers=("Column", "Meaning"),
                rows=(
                    ("support", "crops of this true class in the compared set"),
                    ("fixes", "crops of this class the candidate repaired"),
                    ("regressions", "crops of this class the candidate broke"),
                    ("net", "fixes minus regressions, for this class"),
                ),
                weights=(1, 4),
            ),
            Para(
                "Dividing the net by the support gives the change in that class's recall -- which is "
                "usually the number worth quoting, because 12 fixes on a class of 30 and 12 fixes on "
                "a class of 3000 are not the same event."
            ),
            Callout(CALLOUT_PITFALL, "The zero-sum trade", (
                Para(
                    "Two classes that are confusable often move together and in opposite directions: "
                    "the candidate leans towards one, gaining there and losing here. The overall net "
                    "is near zero and the table shows two large, opposite entries. Whether that is an "
                    "improvement depends entirely on which of the two classes costs more to get wrong "
                    "-- a question no metric in this app can answer for you."
                ),
            )),
        ),
        see_also=("fixes-regressions", "delta-confusion", "support-and-imbalance", "averaging"),
        keywords=("per class", "change", "trade", "class level regression"),
    ),

    ManualPage(
        id="experiment-groups",
        title="Experiment groups",
        summary=(
            "A group draws several experiments as one in the charts -- typically the checkpoints of one "
            "training run, shown as that run next to another. Its members share one color and one legend "
            "entry, the group's name. Nothing is merged or averaged: every member is still computed and "
            "drawn exactly as before, and every table keeps its own row."
        ),
        shown_in="Sources tab (\"Experiment groups\", and each experiment's Group column); the Metrics and "
                 "Calibration tabs (\"Draw experiment groups\")",
        blocks=(
            Heading("What a group changes"),
            HowToRead((
                ("Color", "every member of a group is drawn in the group's color -- the color its first "
                          "member had, unless you pick another in the group's color menu"),
                ("Legend", "one entry per group, under the group's name, however many of its experiments "
                           "are drawn"),
                ("Chart titles", "a chart drawn for one experiment (a reliability diagram) is titled with its "
                                 "group's name"),
                ("Lines and bars", "unchanged: the same curves and bars as without the group, at the same "
                                   "places, only painted and named differently"),
            ), title="In a chart"),
            Para(
                "Everything that is not a chart keeps naming each experiment by its own name: the "
                "Summary table, the experiment pickers, the confusion matrices, the report's tables, the "
                "MCP tools' answers. A group never renames its members, and renaming the group changes "
                "only what the charts call it."
            ),
            Heading("Turning them off"),
            Para(
                "\"Draw experiment groups\" -- in the experiment picker of the Metrics and Calibration "
                "tabs, and in the Sources tab's group card -- switches every chart between the groups and "
                "every experiment on its own, in one click. Off, each chart is exactly what it would be "
                "with no group at all; the groups, their names and colors are kept for when you turn it "
                "back on. The switch is saved with the workspace."
            ),
            Callout(CALLOUT_PITFALL, "No number in a grouped legend", (
                Para(
                    "The ROC / precision-recall and risk-coverage legends normally print a number per "
                    "experiment (AUC, AP, AURC). While groups are drawn they print none: one entry stands "
                    "for several curves, and one number for all of them would be the number of one of them "
                    "presented as the group's. Each experiment's number is in the tables, or with the "
                    "groups turned off."
                ),
            )),
            Heading("Order and selection"),
            Para(
                "In the Metrics tab's experiment picker, a group is a row of its own with its experiments "
                "under it. The group's arrows move it as a block, its box ticks or unticks all its "
                "experiments at once (half ticked when only some are shown), and its triangle folds it. "
                "Its experiments' arrows move them within the group. The members of a group always sit "
                "side by side in the experiment order, at the place of its first member -- that order is "
                "the one every table, legend and chart reads."
            ),
            Heading("Making groups"),
            Bullets((
                "In the Sources tab, pick a group in an experiment's Group column, or \"New group...\".",
                "\"Group by run\" makes one group per MLflow run from its experiments that are in no group "
                "yet -- for a run with at least two of them.",
                "When runs are loaded or added from MLflow, the runs dialog's \"Groups\" setting decides: "
                "one group per run (its checkpoints added together; the default), no group, or everything "
                "added at once in one new group. An experiment added later never joins an existing group "
                "by itself -- put it in one from its Group column.",
                "A group left with no experiment disappears; \"Ungroup\" dissolves one and keeps its "
                "experiments.",
            )),
            Callout(CALLOUT_TIP, "Each member keeps its own color", (
                Para(
                    "A color you gave an experiment is not lost when it joins a group: it comes back as "
                    "soon as the experiment leaves the group or the groups are turned off."
                ),
            )),
        ),
        see_also=("summary-table", "roc-auc", "risk-coverage", "fixes-regressions"),
        keywords=("group", "groups", "checkpoint", "checkpoints", "run", "legend", "color", "colour", "series"),
    ),
    ManualPage(
        id="several-experiments",
        title="Several experiments: what they share, where they part",
        summary=(
            "Two to eight experiments scored on the same crops: for each crop, which of them get it right. "
            "Counting the crops per pattern says which crops are hard for every model, which ones only one "
            "model gets right, and how far a perfect pick among the models could go."
        ),
        shown_in="Compare tab (\"Several experiments\")",
        blocks=(
            Heading("The pattern of a crop"),
            Para(
                "With N experiments, a crop's pattern is one character per experiment, in the order they are "
                "listed: 1 when that experiment predicts the crop's label, 0 when it does not. With three "
                "experiments, 101 is a crop the first and the third get right and the second gets wrong. "
                "There are at most 2^N patterns; the table lists the most frequent first, a filled dot for "
                "right and a ring for wrong -- an UpSet plot as a table, which stays readable where a Venn "
                "diagram stops past three sets."
            ),
            Heading("The four groups"),
            Table(
                headers=("Group", "Every experiment", "Read as"),
                rows=(
                    ("Right in all", "right", "the shared floor"),
                    ("Right in some", "some right, some wrong", "where the models differ"),
                    ("Wrong in all, same class", "wrong, all predicting the same class",
                     "the likeliest labelling errors"),
                    ("Wrong in all, different classes", "wrong, predicting different classes",
                     "genuinely hard or ambiguous crops"),
                ),
                weights=(3, 3, 3),
            ),
            Callout(CALLOUT_TIP, "Wrong in all, the same way", (
                Para(
                    "When independently trained models all make the same mistake on a crop, the model is "
                    "rarely the problem: the label often is. These crops are the first to review."
                ),
            )),
            Heading("What each experiment brings"),
            Para(
                "\"Only it right\" counts the crops one experiment gets right and every other one gets wrong: "
                "what it brings to the set. \"Only it wrong\" counts the reverse: what it costs. Two "
                "experiments with the same accuracy can differ entirely here."
            ),
            Equation(
                r"\mathrm{at\ least\ one\ right} = \frac{|\{i : \exists m,\ \hat{y}_{m,i} = y_i\}|}{N}",
                where=(
                    (r"\hat{y}_{m,i}", "the class experiment m predicts for crop i"),
                    (r"y_i", "the crop's label"),
                    (r"N", "crops every experiment covers"),
                ),
                note="The ceiling of a perfect pick among the experiments, crop by crop -- no real ensemble reaches it.",
            ),
            Para(
                "Beside it, the plurality vote: each crop gets the class most experiments predict (a tie goes "
                "to the class whose voters are the most confident in total). It is a first idea of what a "
                "plain ensemble of these models would do."
            ),
            Heading("Against a baseline, with intervals"),
            Para(
                "One experiment is the baseline. For every other one the table gives its change in accuracy, "
                "macro F1 and balanced accuracy, in points, with a 95% interval from a paired bootstrap: the "
                "crops are drawn again with replacement a few hundred times, and on each draw *every* "
                "experiment is scored on the same crops. The intervals of the candidates are then comparable "
                "with each other -- separate comparisons, each with its own draws, are not. A change is "
                "colored when its interval excludes 0."
            ),
            Para(
                "\"Not better\" is the share of draws where the candidate's macro F1 is not above the "
                "baseline's (a one-sided bootstrap p-value). \"Best\" is the share of draws where an "
                "experiment, the baseline included, has the highest macro F1 of all: 95% says the ranking is "
                "settled on these crops, 40% / 35% / 25% says it is not."
            ),
            Callout(CALLOUT_PITFALL, "The crops, not the training", (
                Para(
                    "The intervals measure the noise of which crops happen to be in the test set. A second "
                    "training of the same model would also move the numbers; the spread across the runs of an "
                    "experiment group measures that, and the uncertainty panel of the Metrics tab shows it."
                ),
            )),
            Heading("Shared errors"),
            Para(
                "The square table counts, for every pair of experiments, the crops both get wrong; its "
                "diagonal is each experiment's own errors. Two models whose errors mostly coincide add "
                "little to each other; two whose errors barely overlap are the pair worth combining."
            ),
            Callout(CALLOUT_PITFALL, "Only the crops every experiment scored", (
                Para(
                    "Like the two-experiment comparison, every number is computed on the crops all the "
                    "experiments cover; the others are counted and reported, never mixed in."
                ),
            )),
        ),
        see_also=("fixes-regressions", "per-class-change"),
        keywords=("several", "many", "multi", "upset", "venn", "pattern", "oracle", "ensemble", "vote",
                  "shared errors", "label error"),
    ),
)
