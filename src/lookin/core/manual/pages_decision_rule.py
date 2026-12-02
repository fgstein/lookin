"""Chapter: changing the decision itself -- one bias per class before the argmax."""
from __future__ import annotations

from lookin.core.manual.model import (
    Bullets, Callout, Equation, Heading, HowToRead, ManualPage, Para, Table,
    CALLOUT_EXAMPLE, CALLOUT_PITFALL, CALLOUT_TIP, CALLOUT_WARNING,
)

CHAPTER = ("decision-rule", "Decision rule")

PAGES = (
    ManualPage(
        id="decision-rule",
        title="One bias per class before the argmax",
        summary=(
            "A multiclass model decides by taking the class with the highest score. Adding a bias to each "
            "class's log-score before that argmax is the multiclass form of moving a threshold: every crop "
            "still gets exactly one class, so -- unlike a one-vs-rest threshold per class -- the rule can be "
            "deployed. The Decision Rule tab finds the biases that maximise a metric, or lets you type them."
        ),
        shown_in="Decision Rule tab",
        blocks=(
            Heading("The rule"),
            Equation(
                r"\hat{y} = \arg\max_c \; \left( \log p_c + b_c \right)",
                where=(
                    (r"p_c", "the score of class $c$ -- a probability when the rows sum to 1"),
                    (r"b_c", "the bias of class $c$, in log-score units"),
                ),
                note="When the scores are raw logits, the bias is added to the logit itself. Scores in [0, 1] that do not sum to 1 (independent sigmoids) are refused.",
            ),
            Para(
                "It is the same as weighting each probability: $\\arg\\max_c\\, w_c\\, p_c$ with "
                "$w_c = e^{b_c}$. A bias of $+0.7$ roughly doubles how much class $c$ is favoured; "
                "$-0.7$ halves it. Every bias at 0 is the plain argmax."
            ),
            Heading("Why a bias on the log-scores"),
            Para(
                "It is exactly what the same network would do with $b$ added to the bias of its last layer: "
                "its scores would become $\\mathrm{softmax}(\\log p + b)$, i.e. $p_c\\, e^{b_c}$ renormalised. "
                "That is what *Apply to the workspace* writes, so every tab reads the experiment as if it had "
                "been trained that way -- confidence, calibration and ranking metrics included."
            ),
            Para(
                "For F1, the theoretically best rule weighs *and* shifts each calibrated probability "
                "($\\arg\\max_c\\, a_c p_c - d_c$). No network outputs that, so it could not be applied as if "
                "native; the bias on the log-scores is the part of it a network can carry."
            ),
            Heading("Only defined up to a constant"),
            Para(
                "Adding the same number to every bias changes no decision. One class is therefore kept at 0: "
                "any class you lock at 0, or else the class with the most tuning rows. Only differences "
                "between biases mean something."
            ),
            Heading("What is maximised"),
            Table(
                headers=("Objective", "Counts", "Subset of classes"),
                rows=(
                    ("Macro F1", "every counted class once", "yes: tick *In objective*"),
                    ("Weighted F1", "every counted class by its rows", "yes"),
                    ("Balanced accuracy", "the mean recall of every class", "no -- see below"),
                ),
                weights=(3, 4, 3),
            ),
            Para(
                "Leaving a class out of an F1 objective says you do not need it to perform: the fit may then "
                "give it away, and the tab flags it when its F1 drops. Balanced accuracy is never restricted: a "
                "recall never pays for a false positive, so over a subset of classes its best is to predict "
                "those classes everywhere."
            ),
            Heading("How the biases are found"),
            Para(
                "One class at a time, the others fixed: a crop goes to class $c$ exactly when $b_c$ exceeds "
                "$\\max_{k \\neq c}(\\log p_k + b_k) - \\log p_c$. Sorting those thresholds gives the objective "
                "for every value of $b_c$ at once, and the best one is kept. Once no single bias helps, the same "
                "exact search is run on a common shift of two classes' biases: two classes confused with each "
                "other often gain together at a third one's expense while neither gains alone. The search "
                "alternates the two moves until neither helps."
            ),
            Para(
                "It is run from several starting points -- every bias at 0, the class prior "
                "($b_c = -\\log \\pi_c$, which undoes the advantage the training frequencies give the big "
                "classes) and, with few classes, a few random points -- and the best end point is kept."
            ),
            Callout(CALLOUT_WARNING, "The best point found, not a proof", (
                Para(
                    "The objective is a step function of the biases with several peaks, so no search short of "
                    "trying every combination proves it found the highest. Checked against such an exhaustive "
                    "search on 3 and 4 classes, including the hard case of imbalanced classes confused with each "
                    "other, it reached the optimum in every case tried; one class at a time alone missed up to "
                    "0.13 of macro F1 there."
                ),
            )),
            HowToRead((
                ("Tuning rows", "how many rows of the class the biases were fitted on -- under a few dozen, its bias is a guess"),
                ("In objective", "whether the class's F1 counts in what is maximised"),
                ("Lock at 0", "the class's bias stays 0; the others still move around it"),
                ("Bias", "typed by hand or fitted; every change is scored at once"),
                ("F1 before / after", "on the evaluated rows, plain argmax and with the biases"),
            )),
            Callout(CALLOUT_TIP, "Reading the result", (
                Bullets((
                    "Large gains on small classes and small losses on a big one is the usual shape: the argmax favours classes the training set had plenty of.",
                    "A gain on the tuning rows that does not survive on the evaluated rows is overfitting: the classes involved have too few rows to set a bias.",
                    "Compare with the one-vs-rest F1-max: it is the ceiling of each class's score taken alone, which no rule giving every crop one class can reach.",
                )),
            )),
        ),
        see_also=("decision-rule-pools", "decision-rule-curve", "f1-max", "f1", "per-class-thresholds"),
        keywords=("bias", "logit adjustment", "class prior", "weighted argmax", "decision rule", "threshold"),
    ),

    ManualPage(
        id="decision-rule-pools",
        title="Tuning rows and evaluated rows",
        summary=(
            "Biases fitted on some rows and measured on the same rows look better than they are. The "
            "Decision Rule tab tunes on the validation rows of the dataset CSV by default and measures on the "
            "evaluated rows -- the ones every other tab uses -- after checking that no row is in both."
        ),
        shown_in="Decision Rule tab (\"Tuning rows\")",
        blocks=(
            Heading("Where the validation rows come from"),
            Para(
                "The dataset CSV is normally loaded through a row filter (Sources: keep only rows where "
                "*split* is *test*), so the other splits are not in memory. The tab reads the rows where the "
                "chosen column has the chosen value (*split* = *val* by default) from the same file, and takes "
                "the experiment's predictions on them from its results CSV. The other tabs never see them."
            ),
            Bullets((
                "No prediction for any validation row: the results CSV covers only the evaluated rows. Run the model on the validation rows and add them to the same results CSV.",
                "Predictions for some of them: the biases are tuned on those that have one, and the tab says how many are missing.",
                "A uuid both among the validation rows and the evaluated rows: refused, since the rule would then be scored on rows it was fitted to.",
            )),
            Heading("Tuning on the evaluated rows"),
            Para(
                "Allowed, because it is useful to explore what a rule can do, but every number measured "
                "afterwards is optimistic. The tab says so in red, and after a fit estimates by how much: it "
                "fits on one half of the rows (class by class), scores the other half, and the other way round."
            ),
            Equation(
                r"\mathrm{optimism} \approx J_{\mathrm{in\ sample}} - J_{\mathrm{held\ out}}",
                where=((r"J", "the objective, e.g. the macro F1"),),
                note="The held-out value is what to expect of these biases on new rows.",
            ),
            Callout(CALLOUT_PITFALL, "Applied after tuning on the evaluated rows", (
                Para(
                    "Applying such a rule to the workspace makes every tab show numbers measured on the rows "
                    "the rule was fitted to. The experiment then carries a red *tuned on test* badge everywhere, "
                    "and the top bar says so on every tab."
                ),
            )),
        ),
        see_also=("decision-rule", "rates-and-uncertainty"),
        keywords=("validation", "val split", "test split", "overfitting", "optimism", "cross-fitting", "held out"),
    ),

    ManualPage(
        id="decision-rule-curve",
        title="One class, every bias: the deployable precision-recall curve",
        summary=(
            "With every other bias fixed, sweeping one class's bias from very negative to very positive moves "
            "its precision and recall along a curve -- the precision-recall curve of a rule that gives every "
            "crop one class. Drawn over the one-vs-rest curve of the same class, it shows what the "
            "single-class constraint costs."
        ),
        shown_in="Decision Rule tab (\"One class, every bias\")",
        blocks=(
            Heading("The two curves"),
            Para(
                "The dashed curve ranks the crops by the class's own score alone, as the Metrics tab does: a "
                "crop can be counted for this class and for another at the same time. The solid curve is the "
                "argmax with this class's bias swept: a crop goes to the class only when the class beats every "
                "other one, biases included."
            ),
            Equation(
                r"c \;\mathrm{wins\ crop}\ i \;\Leftrightarrow\; b_c > \max_{k \neq c} (\log p_{ik} + b_k) - \log p_{ic}",
                note="Each crop has one such threshold: sorting them draws the whole solid curve.",
            ),
            HowToRead((
                ("The solid curve", "every operating point this class can be moved to, the other biases as set"),
                ("The dashed curve", "one-vs-rest on the class's own score: a reference no single-label rule reaches"),
                ("The open circle", "the plain argmax, every bias at 0"),
                ("The filled dot", "the biases as they are now"),
                ("The grey curves", "iso-F1 lines: the highest one the solid curve touches is the best F1 this bias can give"),
                ("Right panel", "the class's F1, and the objective, against its bias -- a flat top means the bias is robust, a spike that it is fragile"),
            )),
            Callout(CALLOUT_EXAMPLE, "Reading the gap", (
                Para(
                    "When the solid curve sits close to the dashed one, the other classes rarely compete for "
                    "this class's crops and the bias can reach almost what the score allows. A wide gap means "
                    "its crops are disputed with other classes: moving its bias trades its errors against theirs."
                ),
            )),
        ),
        see_also=("decision-rule", "pr-auc", "f1-max", "one-vs-rest"),
        keywords=("sweep", "bias curve", "argmax curve", "operating point"),
    ),

    ManualPage(
        id="decision-rule-many",
        title="One method, every experiment",
        summary=(
            "A decision rule's biases belong to one network: they correct the priors that network learned. "
            "What carries over to another experiment is the method -- which rows to tune on, what to "
            "maximise, which classes count or stay at 0 -- fitted again on that experiment's own rows."
        ),
        shown_in="Decision Rule tab (\"Same method, other experiments\"), Sources tab (\"Decision rule on every experiment\"), Metrics tab (\"Decision rules\")",
        blocks=(
            Heading("What is shared and what is not"),
            Para(
                "The method is the settings at the top of the tab: the tuning rows (a validation split, or the "
                "evaluated rows themselves), the objective, the classes left out of it, the classes locked at 0 "
                "and the largest bias allowed. Fitting it to an experiment runs the same search as Compute, on "
                "that experiment's scores: two networks with different priors get different biases. A class "
                "named in the method that an experiment does not have is ignored for that experiment."
            ),
            Heading("The workspace's method"),
            Para(
                "A workspace keeps one method. \"Save as the workspace's method\" sets it, and so does fitting "
                "it to ticked experiments. With \"Decision rule on every experiment\" ticked in the Sources tab, "
                "it is fitted and applied to every experiment loaded with no rule of its own, and to each one "
                "added later. Unticking it applies nothing more; the rules already applied stay until reverted."
            ),
            Heading("Comparing with and without"),
            Para(
                "The Metrics tab's \"Decision rules\" switch reads every experiment with its rule (as applied), "
                "with its scores as they are (plain argmax), or both: then an experiment with a rule appears "
                "twice, its plain-argmax row drawn in a lighter shade of its color, so every experiment and its "
                "rule share one table and one chart."
            ),
            Callout(CALLOUT_WARNING, "Tuned on the evaluated rows", (
                Para(
                    "A method tuned on the evaluated rows makes every experiment's numbers optimistic, each by "
                    "its own amount: comparing two such experiments compares how well each one overfits its "
                    "biases as much as how good each one is. Tune on validation rows to compare."
                ),
            )),
        ),
        see_also=("decision-rule", "decision-rule-pools"),
        keywords=("apply to all", "batch", "several experiments", "method", "on load", "with and without"),
    ),
    ManualPage(
        id="decision-rule-out",
        title="Classes out of the decision",
        summary=(
            "A background class -- \"nothing here\", a false alarm -- can be put out of the decision: the rule "
            "then never predicts it and decides among the other classes only. It is what a consumer that only "
            "reads the object classes does, so a rule meant for it should be tuned and measured that way."
        ),
        shown_in="Decision Rule tab (\"Out of the decision\" column, \"On the evaluated rows\"), Export to Scope tab",
        blocks=(
            Heading("What it does"),
            Equation(
                r"\hat{y} = \arg\max_{c \notin B} \; \left( \log p_c + b_c \right)",
                where=(
                    (r"B", "the classes out of the decision"),
                    (r"b_c", "the bias of class $c$; a class of $B$ has none"),
                ),
                note="Equivalently, every class of B gets a bias of minus infinity.",
            ),
            Para(
                "The scores the workspace then reads are $\\mathrm{softmax}(\\log p + b)$ with $b_c = -\\infty$ on "
                "$B$: the classes of $B$ get 0 and the others are renormalised to sum to 1. A detection the network "
                "found empty is thus named after its most likely object class."
            ),
            Heading("Which rows are counted"),
            Para(
                "A crop labelled with a class of $B$ has no right answer among the other classes. Those rows are "
                "left out of the tuning and out of both columns of \"On the evaluated rows\" -- the plain argmax is "
                "measured on the same rows, so the two stay comparable. The other tabs still count them once the "
                "rule is applied, as errors of their class."
            ),
            Callout(CALLOUT_TIP, "Why not just leave the background in", (
                Para(
                    "Biases tuned with the background in the decision are partly spent beating it: a bias that "
                    "lets a rare class win over background on ambiguous crops also takes crops from the other "
                    "classes once the background is gone. Tuned out of the decision, the biases only arbitrate "
                    "between the classes that will be delivered."
                ),
            )),
        ),
        see_also=("decision-rule", "scope-export-modes"),
        keywords=("background", "false alarm", "reject", "out of the decision", "negative class", "objects only"),
    ),
    ManualPage(
        id="decision-rule-support",
        title="Scores from a support set: k nearest neighbours and class means",
        summary=(
            "Instead of the network's own head -- typically the cosine of an embedding with one prototype per "
            "class -- a support-based rule scores a crop from labelled examples: the training rows, say, read "
            "with their embeddings. It is recomputed from the experiment's embeddings sidecar, and the biases "
            "of the tab are then added to its scores like to the network's."
        ),
        shown_in="Decision Rule tab (\"Scores the rule starts from\")",
        blocks=(
            Heading("The support"),
            Para(
                "The support rows are the rows of the dataset CSV whose split column holds the values you name "
                "(*train* by default; several values are separated by commas, e.g. *train, val*), read through "
                "the review overlay when it is on, with their embeddings from the experiment's sidecar. Rows "
                "with no embedding, or with a label that has no score column, are left out and counted. Every "
                "similarity is the cosine of L2-normalised embeddings."
            ),
            Heading("The four rules"),
            Para("k nearest neighbours: the $k$ most similar support rows vote, the closest weighing most."),
            Equation(
                r"v_c(x) = \sum_{j \in N_k(x),\, y_j = c} \exp\left(\frac{s_j - s_1}{\tau}\right)",
                where=(
                    (r"N_k(x)", "the $k$ support rows most similar to $x$, $s_1 \\geq s_2 \\geq \\ldots$ their cosines"),
                    (r"\tau", "the temperature: small, the nearest row decides; large, every neighbour counts the same"),
                ),
            ),
            Equation(
                r"p_c(x) = \frac{v_c(x) / n_c}{\sum_{c'} v_{c'}(x) / n_{c'}}",
                where=((r"n_c", "the support rows of class $c$ -- only with *Balanced*; otherwise every $n_c = 1$"),),
                note="Balanced: a class does not win by being everywhere in the support.",
            ),
            Para(
                "Model + k nearest neighbours: the network's own probabilities (the softmax of its logits, or "
                "its probabilities as read) mixed with the vote."
            ),
            Equation(r"p_c(x) = \alpha\, p^{\mathrm{model}}_c(x) + (1 - \alpha)\, p^{\mathrm{knn}}_c(x)"),
            Para(
                "Nearest class mean: one centre per class, the normalised mean $\\mu_c$ of its support rows. "
                "Nearest sub-centre: $K$ k-means centres $v_{c1} \\ldots v_{cK}$ per class, the class scoring "
                "its closest one -- one prototype per mode of the class rather than one per class."
            ),
            Equation(r"p_c(x) = \mathrm{softmax}_c \left( \frac{\cos(x, \mu_c)}{\tau} \right)"),
            Equation(r"p_c(x) = \mathrm{softmax}_c \left( \max_k \frac{\cos(x, v_{ck})}{\tau} \right)"),
            Para(
                "Every rule ends mixed with a little of the uniform distribution, so every score is positive "
                "and a bias can still reach a class no neighbour voted for:"
            ),
            Equation(r"p_c \leftarrow (1 - \epsilon)\, p_c + \frac{\epsilon}{C}, \quad \epsilon = 0.001"),
            Heading("A row is never its own neighbour"),
            Para(
                "A row that is both scored and in the support is scored without itself: left out of its "
                "neighbours, and out of its own class's mean. So the support may include the tuning rows -- "
                "support *train, val* tuned on *val* is a leave-one-out cross-validation of the rule. The "
                "k-means sub-centres are the exception: they are fitted with every support row, so a tuning row "
                "in the support makes that rule's tuning objective slightly optimistic, and the tab says so."
            ),
            Para(
                "The support may never share a row with the evaluated rows: their labels would vote for each "
                "other. That is refused, as is a rule when an evaluated or tuning row has no embedding -- the "
                "rule cannot score it, and nothing is guessed in its place."
            ),
            Heading("Tuning, comparing"),
            Para(
                "*Tune on the tuning rows* tries a grid of settings and keeps the one whose plain argmax "
                "maximises the objective of the tab on the tuning rows; ties go to the lower log-loss. For the "
                "two centre rules the temperature changes no decision, only the probabilities, so it is chosen "
                "on the log-loss alone: what makes their confidence and calibration meaningful."
            ),
            Table(
                headers=("Rule", "Grid"),
                rows=(
                    ("k nearest neighbours", "k in 1, 5, 10, 20, 50, 100; tau in 0.02, 0.05, 0.1, 0.2, 1; balanced or not"),
                    ("Model + k nearest neighbours", "the same, and alpha in 0.25, 0.5, 0.75"),
                    ("Nearest class mean, sub-centre", "tau in 0.01 to 1; the number of centres is kept as typed"),
                ),
                weights=(3, 7),
            ),
            Para(
                "*Compare the rules* tunes every rule on the same support and scores each on the evaluated "
                "rows, beside the network's own scores -- the nearest class mean is the baseline to beat: a "
                "k-NN that does no better than it adds nothing a prototype does not. *Use* switches the tab to "
                "a row's rule."
            ),
            Callout(CALLOUT_TIP, "Applied to the workspace", (
                Para(
                    "Every tab then reads the experiment with the rule's probabilities: its confidence is the "
                    "share of the (weighted) vote, so the Confidence tab's abstention -- refusing to answer "
                    "below a confidence -- is a k-NN with rejection. The workspace stores the settings, not the "
                    "scores: they are computed again from the embeddings when it opens."
                ),
            )),
            Callout(CALLOUT_WARNING, "Not what the network outputs", (
                Para(
                    "A bias can be carried by the network's last layer; a support rule cannot. Deploying it "
                    "means shipping the support's embeddings with the model and searching them for every crop."
                ),
            )),
        ),
        see_also=("decision-rule-support-collapse", "decision-rule", "decision-rule-pools"),
        keywords=("knn", "k-nn", "nearest neighbours", "support", "gallery", "class mean", "ncm", "subcenter",
                  "prototype", "leave-one-out", "non-parametric"),
    ),

    ManualPage(
        id="decision-rule-support-collapse",
        title="A support pulled onto its class centres",
        summary=(
            "Training pulls the rows a network learned from onto their class centre -- strongly so with a "
            "margin loss such as ArcFace. Those rows then make a poor support: their votes say little more than "
            "the class mean, and they sit where new crops rarely do."
        ),
        shown_in="Decision Rule tab (\"Check the support\")",
        blocks=(
            Heading("What is measured"),
            Equation(
                r"m = \frac{1}{n} \sum_i \cos\left(x_i, \mu_{y_i}^{(-i)}\right)",
                where=((r"\mu_{y_i}^{(-i)}", "the support mean of the row's own class, the row itself left out"),),
                note="For the support rows, then for the tuning and the evaluated rows.",
            ),
            Para(
                "The tab flags a support whose rows sit more than 0.05 closer to their class mean than the "
                "evaluated rows do. On the training rows of a network trained to convergence the gap can be "
                "large: the network separated them, by construction, better than it separates anything else."
            ),
            Callout(CALLOUT_TIP, "What to do about it", (
                Bullets((
                    "Use rows the network did not train on as support -- the validation split, or labelled rows of the domain you deploy on -- and tune on part of them: support *val* is then tuned leave-one-out on *val*.",
                    "Compare with the nearest class mean on the same support: when the k-NN does no better, the support is collapsed or the classes are unimodal.",
                    "The comparison is the test, not the gap: a tight support that still beats the class mean is a good one.",
                )),
            )),
        ),
        see_also=("decision-rule-support", "decision-rule-pools"),
        keywords=("neural collapse", "overfitting", "train features", "compactness", "support"),
    ),
)
