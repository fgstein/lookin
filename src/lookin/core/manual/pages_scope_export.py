"""Chapter: writing an experiment's decisions back into Scope's detection files."""
from __future__ import annotations

from lookin.core.manual.model import (
    Bullets, Callout, Equation, Heading, ManualPage, Para, Table,
    CALLOUT_EXAMPLE, CALLOUT_WARNING,
)

CHAPTER = ("scope-export", "Export to Scope")

PAGES = (
    ManualPage(
        id="scope-export",
        title="Export to Scope",
        summary=(
            "A detector wrote one prediction file per image; its detections were cropped and classified, and "
            "Lookin holds those classifications as an experiment. The export writes the same files again, the "
            "same lines in the same order, with the experiment's class columns in place of the detector's -- "
            "so that Scope, which names each box after its highest class column, reads Lookin's decision."
        ),
        shown_in="Export to Scope tab",
        blocks=(
            Heading("What is written"),
            Bullets((
                "One file per image, in the folder named after the export, mirroring the tree it transforms.",
                "Every line keeps its box exactly as the source wrote it; the class columns are replaced, and "
                "the score too when rejection is allowed.",
                "abspaths_<name>.txt beside the folder: the written files, in the order of the source list.",
                "SOURCE.md and class_mapping.csv in the folder: where the tree comes from -- experiment, decision "
                "rule, mode, mapping -- and how to read its columns.",
            )),
            Heading("Check, then write"),
            Para(
                "Check reads and joins everything and writes nothing: it lists every reason the export cannot be "
                "written, the warnings, the counts, and the decisions as the rule makes them beside the ones Scope "
                "will read. Write is offered only after a check of the very same settings found nothing blocking. "
                "The files are written to a temporary folder renamed into place once complete, then read back: "
                "the same header everywhere, the same number of lines as their source, the same boxes, and the "
                "class Scope reads equal to the one planned."
            ),
            Callout(CALLOUT_WARNING, "Never overwritten", (
                Para(
                    "An export whose folder or file list already exists is refused, with the path: a delivered "
                    "tree is never overwritten, so a comparison made with it can always be replayed. Choose "
                    "another name, or move the old one away yourself."
                ),
            )),
            Heading("The decision that is written"),
            Para(
                "The experiment is written as every tab reads it: with its decision rule when one is applied. "
                "Logits are turned into probabilities with a softmax; scores in [0, 1] whose rows do not sum to 1 "
                "are refused, since no background probability can be read from them."
            ),
        ),
        see_also=("scope-export-inputs", "scope-export-classes", "scope-export-modes", "decision-rule"),
        keywords=("scope", "export", ".out", ".pred", "detection", "prediction files", "deliver", "abspaths"),
    ),
    ManualPage(
        id="scope-export-inputs",
        title="The detections to transform",
        summary=(
            "A prediction file carries no id, and none can be derived from it: the pool CSV, written when the "
            "crops were cut, is what says which crop each line is. The tree of prediction files is the product "
            "to transform; without one, the files are rebuilt from the pool."
        ),
        shown_in="Export to Scope tab (\"Detections\")",
        blocks=(
            Heading("The pool CSV"),
            Table(
                headers=("Column", "What it holds"),
                rows=(
                    ("uuid (or the id column given)", "the crop's id: the experiment's results use the same"),
                    ("img", "the image the detection is in (a path; its extension does not matter)"),
                    ("index", "the line of the detection in its image's file: 0 is the first after the header"),
                    ("tlx, tly, brx, bry", "the box, checked against the file's"),
                    ("score", "the detector's score"),
                ),
            ),
            Heading("The prediction files"),
            Para(
                "A folder (every file with the extension under it) or a text list of their paths (its order is "
                "kept: it is the order the consumer reads them in). A file may be named after its image with or "
                "without the image's extension (img_001.out, img_001.png.out). A pool may name its images by a "
                "shorter path than the tree's: a pool image matches the file whose path ends with it."
            ),
            Heading("What stops the export"),
            Bullets((
                "A detection of the pool with no prediction in the experiment.",
                "A line of a file with no row in the pool (no id, so no prediction).",
                "A pool box that differs from the file's at the same line (text, or numbers 1e-4 apart).",
                "An id or a line that appears twice; an image of the pool with no file, or with several.",
            )),
            Para(
                "Predictions of the experiment that are not detections of the pool (another split) are simply not "
                "written, and counted."
            ),
        ),
        see_also=("scope-export",),
        keywords=("pool", "uuid", "index", "join", "tree", "list", "abspaths"),
    ),
    ManualPage(
        id="scope-export-classes",
        title="Background classes and the class mapping",
        summary=(
            "Each class of the model is either background -- it means there is no object, and is never written "
            "as a column -- or written in an output class. Classes written in the same output class have their "
            "probabilities summed."
        ),
        shown_in="Export to Scope tab (\"Classes\")",
        blocks=(
            Heading("Fusing classes"),
            Equation(
                r"q_k = \sum_{c \,\to\, k} p_c",
                where=(
                    (r"p_c", "the probability of model class $c$, after the decision rule"),
                    (r"q_k", "the column of output class $k$"),
                ),
                note="The mass the model put on two fine classes is the mass of the coarse class they make.",
            ),
            Para(
                "Scope reads the highest output column. Where the best single fine class belongs to one output "
                "class but two fine classes of another sum higher, Scope reads the other: the check counts those "
                "detections and says so. That is what fusing means; it is shown so it is not a surprise."
            ),
            Heading("The mapping file"),
            Para(
                "A CSV with a class,out_class header, one row per model class; an out_class of background marks a "
                "background class. Loading one sets the table; a class it does not name keeps its own name. The "
                "mapping used is written into every export as class_mapping.csv."
            ),
            Callout(CALLOUT_EXAMPLE, "A mapping", (
                Table(
                    headers=("class", "out_class"),
                    rows=(("sedan", "small"), ("truck", "big"), ("tank", "armed"), ("sky", "background")),
                ),
            )),
        ),
        see_also=("scope-export-modes", "decision-rule-out"),
        keywords=("mapping", "fusion", "fuse", "background", "class map", "out_class"),
    ),
    ManualPage(
        id="scope-export-modes",
        title="Classes only, or rejection allowed",
        summary=(
            "Whether the classifier may say \"there is no object here\". In classes only, the detector decides "
            "what is an object and the classifier only names it. With rejection allowed, the background "
            "probability lowers the detection's score, so Scope's confidence threshold can drop it."
        ),
        shown_in="Export to Scope tab (\"Mode\")",
        blocks=(
            Heading("Classes only"),
            Equation(
                r"q_k' = \frac{q_k}{\sum_j q_j}",
                where=((r"q_k", "the output columns, background left out"),),
                note="score is the detector's, untouched: no detection is lost.",
            ),
            Para(
                "Background classes are out of the decision: Scope reads the best object class. If the applied "
                "rule was tuned with the background in the decision, the check says so, and shows the decisions "
                "as the rule makes them beside the ones delivered; put the background classes out of the decision "
                "in the Decision Rule tab to tune the rule for this delivery."
            ),
            Heading("Rejection allowed"),
            Equation(
                r"\mathrm{score}' = \mathrm{score} \times \left( 1 - P(\mathrm{background}) \right)",
                where=((r"P(\mathrm{background})", "the summed probability of the background classes"),),
                note="The class columns are written as they are: they sum to 1 - P(background).",
            ),
            Callout(CALLOUT_WARNING, "The rejection is soft", (
                Para(
                    "No line is removed. A detection the classifier finds empty gets a lower score, and only "
                    "Scope's confidence threshold drops it. A box whose background probability is the highest "
                    "class is not necessarily below the threshold: with P(background) = 0.4 against three classes "
                    "at 0.2, the background wins the argmax but the score is only multiplied by 0.6."
                ),
            )),
            Para(
                "The score then mixes two measurements, the detector's and the classifier's: curves Scope draws "
                "over it are those of the pair, not of the detector."
            ),
        ),
        see_also=("scope-export-classes", "decision-rule-out"),
        keywords=("reject", "rejection", "background", "score", "threshold", "classes only", "objectness"),
    ),
)
