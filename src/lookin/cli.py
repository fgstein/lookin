"""Command-line entry point.

Mirrors the `mlflow ui` pattern: the package installs a `lookin` command,
and `lookin web` launches the browser interface.
"""
from __future__ import annotations

import argparse

from lookin import __version__


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="lookin",
        description="Lookin -- a visual explorer for deep-learning classification results.",
    )
    parser.add_argument("--version", action="version", version=f"lookin {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    web_parser = subparsers.add_parser("web", help="Launch the browser interface.")
    web_parser.add_argument("--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1).")
    web_parser.add_argument("--port", type=int, default=8560, help="Port to bind to (default: 8560).")
    web_parser.add_argument("--dataset", default=None, metavar="PATH",
                            help="Dataset CSV to load automatically in every new tab.")
    web_parser.add_argument(
        "--experiment", action="append", default=[], metavar="NAME=PATH", dest="experiments",
        help="Results CSV to load automatically on startup, as NAME=PATH. Repeatable for multiple "
             "experiments. Requires --dataset.",
    )
    web_parser.add_argument(
        "--library", default=None, metavar="PATH",
        help="Directory holding saved workspaces and views (default: ~/.config/lookin/library, or "
             "$LOOKIN_LIBRARY). Point it at a shared mount to open a colleague's workspace by id.",
    )
    web_parser.add_argument(
        "--public-url", default=None, metavar="URL",
        help="The address people open Lookin at, when it is not the one it binds (a port forward, a "
             "gateway): links handed out by the MCP endpoint start with it.",
    )
    web_parser.add_argument(
        "--trainhub-url", default=None, metavar="URL",
        help="A TrainHub server (e.g. http://trainhub.lab:8420): experiments made from an MLflow run it "
             "launched or lists get a badge that opens it there. Wins over $LOOKIN_TRAINHUB_URL and the "
             "Home page's setting; its token, if it has one, goes in $LOOKIN_TRAINHUB_TOKEN.",
    )
    web_parser.add_argument(
        "--cache-mb", type=int, default=None, metavar="MB",
        help="Memory the files read last may keep, so that going back to a workspace does not read its CSVs "
             "again (0: none). Wins over the Home page's setting; default 10240 MB (10 GB) or a quarter of the "
             "machine's memory, whichever is less.",
    )
    web_parser.add_argument(
        "--download-cache-gb", type=float, default=None, metavar="GB",
        help="Disk the files downloaded from MLflow may take: past it, the runs used least recently are "
             "deleted (never those of an open workspace) and downloaded again when needed. Wins over the "
             "Home page's setting; no limit by default.",
    )
    web_parser.add_argument(
        "--no-mcp", action="store_false", dest="mcp",
        help="Do not serve the MCP endpoint for AI agents (served at /mcp on the same port by default).",
    )
    web_parser.add_argument(
        "--mcp-read-only", action="store_true",
        help="Serve only the MCP tools that read: no workspace, snapshot, review decision or file "
             "is created, changed or deleted by an agent.",
    )

    scope = subparsers.add_parser(
        "scope-export",
        help="Write a results CSV back into the detection files Scope reads (as the Export to Scope tab).",
        description="Write a classifier's results back into a tree of Scope prediction files: the same files, "
                    "lines and boxes, with the results' class columns (and, with --mode reject, the score). "
                    "Nothing is written when anything would make a line lie, nor over an existing export.")
    scope.add_argument("--results", required=True, metavar="CSV", help="Results CSV: uuid + one score per class.")
    scope.add_argument("--pool", required=True, metavar="CSV",
                       help="Pool CSV: uuid, img, index, tlx, tly, brx, bry, score -- one row per detection.")
    scope.add_argument("--out-root", required=True, metavar="DIR", help="Folder the export is written under.")
    scope.add_argument("--name", required=True, help="Name of the export: its folder, and abspaths_<name>.txt.")
    scope.add_argument("--tree", default="", metavar="PATH",
                       help="The prediction files to transform: a folder, or a text list of them. Omit to "
                            "rebuild one file per image from the pool.")
    scope.add_argument("--extension", default=".out", help="Extension of the prediction files (default: .out).")
    scope.add_argument("--mode", choices=("classes_only", "reject"), default="classes_only",
                       help="classes_only: the score stays the detector's. reject: score = detector score x "
                            "(1 - P(background)), a soft rejection (default: classes_only).")
    scope.add_argument("--background", default="", metavar="A,B",
                       help="Classes that mean 'no object', comma separated.")
    scope.add_argument("--class-map", default="", metavar="CSV",
                       help="class,out_class CSV; out_class 'background' marks a background class.")
    scope.add_argument("--rule", default="", metavar="JSON",
                       help="A decision rule to apply first: the Decision Rule tab's 'Export JSON'.")
    scope.add_argument("--id-column", default="uuid", help="Id column of the results and the pool (default: uuid).")
    scope.add_argument("--split", default="", metavar="COLUMN=VALUE", help="Keep only these pool rows.")
    scope.add_argument("--decimals", type=int, default=4, help="Decimals of the written scores (default: 4).")
    scope.add_argument("--abspaths-prefix", default="", metavar="ROOT",
                       help="Root written in the file list instead of --out-root.")
    scope.add_argument("--check", action="store_true", help="Check and report only: write nothing.")

    args = parser.parse_args(argv)

    if args.command == "scope-export":
        raise SystemExit(_scope_export(args, parser))

    if args.command == "web":
        if args.experiments and not args.dataset:
            parser.error("--experiment requires --dataset to also be set.")
        experiments = []
        for spec in args.experiments:
            if "=" not in spec:
                parser.error(f"--experiment must be NAME=PATH, got {spec!r}")
            name, path = spec.split("=", 1)
            experiments.append((name, path))

        from lookin.web.server import run_web  # deferred: keep `lookin --help` fast and dependency-light
        run_web(host=args.host, port=args.port, dataset=args.dataset, experiments=experiments,
                library_dir=args.library, enable_mcp=args.mcp, mcp_read_only=args.mcp_read_only,
                public_url=args.public_url, trainhub_url=args.trainhub_url, cache_mb=args.cache_mb,
                download_cache_gb=args.download_cache_gb)
    else:
        parser.print_help()


def _scope_export(args, parser) -> int:
    """`lookin scope-export`: 0 written (or checked) cleanly, 1 refused,
    2 written but the check after writing found problems."""
    import sys

    from lookin.core import detection_export as de

    split_column, split_value = "", ""
    if args.split:
        if "=" not in args.split:
            parser.error("--split must be COLUMN=VALUE")
        split_column, split_value = args.split.split("=", 1)
    targets, background = {}, [b.strip() for b in args.background.split(",") if b.strip()]
    try:
        if args.class_map:
            targets, from_file = de.read_mapping_csv(args.class_map)
            background = sorted(set(background) | set(from_file))
        spec = de.ExportSpec(pool_path=args.pool, out_root=args.out_root, name=args.name, tree_path=args.tree,
                             extension=args.extension, id_column=args.id_column, split_column=split_column,
                             split_value=split_value, mode=args.mode, background=tuple(background),
                             targets=targets, decimals=args.decimals, abspaths_prefix=args.abspaths_prefix)
        plan, result = de.export_results_csv(args.results, spec, args.rule, uuid_col=args.id_column,
                                             write=not args.check)
    except ValueError as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 1

    def say(text: str = "") -> None:
        print(text, file=sys.stderr)

    say(f"score: {de.score_meaning(spec.mode)}")
    if plan.columns:
        say(f"class columns: {', '.join(plan.columns)}")
    for name, value in plan.counts.items():
        say(f"  {name:<40} {value:,}")
    for warning in plan.warnings:
        say(f"warning: {warning}")
    for note in plan.notes:
        say(f"note: {note}")
    if plan.blocking:
        for reason in plan.blocking:
            say(f"error: {reason}")
        say("Nothing was written.")
        return 1
    if result is None:
        say(f"Check only: would write {plan.folder} and {plan.list_path}.")
        return 0
    say(f"wrote {result.files:,} file(s), {result.lines:,} line(s) under {result.folder}")
    say(f"wrote {result.list_path}")
    if result.rounding_ties:
        say(f"warning: {result.rounding_ties:,} line(s) have two class columns equal once rounded; Scope takes the "
            f"first. Use more --decimals to separate them.")
    if not result.verified:
        for problem in result.problems:
            say(f"error after writing: {problem}")
        return 2
    return 0


if __name__ == "__main__":
    main()
