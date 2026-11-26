import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
PACKAGES = ("e1", "e2", "e3", "e3_oot", "e4", "e4_oot", "e5")
MACHINES = ("laptop", "pc")
RESUMABLE = ("e2", "e4")
DESCRIPTION = (
    "Extension analyses E1 to E5 (rules in config/extension.yaml, decided in D37; every table "
    "carries the status line 'extension analysis, rules written after the headline, ladder, "
    "sensitivity and out-of-time results were read'). --plan prints the config and the unit "
    "counts and reads no data; with --package e1 it counts, per form, the Full complete-case rows "
    "with a used band at or below 0 or B4 + B3 at or below 0 (band columns only), and with "
    "--package e2 it lists the names and types of the R best hyperparameters (no values, no "
    "scores). --check-only hashes every input, checks the done markers, the row counts from the "
    "summaries and the split files and the release files, and prints one digest and the tag "
    "lines with the values now; it parses no prediction file and no target value, writes "
    "nothing, needs --run-real for real data but no tag; on a machine without the out-of-time "
    "run folder it prints 'not on this machine' for that part. --run runs one package: it needs "
    "--run-real, --machine (e1, e2 and e4 only on the laptop, e3_oot and e4_oot only on the pc), "
    "a clean tree at the annotated tag frozen-extension-v1 whose message lines equal the values "
    "now, the configured out dir and a new ledger, written before the first prediction, target "
    "value or out-of-time file of the package is parsed. --resume continues e2 or e4 after a "
    "crash. e4_oot needs --e4-sha256, the value printed by the e4 run. A run prints counts, file "
    "names and hashes only."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="print the config and the unit counts")
    mode.add_argument(
        "--check-only", action="store_true", help="hash and count every input; writes nothing"
    )
    mode.add_argument("--run", action="store_true", help="run one package")
    parser.add_argument("--package", choices=PACKAGES, help="the package to plan or run")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="extension out dir; default and only choice for real data: the configured folder "
        "(data/interim/extension/ext_v1)",
    )
    parser.add_argument("--machine", choices=MACHINES, help="the machine of a real run")
    parser.add_argument("--workers", type=int, help="worker processes; default from the config")
    parser.add_argument("--resume", action="store_true", help="continue e2 or e4 (--run)")
    parser.add_argument("--e4-sha256", help="sha256 of the e4 sha256sums.txt (e4_oot only)")
    parser.add_argument("--run-real", action="store_true", help="allow the real data folders")
    return parser


def check_arguments(parser: argparse.ArgumentParser, args) -> None:
    if args.run and args.package is None:
        parser.error("--run needs --package")
    if args.resume and not (args.run and args.package in RESUMABLE):
        parser.error("--resume needs --run and --package e2 or e4")
    if args.e4_sha256 is not None and args.package != "e4_oot":
        parser.error("--e4-sha256 is used only with --package e4_oot")
    if args.check_only and args.package is not None:
        parser.error("--check-only checks every package; leave out --package")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    check_arguments(parser, args)
    from rivwq.validation import ext_check as ech
    from rivwq.validation import ext_config as ec
    from rivwq.validation import ext_run

    repo_root = ext_run.CODE_ROOT
    try:
        inputs, config, values = ext_run.load_all(repo_root)
        paths = ec.configured_paths(repo_root, config, values, args.out_dir)
        if args.check_only:
            ctx = ech.Context(paths, inputs, config, values, args.run_real, args.machine)
            for line in ech.check_lines(ech.check_only(ctx)):
                print(line)
            return
        sources = None
        if args.run or args.package in ("e1", "e2"):
            sources = ext_run.real_sources(paths, inputs, config, args.run_real)
        context = ext_run.RunContext(
            paths,
            sources,
            inputs,
            config,
            values,
            args.package,
            args.run_real,
            args.machine,
            ec.workers(config, args.workers),
            args.resume,
            args.e4_sha256,
        )
        if args.plan:
            for line in ext_run.plan_lines(context):
                print(line)
            return
        result = ext_run.run(context)
    except ext_run.STOPS as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    for line in ext_run.result_lines(result, context):
        print(line)


if __name__ == "__main__":
    main()
