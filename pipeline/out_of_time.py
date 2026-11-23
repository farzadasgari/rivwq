import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
DESCRIPTION = (
    "Single out-of-time test of the frozen configuration (rules O1 to O17 of report 21 as "
    "accepted in D30, D31 and D32; frozen settings in config/out_of_time.yaml). For each target, "
    "learner and feature set of the 36 frozen BO units, one refit on all 2018-2024 Full rows "
    "with seeds 0 to 4 and the frozen hyperparameters, plus the two floors, then predictions "
    "for every Full complete-case row from 2025-01-01 to the end of the data; the rating "
    "baseline (options A and B, from the locked coefficient files) is predicted for the same "
    "rows. --plan prints the config and the 42 units; it reads no data. --check-only hashes "
    "the out-of-time overpass table, the 84 allow-listed tidy files, the plain 2018-2024 USGS "
    "files, the frozen BO files, the rating files and labels.csv, checks every path against the "
    "allow-list and the runner guard, checks that the ledger and the out dir do not exist and "
    "reads the column types of the 2018-2024 sibling table from its footer; it parses no "
    "out-of-time parquet, writes nothing and needs --run-real but no tag. --rehearsal runs the "
    "same code on real 2018-2023 rows with 2024 as pseudo-test year and the rating rehearsal "
    "coefficients; every row and file says 'plumbing test, never reported'; it never touches "
    "the ledger, the out-of-time inputs or the allow-list. --run is the single real run: it "
    "needs --run-real, a clean repository at the annotated tag prereg-oot-v1 whose message "
    "holds the config, input, frozen BO and rating hashes, a new out dir, and no ledger; it "
    "writes the ledger before the first out-of-time byte is parsed, then the test rows, the "
    "rating predictions and one prediction file per unit. --resume continues the same run "
    "(same tag, ledger and out dir) after a crash; finished units are never recomputed. A run "
    "that stops before any prediction file exists is void and may be repeated only at a new "
    "tag; once a prediction file exists there is no repeat."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="print the config and the units")
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="hash every input and check paths, ledger and out dir; parses no out-of-time file",
    )
    mode.add_argument(
        "--rehearsal", action="store_true", help="plumbing test on 2018-2024 data, never reported"
    )
    mode.add_argument("--run", action="store_true", help="the single out-of-time run")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="run folder; default and only choice for real data: the configured folder "
        "(data/interim/out_of_time/oot_v1, or rehearsal_v1 with --rehearsal)",
    )
    parser.add_argument("--resume", action="store_true", help="continue the same run (--run)")
    parser.add_argument("--workers", type=int, help="worker processes; default from the config")
    parser.add_argument("--run-real", action="store_true", help="allow the real data folders")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.resume and not args.run:
        parser.error("--resume needs --run")
    from rivwq.validation import oot_config as oc
    from rivwq.validation import oot_ledger as ol
    from rivwq.validation import oot_run as orun
    from rivwq.validation import rating_baseline_run as rbr

    repo_root = orun.CODE_ROOT
    inputs, config = orun.load_all(repo_root)
    if args.plan:
        for line in orun.plan_lines(inputs, config):
            print(line)
        return
    key = "rehearsal_out_dir" if args.rehearsal else "out_dir"
    out_dir = args.out_dir or repo_root / config["paths"][key]
    try:
        paths = ol.configured_paths(repo_root, config, out_dir)
        sources = rbr.real_sources(repo_root, orun.splits_dir(repo_root, config), inputs)
        context = orun.Context(
            paths, sources, inputs, config, args.run_real, oc.workers(config, args.workers)
        )
        if args.check_only:
            for line in orun.check_lines(orun.check_only(context)):
                print(line)
            return
        if args.rehearsal:
            result = orun.rehearsal(context)
        else:
            result = orun.run(context, resume=args.resume)
    except orun.STOPS as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    for line in orun.result_lines(result, config):
        print(line)


if __name__ == "__main__":
    main()
