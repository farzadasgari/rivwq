import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
DESCRIPTION = (
    "Leakage ladder and middle rung scoring (D27 L1 to L13, D28), descriptive, not a test. "
    "Scores the headline refits and the leakage ladder units of the finished models run "
    "(models_v1) and the rung units of the finished rung run (ladder_rung_v1) per cv_group with "
    "the D24 seed rule, against R and S of the same scheme; tuning, split and total inflation "
    "with group bootstrap intervals; the year supplement; the rung seed-0 consistency check "
    "against the frozen BO best_objective (a diagnostic, not a gate); and the conventional "
    "RMSE, MAE and R-squared table. Settings in config/ladder_scoring.yaml. --plan lists the "
    "units and writes the plan file to --out-dir; it reads no data. --check-only verifies every "
    "file hash of the 768 ladder, 288 rung and 36 frozen BO units against their done markers, "
    "checks row counts from the summaries and prints counts and one combined digest; it opens "
    "no prediction content and writes nothing. --run writes the tables and provenance.json to "
    "--out-dir; a real run refuses a dirty repository, a HEAD that is not the commit of the "
    "annotated tag prereg-ladder-v1, a config sha256 that differs from the tag message, a "
    "missing or changed headline labels.csv, an unfinished or unclean rung or models run, and "
    "any bad done marker or hash. Real inputs need --run-real."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="list the scored units; reads no data")
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="verify hashes and row counts and print counts and a digest; writes nothing",
    )
    mode.add_argument("--run", action="store_true", help="score and write the tables")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="folder for the plan file (--plan) or a new folder for the tables (--run, must be "
        "data/interim/ladder_scoring/ladder_v1 for a real run); not used with --check-only",
    )
    parser.add_argument("--models-run-dir", type=Path, help="finished models run (models_v1)")
    parser.add_argument("--rung-run-dir", type=Path, help="finished rung run (ladder_rung_v1)")
    parser.add_argument("--splits-dir", type=Path, help="split files folder used by models_v1")
    parser.add_argument(
        "--run-real", action="store_true", help="allow the real run folders and the real tables"
    )
    return parser


def require(parser: argparse.ArgumentParser, args, names: list[str], mode: str) -> None:
    for name in names:
        if getattr(args, name) is None:
            parser.error(f"{mode} needs --{name.replace('_', '-')}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.plan:
        require(parser, args, ["out_dir"], "--plan")
    if args.check_only:
        require(parser, args, ["models_run_dir", "rung_run_dir"], "--check-only")
    if args.run:
        require(parser, args, ["out_dir", "models_run_dir", "rung_run_dir", "splits_dir"], "--run")
    from rivwq.validation import ladder_scoring_guards as lsg
    from rivwq.validation import ladder_scoring_run as lsr
    from rivwq.validation import runner_data

    repo_root = lsr.CODE_ROOT
    inputs, config, rung = lsr.load_all()
    if args.plan:
        _, groups = lsr.build_groups(inputs, config, rung)
        for line in lsr.plan_lines(groups, config):
            print(line)
        print(lsr.write_plan(groups, config, args.out_dir))
        return
    out_dir = args.out_dir if args.run else None
    paths = lsr.Paths(args.models_run_dir, args.rung_run_dir, args.splits_dir, out_dir)
    folders = [
        path
        for path in (paths.models_run_dir, paths.rung_run_dir, paths.splits_dir, out_dir)
        if path is not None
    ]
    try:
        if out_dir is not None:
            lsr.check_out_dir(out_dir, lsr.input_folders(paths, repo_root, config), config)
        lsr.assert_real_allowed(lsr.real_reasons(repo_root, config, folders), args.run_real)
        if args.check_only:
            summary = lsr.check_only(paths, inputs, config, rung, repo_root)
            for line in lsg.check_lines(summary):
                print(line)
            return
        sources = runner_data.real_sources(repo_root, args.splits_dir, inputs)
        result = lsr.score_run(paths, sources, config, inputs, rung, repo_root, args.run_real)
    except lsr.STOPS as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    for line in result["lines"]:
        print(line)
    for path in result["written"]:
        print(path)


if __name__ == "__main__":
    main()
