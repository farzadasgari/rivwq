import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
DESCRIPTION = (
    "Sensitivity scoring (rules S1 to S16 of report 21 as amended in D30): sensitivity, "
    "scoring rule written after the headline and ladder results were read. Scores the split "
    "sensitivities, R0, the ablations and added-feature variants of the finished models run "
    "(models_v1) per held-out group with the D24 seed rule, from the frozen scoring functions; "
    "a rule outcome under each split sensitivity and R0 (the headline label never changes and "
    "no labels.csv is written); a descriptive comparison with the headline on the common "
    "included groups; calendar-quarter block intervals and turbidity regimes at 200 FNU from "
    "the headline predictions; and the fChl within-river scores with floors shown and no "
    "label. Settings in config/sensitivity_scoring.yaml. --plan lists the units and writes the "
    "plan file to --out-dir; it reads no data. --check-only verifies every file hash of the "
    "needed units (2,400 sensitivity, 288 headline refits, 12 frozen BO, 132 fChl refits, 22 "
    "fChl floors) against their done markers, checks row counts from the summaries and prints "
    "counts per scenario and one combined digest; it opens no prediction content and writes "
    "nothing. --run writes the tables and provenance.json to --out-dir; a real run refuses a "
    "dirty repository, a HEAD that is not the commit of the annotated tag "
    "prereg-sensitivity-v1, a config sha256 that differs from the tag message, a missing or "
    "changed headline labels.csv, an unfinished models run, a changed config file, any bad "
    "done marker or hash, DN-flagged rows inside the Full rows, and an out dir other than "
    "data/interim/sensitivity_scoring/sensitivity_v1. Real inputs need --run-real."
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
        "data/interim/sensitivity_scoring/sensitivity_v1 for a real run); not used with "
        "--check-only",
    )
    parser.add_argument("--models-run-dir", type=Path, help="finished models run (models_v1)")
    parser.add_argument("--splits-dir", type=Path, help="split files folder used by models_v1")
    parser.add_argument(
        "--run-real", action="store_true", help="allow the real run folder and the real tables"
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
        require(parser, args, ["models_run_dir"], "--check-only")
    if args.run:
        require(parser, args, ["out_dir", "models_run_dir", "splits_dir"], "--run")
    from rivwq.validation import runner_data
    from rivwq.validation import sensitivity_scoring_guards as ssg
    from rivwq.validation import sensitivity_scoring_run as ssr

    repo_root = ssr.CODE_ROOT
    inputs, config, gate_a_settings = ssr.load_all()
    if args.plan:
        _, groups = ssr.build_groups(inputs, config)
        for line in ssr.plan_lines(groups, config):
            print(line)
        print(ssr.write_plan(groups, config, args.out_dir))
        return
    out_dir = args.out_dir if args.run else None
    paths = ssr.Paths(args.models_run_dir, args.splits_dir, out_dir)
    folders = [
        path for path in (paths.models_run_dir, paths.splits_dir, out_dir) if path is not None
    ]
    try:
        if out_dir is not None:
            ssr.check_out_dir(out_dir, ssr.input_folders(paths, repo_root, config), config)
        ssr.assert_real_allowed(ssr.real_reasons(repo_root, config, folders), args.run_real)
        if args.check_only:
            summary = ssr.check_only(paths, inputs, config, repo_root)
            for line in ssg.check_lines(summary):
                print(line)
            return
        sources = runner_data.real_sources(repo_root, args.splits_dir, inputs)
        result = ssr.score_run(
            paths, sources, config, inputs, gate_a_settings, repo_root, args.run_real
        )
    except ssr.STOPS as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    for line in result["lines"]:
        print(line)
    for path in result["written"]:
        print(path)


if __name__ == "__main__":
    main()
