import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REFUSED_EXIT_CODE = 2
DESCRIPTION = (
    "Gate B headline scoring of a finished models run (turbidity and dissolved oxygen, "
    "leave-one-cv_group-out). Checks that every unit of the run is done and verified, that every "
    "config file the run manifest hashes is unchanged, and that every held-out row has exactly one "
    "prediction per learner seed; then writes the registered scores, comparisons, labels, seed "
    "spread, n_eff and raw-scale turbidity tables as CSV plus provenance.json to --out-dir. "
    "Real inputs (anything under the repository's data folder or the real tables) are refused "
    "unless --run-real is given; --run-real also needs a clean repository whose scoring files "
    "match the annotated tag in config/scoring.yaml. --check-only runs every input check "
    "(finished run, config hashes, done markers, expected rows, keys and seeds) and prints only "
    "counts: no score, no file or folder, no prediction or target value; it needs --run-real "
    "for real inputs but neither the release tag nor a clean tree."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--run-dir", type=Path, required=True, help="finished runner folder")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="new folder for the tables, outside inputs (required unless --check-only)",
    )
    parser.add_argument(
        "--splits-dir", type=Path, required=True, help="split files folder used by the run"
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=REPO_ROOT / "config",
        help="config folder; its parent is the repository root (default: this repository)",
    )
    parser.add_argument(
        "--run-real", action="store_true", help="allow the real run folder and real tables"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="run the input checks only and print counts; writes nothing",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.out_dir is None and not args.check_only:
        parser.error("--out-dir is required unless --check-only is given")
    out_dir = None if args.check_only else args.out_dir
    from rivwq.validation import runner_data, scoring_run

    repo_root, inputs, scoring_config = scoring_run.load_all(args.config_dir)
    try:
        scoring_run.assert_paths_allowed(
            args.run_dir,
            args.splits_dir,
            args.config_dir,
            out_dir,
            scoring_config,
            args.run_real,
        )
        sources = runner_data.real_sources(repo_root, args.splits_dir, inputs)
        if out_dir is not None:
            scoring_run.check_out_dir(
                out_dir,
                scoring_run.input_folders(args.run_dir, sources, args.config_dir),
                scoring_config["outputs"],
            )
        scoring_run.assert_real_allowed(args.run_dir, sources, scoring_config, args.run_real)
    except (scoring_run.OutDirError, scoring_run.RealDataError) as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    if args.check_only:
        summary = scoring_run.check_run(args.run_dir, sources, args.config_dir, args.run_real)
        for line in scoring_run.check_lines(summary):
            print(line)
        return
    result = scoring_run.score_run(args.run_dir, out_dir, sources, args.config_dir, args.run_real)
    for path in result["written"]:
        print(path)


if __name__ == "__main__":
    main()
