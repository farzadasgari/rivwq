import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
MODES = ("final", "rehearsal")
DESCRIPTION = (
    "Per-station rating baseline (D30): rating baseline, added after the headline and ladder "
    "results were known, before the out-of-time run. Option A fits y = a + b * log_q_spec per "
    "station by ordinary least squares (numpy.linalg.lstsq) on the Full complete-case rows of "
    "the 2018-2024 modelling table, loaded through the guarded runner loader (the rows of the "
    "frozen BO units); option B adds the four seasonal harmonics. Model scale: log10 for "
    "turbidity, raw for dissolved oxygen and fChl; no bias correction, no reflectance. A station "
    "with fewer than 30 rows or a rank-deficient design matrix gets no rating. No error, skill "
    "or comparison is computed. Settings in config/rating_baseline.yaml. --plan prints the "
    "config and reads no data. --check-only loads the training rows and prints counts per "
    "target and station only; it writes nothing. --run writes coefficients_A.csv, "
    "coefficients_B.csv, station_status.csv, provenance.json and sha256sums.txt to a new "
    "--out-dir. --mode final uses 2018-2024 and checks the rows against the frozen BO rows; "
    "--mode rehearsal uses 2018-2023 and labels every row and file 'plumbing test, never "
    "reported'. A real run needs --run-real, a clean repository, the configured splits dir and "
    "the configured out dir (data/interim/rating_baseline/rating_v1 or rating_rehearsal_v1), "
    "which must not exist."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true", help="print the config; reads no data")
    action.add_argument(
        "--check-only",
        action="store_true",
        help="load the training rows and print counts per target and station; writes nothing",
    )
    action.add_argument("--run", action="store_true", help="fit and write the coefficient files")
    parser.add_argument("--mode", choices=MODES, default="final", help="training years")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="new folder for the outputs (--run); a real run must use the configured folder",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        help="split files folder; default from config/rating_baseline.yaml",
    )
    parser.add_argument("--run-real", action="store_true", help="allow the real 2018-2024 tables")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.run and args.out_dir is None:
        parser.error("--run needs --out-dir")
    from rivwq.validation import rating_baseline_run as rbr

    repo_root = rbr.CODE_ROOT
    inputs, config = rbr.load_all(repo_root)
    if args.plan:
        for line in rbr.plan_lines(config, inputs):
            print(line)
        return
    splits_dir = args.splits_dir or repo_root / config["training_rows"]["splits_dir"]
    try:
        sources = rbr.real_sources(repo_root, splits_dir, inputs)
        if args.check_only:
            lines = rbr.check_only(sources, inputs, config, args.mode, args.run_real, repo_root)
            written = []
        else:
            result = rbr.run(
                sources, inputs, config, args.mode, args.out_dir, args.run_real, repo_root
            )
            lines, written = result["lines"], result["written"]
    except rbr.STOPS as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    for line in lines:
        print(line)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
