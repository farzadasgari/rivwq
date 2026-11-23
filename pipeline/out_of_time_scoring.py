import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
DESCRIPTION = (
    "Scoring of the single out-of-time run (rules O1 to O17 of report 21, D30 to D32; frozen "
    "settings in config/out_of_time.yaml, same tag prereg-oot-v1 as the run). Every table says "
    "'scoring rule written after the headline and ladder results were read'. Per cv_group Full "
    "vs R, mean of included group deltas, gain = 1 - exp(mean delta), 30-row rule, two-level "
    "month-block interval and pooled secondary delta per scenario (all three always shown, "
    "scenario a leads), with the unchanged out_of_time, inference, metrics and label "
    "functions; both learners, the agreement tag from random forest only beside the unchanged "
    "headline label (confirmed / not confirmed / not applicable; fChl no tag); skill against R "
    "and S, floors, R vs S_H and S_H vs S without tag, n_eff versions 1 and 2, raw-scale "
    "turbidity per seed first, per-station and per-spacecraft supplements, and Full vs rating "
    "and R vs rating for options A and B on rows with a rating (rating baseline, added after "
    "the headline and ladder results were known, before the out-of-time run; no tag, no "
    "label). --check-only runs every guard and checks every listed file hash; it reads no "
    "prediction content and writes nothing. --run reads the run only if its manifest, its "
    "sha256 list, the ledger and the tag agree, the repository is clean at the tag commit and "
    "labels.csv has the frozen hash; it writes the tables, index.csv and provenance.json to a "
    "new --out-dir. --rehearsal scores the rehearsal run (plumbing test, never reported) "
    "without tag or ledger."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true", help="guards and hashes only")
    mode.add_argument("--run", action="store_true", help="score the run and write the tables")
    parser.add_argument(
        "--rehearsal", action="store_true", help="score the rehearsal run, never reported"
    )
    parser.add_argument(
        "--run-dir", type=Path, help="run folder; default: the configured folder of the mode"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="new folder for the tables; default and only choice for real data: the "
        "configured folder (data/interim/out_of_time_scoring/oot_v1 or rehearsal_v1)",
    )
    parser.add_argument("--run-real", action="store_true", help="allow the real data folders")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    from rivwq.validation import oot_ledger as ol
    from rivwq.validation import oot_run as orun
    from rivwq.validation import out_of_time_scoring_run as osr

    repo_root = osr.CODE_ROOT
    inputs, config = orun.load_all(repo_root)
    mode = osr.REHEARSAL if args.rehearsal else osr.FINAL
    run_key, out_key = (
        ("rehearsal_out_dir", "rehearsal_scoring_out_dir")
        if args.rehearsal
        else ("out_dir", "scoring_out_dir")
    )
    run_dir = args.run_dir or repo_root / config["paths"][run_key]
    out_dir = args.out_dir or repo_root / config["paths"][out_key]
    try:
        paths = ol.configured_paths(repo_root, config, run_dir)
        context = osr.ScoringContext(paths, inputs, config, mode, args.run_real, out_dir)
        if args.check_only:
            lines = osr.check_lines(osr.check_only(context))
        else:
            lines = osr.summary_lines(osr.score(context))
    except osr.STOPS as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
