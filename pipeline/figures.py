import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
FIGURES = (
    "m1",
    "m3",
    "m4",
    "m5",
    "m6",
    "m7",
    "m8",
    "m9",
    "s1",
    "s2",
    "s3",
    "s4",
    "s5",
    "s6",
    "s7",
    "s8",
    "s9",
    "s10",
    "s11",
    "s12",
    "s13",
    "s14",
    "s15",
    "s16",
    "s17",
    "s18",
    "s19",
    "s20",
    "s21",
)
DESCRIPTION = (
    "Main-text figures M1, M3, M4, M5, M7, M8 and M9 (M2 is a hand-made diagram; only its legend "
    "is written), the supplementary data and methods figures S1 to S11 from the hash-listed copies "
    "in data/interim/figure_inputs, the convergence and feature records and the rule configs, "
    "and the supplementary results figures S12 to S21 and S22 (code key m6, the out-of-time "
    "storyboard) from the frozen result files, basemaps, marker-verified headline predictions "
    "and the out-of-time sealed-input wrappers listed in config/figures.yaml. Every "
    "input is checked against its recorded sha256 before it is parsed, and the build refuses on a "
    "mismatch. --check-only hashes the inputs of the chosen figures, prints PASS or FAIL per file "
    "and writes nothing. A build needs --run-real, a clean tree (or --allow-dirty, recorded in the "
    "provenance) and a new out dir; it runs the build-time checks and writes per figure a vector "
    "PDF and EPS, a PNG at 300 dpi, an LZW TIFF at 600 dpi, a source-data CSV and the legend "
    "text, then one contact sheet for the main figures and one for the supplementary figures, "
    "each with grayscale and simulated colour-vision versions, provenance with git HEAD, the "
    "dirty flag and the font file, and a sha256 list. No result value is printed."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--figure", action="append", choices=FIGURES, help="one figure; repeatable")
    chosen.add_argument("--all", action="store_true", help="every figure of this entry point")
    parser.add_argument(
        "--check-only", action="store_true", help="hash every input of the chosen figures only"
    )
    parser.add_argument(
        "--out-dir", type=Path, help="new folder for the outputs (default from the config)"
    )
    parser.add_argument("--run-real", action="store_true", help="read the frozen result files")
    parser.add_argument(
        "--allow-dirty", action="store_true", help="build from an uncommitted tree (recorded)"
    )
    return parser


def chosen_figures(args) -> list[str]:
    return list(FIGURES) if args.all else list(dict.fromkeys(args.figure))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from rivwq.validation import runner_guards
    from rivwq.viz import (
        build,
        checks,
        fonts,
        frames,
        inputs,
        maps,
        output,
        predictions,
        settings,
        text,
    )

    config = settings.load()
    repo_root = settings.REPO_ROOT
    names = chosen_figures(args)
    if args.check_only:
        lines = build.check_only(names, "figures", config, repo_root)
        print("\n".join(lines))
        return REFUSED_EXIT_CODE if any(line.startswith("FAIL") for line in lines) else 0
    out_dir = args.out_dir or build.default_out_dir("figures", config, repo_root)
    try:
        target = build.build_figures(
            names, out_dir, config, repo_root, args.run_real, args.allow_dirty
        )
    except (
        build.RefusedBuildError,
        output.OutDirError,
        inputs.InputHashError,
        inputs.MissingInputError,
        inputs.RefusedReadError,
        frames.FrameError,
        text.TextRuleError,
        checks.BuildCheckError,
        fonts.FontMissingError,
        maps.MapJoinError,
        predictions.PredictionInputError,
        runner_guards.GuardError,
    ) as error:
        print(f"refused: {error}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    print(f"wrote {len(list(target.iterdir()))} files to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
