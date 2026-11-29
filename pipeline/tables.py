import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
TABLES = ("headline", "ext_e1", "ext_e2", "ext_e3")
DESCRIPTION = (
    "Tables headline, ext_e1, ext_e2 and ext_e3 from the frozen result files listed in "
    "config/figures.yaml, as one .docx per table (python-docx) plus full-precision CSV parts. "
    "Every input is checked against its recorded sha256 before it is parsed, and the build "
    "refuses on a mismatch. --check-only hashes the inputs of the chosen tables, prints PASS or "
    "FAIL per file and writes nothing. A build needs --run-real, a clean tree (or --allow-dirty, "
    "recorded in the provenance) and a new out dir; it writes provenance with git HEAD and the "
    "dirty flag and a sha256 list. No result value is printed."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--table", action="append", choices=TABLES, help="one table; repeatable")
    chosen.add_argument("--all", action="store_true", help="every table of this entry point")
    parser.add_argument(
        "--check-only", action="store_true", help="hash every input of the chosen tables only"
    )
    parser.add_argument(
        "--out-dir", type=Path, help="new folder for the outputs (default from the config)"
    )
    parser.add_argument("--run-real", action="store_true", help="read the frozen result files")
    parser.add_argument(
        "--allow-dirty", action="store_true", help="build from an uncommitted tree (recorded)"
    )
    return parser


def chosen_tables(args) -> list[str]:
    return list(TABLES) if args.all else list(dict.fromkeys(args.table))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    from rivwq.viz import build, frames, inputs, output, settings, tables, text

    config = settings.load()
    repo_root = settings.REPO_ROOT
    names = chosen_tables(args)
    if args.check_only:
        lines = build.check_only(names, "tables", config, repo_root)
        print("\n".join(lines))
        return REFUSED_EXIT_CODE if any(line.startswith("FAIL") for line in lines) else 0
    out_dir = args.out_dir or build.default_out_dir("tables", config, repo_root)
    try:
        target = build.build_tables(
            names, out_dir, config, repo_root, args.run_real, args.allow_dirty
        )
    except (
        build.RefusedBuildError,
        output.OutDirError,
        inputs.InputHashError,
        inputs.MissingInputError,
        inputs.RefusedReadError,
        frames.FrameError,
        tables.TableCheckError,
        text.TextRuleError,
    ) as error:
        print(f"refused: {error}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    print(f"wrote {len(list(target.iterdir()))} files to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
