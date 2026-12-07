import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
DESCRIPTION = (
    "Bodies of Supplementary Tables S1 to S24 from the saved, frozen outputs listed in "
    "config/tables_supp.yaml. Six tables are written as a .docx fragment (table only, no caption) "
    "plus CSV; the other eighteen as CSV only. Files are named by content (supp_<slug>), and the "
    "S-number of each slug lives in the config. Every input is checked against its recorded sha256 "
    "before it is parsed, and the build refuses on a mismatch, on a forbidden word, on a CSV "
    "column without a dictionary entry or on an out dir under results/figures. --check-only "
    "hashes the "
    "inputs of the chosen tables, prints PASS or FAIL per file and writes nothing. A build needs "
    "--run-real, a clean tree (or --allow-dirty, recorded in the provenance) and a new out dir; it "
    "writes provenance with git HEAD and the dirty flag, a column dictionary and a sha256 list. No "
    "result value is printed."
)


def table_slugs() -> list[str]:
    from rivwq.supp import settings

    return settings.check_table_map(settings.load())


def build_parser(slugs: list[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument(
        "--table", action="append", choices=slugs, help="one table slug; repeatable"
    )
    chosen.add_argument("--all", action="store_true", help="all 24 supplementary tables")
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


def main(argv=None) -> int:
    slugs = table_slugs()
    args = build_parser(slugs).parse_args(argv)
    from rivwq.supp import build, cells, parts, rules, settings, software
    from rivwq.viz import inputs

    config = settings.load()
    repo_root = settings.REPO_ROOT
    names = list(slugs) if args.all else list(dict.fromkeys(args.table))
    if args.check_only:
        lines = build.check_only(names, config, repo_root)
        print("\n".join(lines))
        return REFUSED_EXIT_CODE if any(line.startswith("FAIL") for line in lines) else 0
    out_dir = args.out_dir or repo_root / config["build"]["out_dir"]
    try:
        target = build.build(names, out_dir, config, repo_root, args.run_real, args.allow_dirty)
    except (
        build.RefusedBuildError,
        build.DictionaryError,
        inputs.InputHashError,
        inputs.MissingInputError,
        inputs.RefusedReadError,
        cells.CellFormatError,
        cells.UnknownValueError,
        parts.PartSpecError,
        rules.TextRuleError,
        software.VersionError,
    ) as error:
        print(f"refused: {error}", file=sys.stderr)
        return REFUSED_EXIT_CODE
    print(f"wrote {len(list(target.iterdir()))} files to {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
