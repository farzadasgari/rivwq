import argparse
from pathlib import Path

from rivwq.validation import budget


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Price budget options for the nested Bayesian optimization from a finished "
            "benchmark (measurements.csv) and the assumptions in the config file. Reads only "
            "fold and row-index columns of the split and complete-case files, never a target "
            "value. Writes price_grid.csv, price_table.md and supporting tables. Every priced "
            "row is an option, not a recommendation."
        )
    )
    parser.add_argument(
        "--bench-dir",
        type=Path,
        required=True,
        help="folder written by pipeline/validation_budget.py",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        required=True,
        help="folder with the split files written by make validation-splits",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        required=True,
        help="folder with the complete-case files written by make validation-features",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="folder for the price tables")
    parser.add_argument(
        "--assumptions",
        type=Path,
        default=budget.CONFIG_PATH,
        help="price assumptions (default config/validation_budget.yaml, section price)",
    )
    args = parser.parse_args()
    result = budget.run_pricing(
        args.bench_dir, args.splits_dir, args.features_dir, args.out_dir, args.assumptions
    )
    print(len(result["grid"]), "priced options")
    print(args.out_dir / "price_table.md")
    git = result["manifest"]["git"]
    print(git["head"], "dirty" if git["dirty"] else "clean")


if __name__ == "__main__":
    main()
