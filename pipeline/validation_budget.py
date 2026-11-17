import argparse
import sys
from pathlib import Path

from rivwq.validation import budget

INTERRUPTED_EXIT_CODE = 130


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Budget benchmark for the nested Bayesian optimization: time and peak memory of "
            "random forest and HistGradientBoosting fits on SYNTHETIC data of the real shape "
            "(single-thread fits, then throughput with concurrent single-thread workers). "
            "No real data is read. One row per measurement goes to measurements.csv as it "
            "finishes; a restart skips finished rows; Ctrl+C stops cleanly."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="folder for measurements.csv, plan.csv, progress.json and provenance.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=budget.CONFIG_PATH,
        help="benchmark settings (default config/validation_budget.yaml)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="tiny sizes, one worker: for tests and a smoke run",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan and a rough time estimate, run nothing, write nothing",
    )
    args = parser.parse_args()
    config = budget.load_config(args.config)
    mode = "quick" if args.quick else "full"
    plan = budget.build_plan(config, mode)
    if args.dry_run:
        print(budget.dry_run_text(plan, mode))
        return
    budget.limit_threads()
    with budget.LocalExecutor(config["monitor"]) as executor:
        result = budget.run_benchmark(plan, config, mode, args.out_dir, executor, args.config)
    print(result["status"], f"{result['done']} of {len(plan)} measurements done")
    print(args.out_dir / budget.MEASUREMENTS_FILE)
    if result["status"] == "interrupted":
        sys.exit(INTERRUPTED_EXIT_CODE)


if __name__ == "__main__":
    main()
