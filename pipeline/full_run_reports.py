import argparse
from pathlib import Path

from rivwq import data_runs
from rivwq.matching import full_run, readings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gee-run-id")
    parser.add_argument("--primary-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--sites", nargs="*")
    args = parser.parse_args()
    config, full, rule = full_run.load_context_objects()
    run_id = args.gee_run_id or data_runs.current_run(data_runs.load_config(), "gee")
    primary_dir = args.primary_dir or readings.REPO_ROOT / full["paths"]["output_root"] / run_id
    report_dir = args.report_dir or Path(config["report_dir"]).expanduser()
    paths = full_run.run_reports(
        config, full, rule, run_id, primary_dir, report_dir, readings.REPO_ROOT, args.sites
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
