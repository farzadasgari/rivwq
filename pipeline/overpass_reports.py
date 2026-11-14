import argparse
from pathlib import Path

from rivwq import data_runs
from rivwq.matching import overpass_report, readings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gee-run-id")
    parser.add_argument("--overpass-dir", type=Path)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    config, full, rule, unit = overpass_report.load_objects()
    run_id = args.gee_run_id or data_runs.current_run(data_runs.load_config(), "gee")
    overpass_dir = args.overpass_dir or overpass_report.default_overpass_dir(unit, run_id)
    report_dir = args.report_dir or Path(config["report_dir"]).expanduser()
    paths = overpass_report.run_reports(
        config, full, rule, unit, run_id, overpass_dir, report_dir, readings.REPO_ROOT
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
