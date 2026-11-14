import argparse
from pathlib import Path

from rivwq import data_runs
from rivwq.matching import gate_rule, overpass, primary, readings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gee-run-id")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    full = primary.load_full_config()
    rule = gate_rule.load_rule()
    unit = overpass.load_unit_config()
    run_id = args.gee_run_id or data_runs.current_run(data_runs.load_config(), "gee")
    out_dir = args.out_dir or readings.REPO_ROOT / unit["paths"]["output_root"] / run_id
    manifest = overpass.build(full, rule, unit, run_id, out_dir, readings.REPO_ROOT)
    print(out_dir)
    for name, entry in manifest["outputs"].items():
        print(name, entry["rows"], entry["sha256"])


if __name__ == "__main__":
    main()
