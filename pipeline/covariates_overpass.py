import argparse
from pathlib import Path

from rivwq.validation import covariate_counts, covariates_overpass
from rivwq.validation import gate_table_audit as audit


def default_out_dir() -> Path:
    base = covariates_overpass.REPO_ROOT / audit.load_config()["table_path"]
    return base.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the non-optical covariate table for the overpass rows and its counts."
    )
    parser.add_argument("--out-dir", type=Path, help="folder for the table and its manifest")
    parser.add_argument("--report-dir", type=Path, help="folder for the counts CSV files")
    args = parser.parse_args()
    settings = covariates_overpass.load_config()
    out_dir = args.out_dir or default_out_dir()
    report_dir = args.report_dir or Path(settings["report_dir"]).expanduser()
    result = covariates_overpass.run(out_dir)
    manifest = result["manifest"]
    print(result["table_path"])
    print(manifest["output"]["sha256"])
    print(result["manifest_path"])
    print(manifest["git"]["head"], "dirty" if manifest["git"]["dirty"] else "clean")
    tables = covariate_counts.count_tables(result)
    for path in covariate_counts.write(tables, report_dir, settings["prefix"]):
        print(path)


if __name__ == "__main__":
    main()
