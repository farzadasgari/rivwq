import argparse
from pathlib import Path

from rivwq.validation import features


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the pre-registered feature registry and, for each target, the common "
            "complete-case row sets (Full and R0) from the feature columns only, and write "
            "the row IDs, their sha256 checksums and a provenance manifest. The target value "
            "column is never read and no model is fitted."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="folder for the complete-case files, sha256sums.txt and manifest_features.json",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        required=True,
        help="folder with the split files written by make validation-splits",
    )
    args = parser.parse_args()
    result = features.run(args.out_dir, args.splits_dir)
    manifest = result["manifest"]
    for target, checks in manifest["checks"].items():
        counts = checks["complete_case_rows"]
        print(target, checks["rows"], "rows", *(f"{rule} {rows}" for rule, rows in counts.items()))
    for entry in manifest["outputs"]:
        print(entry["sha256"][:12], entry["file"], entry["rows"], "rows")
    print(result["manifest_path"])
    print(manifest["git"]["head"], "dirty" if manifest["git"]["dirty"] else "clean")


if __name__ == "__main__":
    main()
