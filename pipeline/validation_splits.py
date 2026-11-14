import argparse
from pathlib import Path

from rivwq.validation import splits


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build the pre-registered cross-validation splits from the overpass metadata "
            "(group, station, date and row-ID columns only) and write the split indices, "
            "their sha256 checksums and a provenance manifest."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="folder for the split files, sha256sums.txt and manifest_splits.json",
    )
    args = parser.parse_args()
    result = splits.run(args.out_dir)
    manifest = result["manifest"]
    for target, groups in manifest["group_counts"].items():
        rows = sum(group["rows"] for group in groups.values())
        print(target, len(groups), "groups", rows, "rows")
    for entry in manifest["splits"]:
        print(entry["sha256"][:12], entry["file"], entry["folds"], "folds", entry["rows"], "rows")
    print(result["manifest_path"])
    print(manifest["git"]["head"], "dirty" if manifest["git"]["dirty"] else "clean")


if __name__ == "__main__":
    main()
