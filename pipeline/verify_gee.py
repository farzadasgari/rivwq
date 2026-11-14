import argparse
import json
from pathlib import Path

import pandas as pd

from rivwq import data_runs
from rivwq.gee import checks, export, manifest, roi, roi_plan, verify


def recomputed_hashes(config: dict, sites: list[str]) -> dict:
    gauges = roi.load_gauges(roi.REPO_ROOT / config["roi"]["gauges_file"])
    skips = roi_plan.skips_from_flags(config, sites)
    return {
        "roi_hash": roi.roi_hash(gauges, config, skips),
        "roi_flags_sha256": roi_plan.flags_sha256(config),
    }


def profile_tidy(run_dir: Path, current: dict, settings: dict, check_settings: dict) -> dict:
    profiles = []
    values = []
    nulls = []
    zeros = []
    schemas = {}
    total_rows = 0
    found_rois: dict[str, set[str]] = {}
    sites = []
    years = []
    references = []
    for entry in current["files"]:
        if not entry["path"].startswith(f"{settings['tidy_dir']}/"):
            continue
        path = run_dir / entry["path"]
        schemas[entry["path"]] = verify.schema_signature(path)
        frame = pd.read_parquet(path)
        profile = verify.file_profile(frame, path.stem, settings)
        profile["manifest_scenes"] = entry.get("scenes")
        profiles.append(profile)
        values.append(verify.value_counts(frame, settings))
        nulls.append(verify.null_counts(frame))
        zeros.append(verify.zero_pixel_counts(frame))
        references.append(checks.reference_rows(frame, check_settings))
        total_rows += len(frame)
        found_rois.setdefault(profile["site_no"], set()).update(frame["roi"].unique())
        sites.append(profile["site_no"])
        years.append(profile["year"])
    zero_table = pd.concat(zeros, ignore_index=True)
    zero_table = zero_table.groupby(["site_no", "roi", "erosion_px", "cloud_variant"]).sum()
    reference = pd.concat(references, ignore_index=True)
    return {
        "profiles": pd.DataFrame(profiles),
        "values": verify.combine_value_counts(values),
        "nulls": verify.null_rates(nulls, total_rows),
        "zeros": zero_table.reset_index(),
        "zero_reference": checks.zero_valid_site_years(
            reference, sorted(set(sites)), sorted(set(years)), check_settings
        ),
        "schemas": schemas,
        "found_rois": found_rois,
    }


def write_table(table: pd.DataFrame, out: Path, name: str) -> None:
    table.to_csv(out / f"{name}.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--compare-run-id")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = export.load_config()
    settings = config["verify"]
    raw_root = roi.REPO_ROOT / config["raw_root"]
    run_dir = raw_root / args.run_id
    out = args.out or roi.REPO_ROOT / settings["output_root"] / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    run_id_result = data_runs.run_id_check(run_dir)
    claimed_elsewhere = data_runs.other_folders_with_run_id(raw_root, args.run_id)
    for folder in claimed_elsewhere:
        print(f"WARNING: {raw_root / folder} also has manifest run_id {args.run_id}")
    current = manifest.read_json(run_dir / "manifest.json")
    state = manifest.read_json(run_dir / "run_state.json")
    sites = list(current["sites"])
    expected = verify.expected_job_names(sites, settings["first_year"], settings["last_year"])

    integrity = verify.manifest_check(run_dir, current)
    write_table(integrity, out, "manifest_check")
    unlisted = verify.unlisted_files(run_dir, current, settings["metadata_files"])
    described = verify.describe_unlisted(run_dir, unlisted)
    write_table(described, out, "unlisted_files")
    write_table(verify.unlisted_summary(described), out, "unlisted_summary")
    tidy_extra = verify.tidy_outside_manifest(unlisted, settings["tidy_dir"])
    state_result = verify.state_check(state, expected)
    tidy_names = verify.tidy_names_check(current, expected, settings["tidy_dir"])

    frozen = verify.frozen_checks(current, settings, recomputed_hashes(config, sites))
    write_table(frozen, out, "frozen_checks")
    plan = verify.plan_from_skips(
        sites, list(config["roi"]["variants"]), current["skipped_site_rois"]
    )
    tidy = profile_tidy(run_dir, current, settings, config["checks"])
    areas = pd.read_parquet(run_dir / export.ROI_AREAS_NAME)
    skipped_rows = (
        verify.skipped_present(tidy["found_rois"], plan, "tidy")
        + verify.skipped_present(verify.area_rois(areas), plan, "roi_areas")
        + verify.skipped_present(verify.geometry_rois(run_dir), plan, "roi_geometries")
    )
    skipped = pd.DataFrame(skipped_rows, columns=["site_no", "roi", "where"])
    write_table(skipped, out, "skipped_rois_present")
    plan_matches_manifest = plan == current["roi_plan"]

    profiles = tidy["profiles"]
    write_table(profiles, out, "site_year_profiles")
    verify.scene_table(profiles).to_csv(out / "scenes_per_site_year.csv")
    write_table(tidy["values"], out, "value_counts")
    write_table(tidy["nulls"], out, "null_rates")
    write_table(tidy["zeros"], out, "zero_pixel_counts")
    write_table(tidy["zero_reference"], out, "zero_valid_reference_site_years")
    signatures = pd.Series(tidy["schemas"])
    schema_variants = signatures.value_counts()

    comparison = None
    if args.compare_run_id:
        comparison = verify.compare_runs(run_dir, raw_root / args.compare_run_id)
        write_table(comparison, out, "compare_runs")

    hard = {
        "run_id_matches_folder": run_id_result["ok"],
        "manifest_entries_ok": bool(integrity["ok"].all()),
        "tidy_outside_manifest_empty": not tidy_extra,
        "run_state_ok": state_result["ok"],
        "tidy_names_ok": tidy_names["ok"],
        "frozen_ok": bool(frozen["ok"].all()),
        "no_skipped_roi_present": skipped.empty,
        "roi_plan_matches_manifest": plan_matches_manifest,
        "single_schema": len(schema_variants) == 1,
    }
    summary = {
        "run_id": args.run_id,
        "hard_checks": hard,
        "run_id_check": run_id_result,
        "warning_other_folders_with_run_id": claimed_elsewhere,
        "all_hard_checks_pass": all(hard.values()),
        "manifest_files": len(current["files"]),
        "manifest_failures": integrity.loc[~integrity["ok"], "path"].tolist(),
        "unlisted_files": len(described),
        "unlisted_bytes": int(described["bytes"].sum()),
        "tidy_outside_manifest": tidy_extra,
        "run_state": state_result,
        "tidy_names": tidy_names,
        "earth_engine_api_version": current.get("earth_engine_api_version"),
        "filters": current.get("filters"),
        "commit": current.get("commit"),
        "run_started_utc": current.get("run_started_utc"),
        "manifest_written_utc": current.get("manifest_written_utc"),
        "skipped_site_rois": current.get("skipped_site_rois"),
        "schema_variants": int(len(schema_variants)),
        "total_rows": int(profiles["rows"].sum()),
        "total_scenes": int(profiles["scenes"].sum()),
        "compare_status_counts": comparison["status"].value_counts().to_dict()
        if comparison is not None
        else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    raise SystemExit(0 if summary["all_hard_checks_pass"] else 1)


if __name__ == "__main__":
    main()
