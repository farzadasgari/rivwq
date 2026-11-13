from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from rivwq.gee import manifest, stats

GEOMETRY_TYPES = {"Polygon", "MultiPolygon", "GeometryCollection"}


def relative_files(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def manifest_check(run_dir: Path, current: dict) -> pd.DataFrame:
    rows = []
    for entry in current["files"]:
        path = run_dir / entry["path"]
        exists = path.is_file()
        found_bytes = path.stat().st_size if exists else None
        found_sha = manifest.file_sha256(path) if exists else None
        found_rows = manifest.parquet_rows(path) if exists else None
        rows.append(
            {
                "path": entry["path"],
                "exists": exists,
                "bytes_expected": entry["bytes"],
                "bytes_found": found_bytes,
                "sha256_ok": found_sha == entry["sha256"],
                "rows_expected": entry["rows"],
                "rows_found": found_rows,
            }
        )
    table = pd.DataFrame(rows)
    table["bytes_ok"] = table["bytes_expected"] == table["bytes_found"]
    table["rows_ok"] = table["rows_expected"] == table["rows_found"]
    table["ok"] = table[["exists", "bytes_ok", "sha256_ok", "rows_ok"]].all(axis=1)
    return table


def unlisted_files(run_dir: Path, current: dict, metadata_files: list[str]) -> list[str]:
    listed = {entry["path"] for entry in current["files"]} | set(metadata_files)
    return [path for path in relative_files(run_dir) if path not in listed]


def looks_like_response(path: Path) -> tuple[bool, str]:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError) as error:
        return False, f"unreadable: {error}"
    if not isinstance(payload, list):
        return False, "not a list"
    features = all(
        isinstance(item, dict) and item.get("type") == "Feature" and "properties" in item
        for item in payload
    )
    indexed = all("system_index" in item["properties"] for item in payload) if features else False
    return features and indexed, f"{len(payload)} features"


def looks_like_geometries(path: Path) -> tuple[bool, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return False, f"unreadable: {error}"
    if not isinstance(payload, dict):
        return False, "not an object"
    types = {name: value.get("type") for name, value in payload.items()}
    good = all(kind in GEOMETRY_TYPES for kind in types.values())
    return good, ",".join(sorted(types))


def describe_unlisted(run_dir: Path, paths: list[str]) -> pd.DataFrame:
    rows = []
    for relative in paths:
        path = run_dir / relative
        top = relative.split("/", 1)[0] if "/" in relative else "(root)"
        if top == "responses" and relative.endswith(".json.gz"):
            looks_right, detail = looks_like_response(path)
        elif top == "roi_geometries" and relative.endswith(".json"):
            looks_right, detail = looks_like_geometries(path)
        else:
            looks_right, detail = False, "unexpected location or type"
        rows.append(
            {
                "path": relative,
                "folder": top,
                "bytes": path.stat().st_size,
                "looks_right": looks_right,
                "detail": detail,
            }
        )
    return pd.DataFrame(rows, columns=["path", "folder", "bytes", "looks_right", "detail"])


def unlisted_summary(described: pd.DataFrame) -> pd.DataFrame:
    grouped = described.groupby("folder")
    return pd.DataFrame(
        {
            "files": grouped.size(),
            "bytes": grouped["bytes"].sum(),
            "all_look_right": grouped["looks_right"].all(),
        }
    ).reset_index()


def tidy_outside_manifest(unlisted: list[str], tidy_dir: str) -> list[str]:
    return [path for path in unlisted if path.startswith(f"{tidy_dir}/")]


def expected_job_names(sites: list[str], first_year: int, last_year: int) -> list[str]:
    return [f"{site}_{year}" for site in sites for year in range(first_year, last_year + 1)]


def state_check(state: dict, expected: list[str]) -> dict:
    done = set(state["done"])
    return {
        "done": len(state["done"]),
        "pending": len(state["pending"]),
        "failed": len(state["failed"]),
        "expected": len(expected),
        "missing_from_done": sorted(set(expected) - done),
        "unexpected_in_done": sorted(done - set(expected)),
        "ok": done == set(expected) and not state["pending"] and not state["failed"],
    }


def tidy_names_check(current: dict, expected: list[str], tidy_dir: str) -> dict:
    names = sorted(
        Path(entry["path"]).stem
        for entry in current["files"]
        if entry["path"].startswith(f"{tidy_dir}/")
    )
    return {
        "tidy_entries": len(names),
        "missing": sorted(set(expected) - set(names)),
        "unexpected": sorted(set(names) - set(expected)),
        "ok": sorted(names) == sorted(expected),
    }


def frozen_checks(current: dict, settings: dict, recomputed: dict) -> pd.DataFrame:
    rows = [
        ("roi_hash_manifest", settings["expected_roi_hash"], current.get("roi_hash")),
        ("roi_hash_recomputed", settings["expected_roi_hash"], recomputed["roi_hash"]),
        (
            "roi_flags_sha256_manifest",
            settings["expected_roi_flags_sha256"],
            current.get("roi_flags_sha256"),
        ),
        (
            "roi_flags_sha256_current_file",
            settings["expected_roi_flags_sha256"],
            recomputed["roi_flags_sha256"],
        ),
        ("manifest_files", settings["expected_manifest_files"], len(current["files"])),
        (
            "manifest_total_rows",
            sum(entry["rows"] for entry in current["files"]),
            current.get("total_rows"),
        ),
    ]
    table = pd.DataFrame(rows, columns=["check", "expected", "found"])
    table["ok"] = table["expected"] == table["found"]
    return table


def plan_from_skips(sites: list[str], variants: list[str], skipped: list[str]) -> dict:
    removed = {tuple(item.split(":", 1)) for item in skipped}
    return {site: [name for name in variants if (site, name) not in removed] for site in sites}


def skipped_present(found: dict[str, set[str]], plan: dict[str, list[str]], where: str) -> list:
    rows = []
    for site, names in sorted(found.items()):
        for name in sorted(names - set(plan.get(site, []))):
            rows.append({"site_no": site, "roi": name, "where": where})
    return rows


def geometry_rois(run_dir: Path) -> dict[str, set[str]]:
    folder = run_dir / "roi_geometries"
    return {
        path.stem: set(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(folder.glob("*.json"))
    }


def area_rois(areas: pd.DataFrame) -> dict[str, set[str]]:
    return {site: set(group["roi"]) for site, group in areas.groupby("site_no")}


def compare_runs(new_dir: Path, old_dir: Path) -> pd.DataFrame:
    new_files = set(relative_files(new_dir))
    old_files = set(relative_files(old_dir))
    rows = []
    for path in sorted(new_files | old_files):
        if path not in old_files:
            status = "only_new"
        elif path not in new_files:
            status = "only_old"
        elif manifest.file_sha256(new_dir / path) == manifest.file_sha256(old_dir / path):
            status = "identical"
        else:
            status = "different"
        rows.append({"path": path, "status": status})
    return pd.DataFrame(rows, columns=["path", "status"])


def schema_signature(path: Path) -> str:
    schema = pq.read_schema(path).remove_metadata()
    return ";".join(f"{field.name}:{field.type}" for field in schema)


def file_profile(frame: pd.DataFrame, name: str, settings: dict) -> dict:
    site, year = name.rsplit("_", 1)
    scenes = frame.drop_duplicates(stats.SCENE_KEY)
    key = [stats.SCENE_KEY, "roi", "erosion_px", "cloud_variant"]
    per_scene = frame.groupby(stats.SCENE_KEY).size()
    variants = frame[["roi", "erosion_px", "cloud_variant"]].drop_duplicates()
    acquisitions = scenes.groupby(["mgrs_tile", "time_start_ms"]).size()
    years = frame["time_utc"].dt.year
    return {
        "site_no": site,
        "year": int(year),
        "rows": len(frame),
        "scenes": len(scenes),
        "variant_combinations": len(variants),
        "rows_equal_scenes_times_variants": len(frame) == len(scenes) * len(variants),
        "first_time_utc": frame["time_utc"].min(),
        "last_time_utc": frame["time_utc"].max(),
        "rows_outside_year": int((years != int(year)).sum()),
        "site_no_mismatch_rows": int((frame["site_no"] != site).sum()),
        "duplicate_key_rows": int(frame.duplicated(key).sum()),
        "scene_ids_with_extra_rows": int((per_scene > len(variants)).sum()),
        "repeated_tile_time_acquisitions": int((acquisitions > 1).sum()),
        "valid_above_total_rows": int((frame["valid_count"] > frame["total_count"]).sum()),
        "few_scenes": len(scenes) < settings["few_scenes_per_year"],
    }


def value_columns(frame: pd.DataFrame) -> list[str]:
    suffixes = tuple(f"_{suffix}" for suffix in stats.REDUCER_SUFFIX.values())
    return [column for column in frame.columns if column.endswith(suffixes)]


def value_counts(frame: pd.DataFrame, settings: dict) -> pd.DataFrame:
    valid = frame[frame["valid_count"] > 0]
    reflectance = {
        f"{band}_{reducer}"
        for band in settings["reflectance_bands"]
        for reducer in settings["reflectance_reducers"]
    }
    rows = []
    for column in value_columns(frame):
        values = valid[column]
        is_reflectance = column in reflectance
        rows.append(
            {
                "column": column,
                "valid_rows": len(values),
                "null_in_valid_rows": int(values.isna().sum()),
                "negative": int((values < 0).sum()),
                "zero": int((values == 0).sum()),
                "above_dn_max": int((values > settings["reflectance_dn_max"]).sum())
                if is_reflectance
                else 0,
                "minimum": values.min(),
                "maximum": values.max(),
            }
        )
    return pd.DataFrame(rows)


def combine_value_counts(parts: list[pd.DataFrame]) -> pd.DataFrame:
    stacked = pd.concat(parts, ignore_index=True)
    grouped = stacked.groupby("column", sort=False)
    sums = grouped[["valid_rows", "null_in_valid_rows", "negative", "zero", "above_dn_max"]].sum()
    sums["minimum"] = grouped["minimum"].min()
    sums["maximum"] = grouped["maximum"].max()
    return sums.reset_index()


def null_counts(frame: pd.DataFrame) -> pd.Series:
    return frame.isna().sum()


def null_rates(counts: list[pd.Series], total_rows: int) -> pd.DataFrame:
    summed = pd.concat(counts, axis=1).sum(axis=1)
    table = pd.DataFrame({"column": summed.index, "nulls": summed.to_numpy()})
    table["null_rate"] = table["nulls"] / total_rows if total_rows else float("nan")
    return table


def zero_pixel_counts(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby(["site_no", "roi", "erosion_px", "cloud_variant"])
    return pd.DataFrame(
        {
            "rows": grouped.size(),
            "valid_zero": grouped["valid_count"].apply(lambda values: int((values == 0).sum())),
            "total_zero": grouped["total_count"].apply(lambda values: int((values == 0).sum())),
        }
    ).reset_index()


def scene_table(profiles: pd.DataFrame) -> pd.DataFrame:
    return profiles.pivot(index="site_no", columns="year", values="scenes").fillna(0).astype(int)
