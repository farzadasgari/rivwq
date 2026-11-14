from __future__ import annotations

from pathlib import Path

import pandas as pd

from rivwq.matching import table
from rivwq.validation import covariates_overpass as covariates
from rivwq.validation import gate_table_audit as audit

STATION_KEYS = ["site_no", "site_layer", "cv_group", "target"]
GATE_COLUMNS = [
    "site_no",
    "target",
    "system_index",
    "time_utc",
    "site_layer",
    "cv_group",
    "qc_level",
    "sensitivity_only",
]
ALL_STATIONS = "all"
DROPPED_COLUMN = "rows_after_b_with_temperature"


def non_missing_table(joined: pd.DataFrame, settings: dict) -> pd.DataFrame:
    grouped = joined.groupby(STATION_KEYS, sort=True)
    result = grouped.size().rename("rows").to_frame()
    for feature in settings["count_features"]:
        result[f"{feature}_non_missing"] = grouped[feature].count()
    return result.reset_index()


def reason_table(joined: pd.DataFrame, settings: dict) -> pd.DataFrame:
    suffix = settings["reason_suffix"]
    parts = []
    for feature in settings["count_features"]:
        column = feature + suffix
        present = joined[joined[column].notna()]
        counted = present.groupby([*STATION_KEYS, column], sort=True).size().rename("rows")
        counted = counted.reset_index().rename(columns={column: "reason"})
        counted.insert(len(STATION_KEYS), "feature", feature)
        parts.append(counted)
    return pd.concat(parts, ignore_index=True)


def reason_mismatches(joined: pd.DataFrame, settings: dict) -> int:
    suffix = settings["reason_suffix"]
    total = 0
    for feature in settings["count_features"]:
        total += int((joined[feature].isna() != joined[feature + suffix].notna()).sum())
    return total


def nonpositive_discharge_table(joined: pd.DataFrame, settings: dict) -> pd.DataFrame:
    column = settings["derived"]["discharge"]
    rows = []
    for (site_no, target), part in joined.groupby(["site_no", "target"], sort=True):
        values = part[column]
        rows.append(
            {
                "site_no": site_no,
                "target": target,
                "rows": len(part),
                "rows_discharge_present": int(values.notna().sum()),
                "rows_discharge_le_0": int((values <= 0).sum()),
                "rows_discharge_eq_0": int((values == 0).sum()),
                "rows_discharge_lt_0": int((values < 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def drainage_area_table(areas: pd.Series, joined: pd.DataFrame, settings: dict) -> pd.DataFrame:
    layers = joined.groupby("site_no")["site_layer"].first()
    return pd.DataFrame(
        {
            "site_no": areas.index,
            "site_layer": layers.reindex(areas.index).to_numpy(),
            settings["derived"]["drainage_area"]: areas.to_numpy(),
            "present": areas.notna().to_numpy(),
        }
    )


def consistency_row(label: str, ours: pd.Series, theirs: pd.Series) -> dict:
    both_missing = ours.isna() & theirs.isna()
    equal = both_missing | (ours == theirs)
    both_present = ours.notna() & theirs.notna()
    different = ~equal
    gap = (ours - theirs).abs()[both_present]
    return {
        "site_no": label,
        "rows_compared": len(ours),
        "rows_equal": int(equal.sum()),
        "rows_different": int(different.sum()),
        "rows_different_both_present": int((different & both_present).sum()),
        "rows_different_one_missing": int((different & ~both_present).sum()),
        "max_abs_difference": float(gap.max()) if len(gap) else float("nan"),
    }


def consistency_table(
    covariate_rows: pd.DataFrame, per_site: pd.DataFrame, settings: dict
) -> pd.DataFrame:
    column = settings["derived"]["discharge"]
    merged = covariate_rows[["site_no", "system_index", column]].merge(
        per_site[["site_no", "system_index", "discharge"]],
        on=["site_no", "system_index"],
        how="left",
        indicator=True,
    )
    if (merged["_merge"] != "both").any():
        raise audit.JoinError("rows without a per-site matched discharge value")
    rows = [consistency_row(ALL_STATIONS, merged[column], merged["discharge"])]
    for site_no, part in merged.groupby("site_no", sort=True):
        rows.append(consistency_row(site_no, part[column], part["discharge"]))
    return pd.DataFrame(rows)


def with_set(frame: pd.DataFrame, set_name: str) -> pd.DataFrame:
    return frame.assign(set=set_name)[["set", *frame.columns]]


def under_minimum_table(by_group: pd.DataFrame, minimum: int) -> pd.DataFrame:
    before = audit.groups_under_minimum(by_group, minimum).assign(stage="before")
    after = audit.groups_under_minimum_after(by_group, minimum).assign(stage="after")
    columns = ["stage", "cv_group", "target", "rows_before", "rows_after_a"]
    return pd.concat([before[columns], after[columns]], ignore_index=True).assign(minimum=minimum)


def complete_case_tables(
    core: pd.DataFrame, settings: dict, bands: list[str], minimum: int
) -> dict[str, pd.DataFrame]:
    keys_station = ["site_no", "cv_group", "target"]
    keys_group = ["cv_group", "target"]
    collected: dict[str, list[pd.DataFrame]] = {}
    for set_name, names in settings["variable_sets"].items():
        variables = [*names, *audit.band_columns(bands)]
        station, station_variables = audit.complete_case_counts(core, keys_station, variables, "")
        group, group_variables = audit.complete_case_counts(core, keys_group, variables, "")
        station = station.drop(columns=DROPPED_COLUMN)
        group = group.drop(columns=DROPPED_COLUMN)
        parts = {
            "c4_by_station": station,
            "c4_by_group": group,
            "c4_missing_by_variable_station": station_variables,
            "c4_missing_by_variable_group": group_variables,
            "c4_groups_under_min_rows": under_minimum_table(group, minimum),
        }
        for name, frame in parts.items():
            collected.setdefault(name, []).append(with_set(frame, set_name))
    return {name: pd.concat(frames, ignore_index=True) for name, frames in collected.items()}


def provenance_table(manifest: dict, mismatches: int, checks: dict) -> pd.DataFrame:
    git = manifest["git"]
    rows = {
        "table_path": manifest["output"]["path"],
        "table_sha256": manifest["output"]["sha256"],
        "table_rows": manifest["output"]["rows"],
        "base_table_path": manifest["base_table"]["path"],
        "base_table_sha256": manifest["base_table"]["sha256"],
        "git_head": git["head"],
        "git_dirty": git["dirty"],
        "git_dirty_file_count": len(git["dirty_files"]),
        "created_utc": manifest["created_utc"],
        "rows_with_value_and_reason_disagreeing": mismatches,
        **checks,
    }
    return pd.DataFrame([{"item": key, "value": value} for key, value in rows.items()])


def read_per_site_discharge(
    gate: pd.DataFrame, audit_settings: dict, matching: dict, repo_root: Path
) -> tuple[pd.DataFrame, list[Path]]:
    per_site_dir = repo_root / audit_settings["per_site_dir"]
    parts, paths = [], []
    for site_no in sorted(gate["site_no"].unique()):
        path = per_site_dir / audit_settings["per_site_pattern"].format(site_no=site_no)
        parts.append(audit.read_site_covariates(path, audit_settings, matching))
        paths.append(path)
    frame = pd.concat(parts, ignore_index=True)
    audit.assert_within_period(frame["time_utc"], audit_settings, "per-site matched files")
    return frame, paths


def read_scene_bands(
    gate: pd.DataFrame, audit_settings: dict, matching: dict, bands: list[str], repo_root: Path
) -> tuple[pd.DataFrame, list[Path]]:
    gee_dir = repo_root / audit_settings["gee_tidy_dir"]
    parts, paths = [], []
    for site_no in sorted(gate["site_no"].unique()):
        site_bands, site_paths = audit.read_site_bands(
            gee_dir, site_no, audit_settings, matching, bands
        )
        parts.append(site_bands)
        paths += site_paths
    frame = pd.concat(parts, ignore_index=True)
    audit.assert_within_period(frame["time_utc"], audit_settings, "GEE scene files")
    return frame, paths


def count_tables(result: dict, repo_root: Path = covariates.REPO_ROOT) -> dict[str, pd.DataFrame]:
    settings = covariates.load_config()
    audit_settings = audit.load_config()
    matching = table.read_yaml(audit.MATCHING_PATH)
    bands = table.read_yaml(audit.FULL_RUN_PATH)["reflectance_flag"]["bands"]
    if len(bands) != settings["expected_band_count"]:
        raise audit.JoinError(f"{len(bands)} bands, expected {settings['expected_band_count']}")
    minimum = table.read_yaml(audit.GATE_A_PATH)["evaluable_group_min_rows"]
    gate = result["gate"]
    key = ["site_no", "target", "system_index"]
    joined = result["covariates"].merge(
        gate[GATE_COLUMNS], on=key, how="left", validate="one_to_one"
    )
    per_site, site_paths = read_per_site_discharge(gate, audit_settings, matching, repo_root)
    scene_bands, band_paths = read_scene_bands(gate, audit_settings, matching, bands, repo_root)
    with_bands, band_checks = audit.join_one_to_one(joined, scene_bands, "gee_bands")
    core, _ = audit.gate_a_filter(with_bands, audit_settings)
    mismatches = reason_mismatches(joined, settings)
    roles = {path: "per-site matched (consistency check)" for path in site_paths}
    roles.update({path: "GEE site-year (band means)" for path in band_paths})
    extra_files = audit.files_read_table([*site_paths, *band_paths], repo_root, roles)
    checks = dict(band_checks)
    tables = {
        "provenance": provenance_table(result["manifest"], mismatches, checks),
        "files_read": pd.concat([result["files_read"], extra_files], ignore_index=True),
        "c1_non_missing": non_missing_table(joined, settings),
        "c1_reasons": reason_table(joined, settings),
        "c2_discharge_nonpositive": nonpositive_discharge_table(joined, settings),
        "c2_drainage_area": drainage_area_table(result["areas"], joined, settings),
        "c3_consistency": consistency_table(result["covariates"], per_site, settings),
    }
    tables.update(complete_case_tables(core, settings, bands, minimum))
    return tables


def write(tables: dict[str, pd.DataFrame], report_dir: Path, prefix: str) -> list[Path]:
    return audit.write(tables, report_dir, prefix)
