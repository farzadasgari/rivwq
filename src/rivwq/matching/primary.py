from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import yaml

from rivwq.matching import readings, table
from rivwq.usgs import qc_rules

FULL_RUN_PATH = readings.REPO_ROOT / "config" / "full_run.yaml"
TARGET_FIELDS = [
    "value",
    "n",
    "dt_min",
    "sensor_id",
    "approval",
    "provisional_share",
    "estimated_share",
    "native_min",
    "other_sensor_in_window",
]
IDENTITY = [
    "site_no",
    "site_layer",
    "cv_group",
    "sensitivity_only",
    "system_index",
    "time_utc",
    "spacecraft",
    "mgrs_tile",
    "roi",
    "erosion_px",
    "cloud_variant",
    "variant",
    "qc_level",
    "total_count",
    "valid_count",
    "valid_fraction",
    "extended_roi_valid",
    "roi_flag_reason",
]
FILTER_COLUMNS = ["variant", "roi", "erosion_px", "cloud_variant"]
KEY = ["site_no", "system_index", "roi", "target"]
SORT = ["site_no", "time_utc", "system_index", "target"]
EXCLUDED_INPUT_MARKERS = ("old_backup", "pilot")
CONFIG_FILES = [
    "gate_a.yaml",
    "full_run.yaml",
    "matching.yaml",
    "qc.yaml",
    "sites.yaml",
    "roi_flags.yaml",
    "data.yaml",
]
NANOSECONDS_PER_SECOND = 1_000_000_000


class IntegrityError(RuntimeError):
    pass


def load_full_config(path: Path = FULL_RUN_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def valid_scene_mask(frame: pd.DataFrame, valid_rule: dict) -> pd.Series:
    has_pixels = frame["valid_count"] > 0
    if valid_rule["kind"] == "at_least":
        return has_pixels & (frame["valid_fraction"] >= valid_rule["value"])
    if valid_rule["kind"] == "above":
        return has_pixels & (frame["valid_fraction"] > valid_rule["value"])
    raise ValueError(f"unknown valid fraction rule {valid_rule['kind']}")


def select_configuration(
    frame: pd.DataFrame, variant: str, roi: str, erosion_px: int, cloud_variant: str
) -> pd.DataFrame:
    chosen = (
        (frame["variant"] == variant)
        & (frame["roi"] == roi)
        & (frame["erosion_px"] == erosion_px)
        & (frame["cloud_variant"] == cloud_variant)
    )
    return frame[chosen]


def long_rows(selected: pd.DataFrame, target: str) -> pd.DataFrame:
    value = selected[f"{target}_value"]
    count = selected[f"{target}_n"].fillna(0)
    part = selected.loc[
        value.notna() & (count > 0), IDENTITY + [f"{target}_{f}" for f in TARGET_FIELDS]
    ]
    part = part.rename(columns={f"{target}_{field}": field for field in TARGET_FIELDS})
    part = part.rename(columns={"variant": "matching_variant"})
    part.insert(part.columns.get_loc("site_layer"), "target", target)
    part["n"] = part["n"].astype("int64")
    return part


def long_table(selected: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    parts = [long_rows(selected, target) for target in targets]
    parts = [part for part in parts if not part.empty]
    if not parts:
        return pd.DataFrame()
    combined = pd.concat(parts, ignore_index=True)
    combined["utc_date"] = combined["time_utc"].dt.floor("D")
    return combined.sort_values(SORT, kind="stable").reset_index(drop=True)


def primary_rows(
    frame: pd.DataFrame, primary: dict, valid_rule: dict, targets: list[str]
) -> pd.DataFrame:
    selected = select_configuration(
        frame,
        primary["matching_variant"],
        primary["roi"],
        primary["erosion_px"],
        primary["cloud_variant"],
    )
    selected = selected[valid_scene_mask(selected, valid_rule)]
    return long_table(selected, targets)


def split_periods(rows: pd.DataFrame, rule: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    gate_start = pd.Timestamp(rule["periods"]["gate_start"], tz="UTC")
    gate_end = pd.Timestamp(rule["periods"]["gate_end"], tz="UTC")
    sealed_start = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    if gate_end + pd.Timedelta(days=1) != sealed_start:
        raise IntegrityError("gate_end and sealed_start are not adjacent")
    if (rows["time_utc"] < gate_start).any():
        raise IntegrityError("rows before the gate period start")
    gate = rows[rows["time_utc"] < sealed_start].reset_index(drop=True)
    sealed = rows[rows["time_utc"] >= sealed_start].reset_index(drop=True)
    return gate, sealed


def duplicate_key_count(rows: pd.DataFrame) -> int:
    return int(rows.duplicated(KEY).sum())


def offset_violations(rows: pd.DataFrame, epsilon: float, fraction: float) -> int:
    limit = fraction * rows["native_min"] + epsilon
    bad = rows["dt_min"].isna() | rows["native_min"].isna() | (rows["dt_min"].abs() > limit)
    return int(bad.sum())


def configuration_violations(rows: pd.DataFrame, primary: dict, valid_rule: dict) -> int:
    wrong = (
        (rows["matching_variant"] != primary["matching_variant"])
        | (rows["roi"] != primary["roi"])
        | (rows["erosion_px"] != primary["erosion_px"])
        | (rows["cloud_variant"] != primary["cloud_variant"])
        | (rows["qc_level"] != primary["qc_level"])
        | ~valid_scene_mask(rows, valid_rule)
        | rows["value"].isna()
        | (rows["n"] <= 0)
    )
    return int(wrong.sum())


def period_violations(gate: pd.DataFrame, sealed: pd.DataFrame, rule: dict) -> dict[str, int]:
    sealed_start = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    gate_start = pd.Timestamp(rule["periods"]["gate_start"], tz="UTC")
    return {
        "sealed_rows_in_gate_file": int((gate["time_utc"] >= sealed_start).sum()),
        "early_rows_in_sealed_file": int((sealed["time_utc"] < sealed_start).sum()),
        "rows_before_gate_start": int((gate["time_utc"] < gate_start).sum()),
    }


def kept_reading_keys(tidy: pd.DataFrame, qc_config: dict, level: str, code: str) -> pd.DataFrame:
    selected = tidy[tidy["parameter_code"] == code]
    flags = qc_rules.apply_level(selected, qc_config, level)
    kept = selected[~flags["exclude"].to_numpy()]
    seconds = np.rint(readings.to_ns(kept["datetime_utc"]) / NANOSECONDS_PER_SECOND)
    return pd.DataFrame(
        {
            "sensor_id": kept["sensor_id"].to_numpy(),
            "reading_second": seconds.astype("int64"),
            "value": kept["value"].to_numpy(dtype="float64"),
        }
    ).drop_duplicates()


def reading_seconds(rows: pd.DataFrame, per_minute: int) -> np.ndarray:
    scene_ns = readings.to_ns(rows["time_utc"])
    offset_ns = np.rint(rows["dt_min"].to_numpy(dtype="float64") * per_minute).astype("int64")
    return np.rint((scene_ns + offset_ns) / NANOSECONDS_PER_SECOND).astype("int64")


def unsupported_value_count(
    rows: pd.DataFrame, tidy: pd.DataFrame, site: dict, qc_config: dict, config: dict
) -> int:
    parameters = table.site_parameters(site, config)
    missing = 0
    for target, part in rows.groupby("target", sort=True):
        kept = kept_reading_keys(tidy, qc_config, rows["qc_level"].iloc[0], parameters[target])
        probe = pd.DataFrame(
            {
                "sensor_id": part["sensor_id"].to_numpy(),
                "reading_second": reading_seconds(part, config["nanoseconds_per_minute"]),
                "value": part["value"].to_numpy(dtype="float64"),
            }
        )
        merged = probe.merge(
            kept, how="left", on=["sensor_id", "reading_second", "value"], indicator=True
        )
        missing += int((merged["_merge"] != "both").sum())
    return missing


def recorded_path(path: Path, repo_root: Path) -> str:
    if path.is_relative_to(repo_root):
        return str(path.relative_to(repo_root))
    return str(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_porcelain(text: str) -> list[str]:
    return sorted(line[3:].strip() for line in text.splitlines() if line.strip())


def git_state(repo_root: Path) -> dict:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    paths = parse_porcelain(status)
    files = {path: file_sha256(repo_root / path) for path in paths if (repo_root / path).is_file()}
    return {"head": head, "dirty": bool(paths), "dirty_files": files}


def input_markers_ok(paths: list[str]) -> bool:
    return not any(marker in path for path in paths for marker in EXCLUDED_INPUT_MARKERS)


def count_table(rows: pd.DataFrame) -> list[dict]:
    grouped = rows.groupby(["site_layer", "target"], sort=True).size()
    return [
        {"site_layer": layer, "target": target, "rows": int(count)}
        for (layer, target), count in grouped.items()
    ]


def matched_columns(targets: list[str]) -> list[str]:
    fields = [f"{target}_{field}" for target in targets for field in TARGET_FIELDS]
    return IDENTITY + fields


def read_matched(level_dir: Path, site_no: str, columns: list[str], filters=None) -> pd.DataFrame:
    return pd.read_parquet(
        level_dir / f"matched_{site_no}.parquet", columns=columns, filters=filters
    )


def primary_filters(primary: dict) -> list[tuple]:
    return [
        ("variant", "==", primary["matching_variant"]),
        ("roi", "==", primary["roi"]),
        ("erosion_px", "==", primary["erosion_px"]),
        ("cloud_variant", "==", primary["cloud_variant"]),
    ]


def site_infos(repo_root: Path, config: dict) -> dict[str, dict]:
    return table.site_layers(table.read_yaml(repo_root / config["sites_file"]))


def input_hashes(repo_root: Path, config: dict, gee_run_id: str, sites: list[str]) -> dict:
    gee_dir = repo_root / config["gee_root"] / gee_run_id
    usgs_dir = repo_root / config["usgs_run_dir"]
    level_dir = repo_root / config["output_root"] / gee_run_id / config["qc_primary"]
    paths = {
        "gee_manifest": gee_dir / "manifest.json",
        "gee_run_state": gee_dir / "run_state.json",
        "usgs_manifest": usgs_dir / "manifest.json",
    }
    for site in sites:
        paths[f"matched_{site}"] = level_dir / f"matched_{site}.parquet"
        paths[f"scenes_{site}"] = level_dir / f"scenes_{site}.parquet"
    return {
        name: {"path": str(path.relative_to(repo_root)), "sha256": file_sha256(path)}
        for name, path in paths.items()
    }


def config_hashes(repo_root: Path) -> dict:
    return {name: file_sha256(repo_root / "config" / name) for name in CONFIG_FILES}


def build(
    config: dict,
    full: dict,
    rule: dict,
    gee_run_id: str,
    out_dir: Path,
    repo_root: Path,
    only_sites: list[str] | None = None,
) -> dict:
    primary = rule["primary"]
    targets = list(config["targets"])
    qc_config = qc_rules.load_config()
    sites = site_infos(repo_root, config)
    selected_sites = sorted(only_sites or sites)
    level_dir = repo_root / config["output_root"] / gee_run_id / primary["qc_level"]
    usgs_dir = repo_root / config["usgs_run_dir"]
    columns = matched_columns(targets)
    parts, unsupported = [], {}
    for site_no in selected_sites:
        frame = read_matched(level_dir, site_no, columns, primary_filters(primary))
        rows = primary_rows(frame, primary, primary["valid_fraction"], targets)
        if rows.empty:
            continue
        tidy = qc_rules.read_site(usgs_dir, site_no)
        unsupported[site_no] = unsupported_value_count(
            rows, tidy, sites[site_no], qc_config, config
        )
        parts.append(rows)
    combined = pd.concat(parts, ignore_index=True)
    gate, sealed = split_periods(combined, rule)
    checks = {
        "duplicate_keys_gate": duplicate_key_count(gate),
        "duplicate_keys_sealed": duplicate_key_count(sealed),
        "offset_violations": offset_violations(
            combined,
            full["native_tolerance_epsilon_minutes"],
            config["nearest_max_fraction_of_native"],
        ),
        "configuration_violations": configuration_violations(
            combined, primary, primary["valid_fraction"]
        ),
        "qc_excluded_or_unsupported_values": int(sum(unsupported.values())),
        **period_violations(gate, sealed, rule),
    }
    failed = {name: count for name, count in checks.items() if count}
    if failed:
        raise IntegrityError(f"integrity checks failed: {failed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_path = out_dir / full["paths"]["primary_file"]
    sealed_path = out_dir / full["paths"]["sealed_file"]
    if sealed_path.exists():
        sealed_path.chmod(0o644)
    gate.to_parquet(gate_path, index=False)
    sealed.to_parquet(sealed_path, index=False)
    sealed_path.chmod(0o444)
    inputs = input_hashes(repo_root, config, gee_run_id, selected_sites)
    if not input_markers_ok([entry["path"] for entry in inputs.values()]):
        raise IntegrityError("an input path points at a backup or pilot folder")
    manifest = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gee_run_id": gee_run_id,
        "primary_configuration": primary,
        "git": git_state(repo_root),
        "configs_sha256": config_hashes(repo_root),
        "inputs": inputs,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "checks": checks,
        "outputs": {
            "gate": {
                "path": recorded_path(gate_path, repo_root),
                "sha256": file_sha256(gate_path),
                "rows": len(gate),
                "by_layer_target": count_table(gate),
            },
            "sealed": {
                "path": recorded_path(sealed_path, repo_root),
                "sha256": file_sha256(sealed_path),
                "rows": len(sealed),
                "by_layer_target": count_table(sealed),
            },
        },
    }
    (out_dir / full["paths"]["manifest_file"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
