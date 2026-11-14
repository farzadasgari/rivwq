from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import yaml

from rivwq.matching import overpass, readings, table, windows
from rivwq.matching import primary as primary_module
from rivwq.usgs import qc_rules
from rivwq.validation import gate_table_audit as audit

REPO_ROOT = readings.REPO_ROOT
CONFIG_PATH = REPO_ROOT / "config" / "covariates_overpass.yaml"


class GuardError(RuntimeError):
    pass


class DrainageAreaError(RuntimeError):
    pass


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def assert_turbidity_positive(gate: pd.DataFrame, audit_settings: dict) -> None:
    turbidity = gate[gate["target"] == audit_settings["turbidity_target"]]["value"]
    not_positive = int((turbidity <= 0).sum())
    if not_positive:
        raise GuardError(f"{not_positive} turbidity values are zero or negative")


def drainage_areas(sites: dict[str, dict], gate: pd.DataFrame, core_layer: str) -> pd.Series:
    layers = gate.groupby("site_no")["site_layer"].first()
    areas = {}
    missing_core = []
    for site_no, layer in layers.items():
        value = sites.get(site_no, {}).get("drainage_area_sqmi")
        usable = value is not None and np.isfinite(value) and value > 0
        areas[site_no] = float(value) if usable else float("nan")
        if not usable and layer == core_layer:
            missing_core.append(site_no)
    if missing_core:
        raise DrainageAreaError(f"no drainage area for core stations {missing_core}")
    return pd.Series(areas, name="drainage_area_sqmi", dtype="float64")


def read_site_series(
    run_dir: Path, site_no: str, settings: dict, audit_settings: dict
) -> tuple[pd.DataFrame, list[Path]]:
    codes = list(settings["series"].values())
    frames, paths = [], []
    for year in range(audit_settings["first_year"], audit_settings["last_year"] + 1):
        name = settings["tidy_file_pattern"].format(site_no=site_no, year=year)
        path = run_dir / "tidy" / site_no / name
        if not path.exists():
            continue
        paths.append(path)
        frame = pd.read_parquet(path, filters=[("parameter_code", "in", codes)])
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(), paths
    tidy = pd.concat(frames, ignore_index=True)
    audit.assert_within_period(tidy["datetime_utc"], audit_settings, f"USGS series {site_no}")
    return tidy, paths


def series_start_ns(tidy: pd.DataFrame, code: str) -> int | None:
    if tidy.empty:
        return None
    observed = tidy[(tidy["parameter_code"] == code) & tidy["value"].notna()]
    if observed.empty:
        return None
    return int(readings.to_ns(observed["datetime_utc"]).min())


def first_reason(size: int, rules: list[tuple]) -> np.ndarray:
    result = np.full(size, None, dtype=object)
    for condition, reason in reversed(rules):
        result = np.where(condition, reason, result)
    return result


def missing_reason(
    present: np.ndarray, times_ns: np.ndarray, start_ns: int | None, reasons: dict
) -> np.ndarray:
    before = np.zeros(len(present), dtype=bool) if start_ns is None else times_ns < start_ns
    rules = [
        (present, None),
        (before, reasons["before_series_start"]),
        (np.ones(len(present), dtype=bool), reasons["no_valid_reading"]),
    ]
    return first_reason(len(present), rules)


def matched_feature(
    series: list[readings.ReadingSeries],
    start_ns: int | None,
    times: pd.Series,
    feature: dict,
    matching: dict,
    settings: dict,
) -> dict[str, np.ndarray]:
    shifted = times - pd.Timedelta(hours=feature["lag_hours"])
    matched = windows.match_parameter(series, shifted, matching)
    nearest = matched[matched["variant"] == windows.NEAREST].sort_values("scene_pos")
    if len(nearest) != len(times):
        raise audit.JoinError("nearest matches do not cover every scene exactly once")
    present = (nearest["n"] > 0).to_numpy()
    reason = missing_reason(present, readings.to_ns(shifted), start_ns, settings["reasons"])
    return {
        feature["value"]: nearest["value"].to_numpy(dtype="float64"),
        feature["dt"]: nearest["dt_min"].to_numpy(dtype="float64"),
        feature["value"] + settings["reason_suffix"]: reason,
    }


def derived_features(columns: dict, area: float, settings: dict) -> dict[str, np.ndarray]:
    names = settings["derived"]
    suffix = settings["reason_suffix"]
    reasons = settings["reasons"]
    q = pd.Series(columns[names["discharge"]])
    q_lagged = pd.Series(columns[names["discharge_lagged"]])
    q_reason = columns[names["discharge"] + suffix]
    q_lagged_reason = columns[names["discharge_lagged"] + suffix]
    has_area = bool(np.isfinite(area) and area > 0)
    q_missing = q.isna().to_numpy()
    q_lagged_missing = q_lagged.isna().to_numpy()
    q_not_positive = (q <= 0).to_numpy()
    lagged_not_positive = (q_lagged <= 0).to_numpy()
    log_q = np.log10(q.where(q > 0))
    log_q_lagged = np.log10(q_lagged.where(q_lagged > 0))
    specific = (log_q - np.log10(area)) if has_area else log_q * np.nan
    size = len(q)
    return {
        names["drainage_area"]: np.full(size, area if has_area else np.nan),
        names["log_q_spec"]: specific.to_numpy(dtype="float64"),
        names["log_q_spec"] + suffix: first_reason(
            size,
            [
                (q_missing, q_reason),
                (q_not_positive, reasons["q_not_positive"]),
                (np.full(size, not has_area), reasons["no_drainage_area"]),
            ],
        ),
        names["dlogq"]: (log_q - log_q_lagged).to_numpy(dtype="float64"),
        names["dlogq"] + suffix: first_reason(
            size,
            [
                (q_missing, q_reason),
                (q_lagged_missing, q_lagged_reason),
                (q_not_positive | lagged_not_positive, reasons["q_not_positive"]),
            ],
        ),
    }


def site_features(
    tidy: pd.DataFrame,
    scenes: pd.DataFrame,
    area: float,
    matching: dict,
    qc_config: dict,
    level: str,
    settings: dict,
) -> pd.DataFrame:
    series, starts = {}, {}
    for name, code in settings["series"].items():
        starts[name] = series_start_ns(tidy, code)
        built = []
        if not tidy.empty:
            built = readings.build_series(tidy, matching, qc_config, level, code)
        series[name] = built
    columns: dict[str, np.ndarray] = {}
    for feature in settings["matched_features"]:
        name = feature["series"]
        columns.update(
            matched_feature(
                series[name], starts[name], scenes["time_utc"], feature, matching, settings
            )
        )
    columns.update(derived_features(columns, area, settings))
    keys = scenes[["site_no", "system_index"]].reset_index(drop=True)
    return pd.concat([keys, pd.DataFrame(columns)], axis=1)


def scenes_of_site(gate: pd.DataFrame, site_no: str) -> pd.DataFrame:
    rows = gate[gate["site_no"] == site_no][["site_no", "system_index", "time_utc"]]
    if (rows.groupby("system_index")["time_utc"].nunique() > 1).any():
        raise audit.JoinError(f"{site_no}: one scene identifier has several scene times")
    scenes = rows.drop_duplicates("system_index")
    return scenes.sort_values(["time_utc", "system_index"]).reset_index(drop=True)


def build_features(
    gate: pd.DataFrame,
    areas: pd.Series,
    settings: dict,
    audit_settings: dict,
    matching: dict,
    qc_config: dict,
    repo_root: Path,
) -> tuple[pd.DataFrame, list[Path]]:
    run_dir = repo_root / matching["usgs_run_dir"]
    parts, paths = [], []
    for site_no in sorted(gate["site_no"].unique()):
        tidy, site_paths = read_site_series(run_dir, site_no, settings, audit_settings)
        paths += site_paths
        scenes = scenes_of_site(gate, site_no)
        parts.append(
            site_features(
                tidy,
                scenes,
                float(areas[site_no]),
                matching,
                qc_config,
                audit_settings["qc_level"],
                settings,
            )
        )
    return pd.concat(parts, ignore_index=True), paths


def attach_features(gate: pd.DataFrame, features: pd.DataFrame, settings: dict) -> pd.DataFrame:
    keys = ["site_no", "system_index"]
    if features.duplicated(keys).any():
        raise audit.JoinError("duplicate scene rows in the covariate features")
    if gate.duplicated(settings["key"]).any():
        raise audit.JoinError("duplicate rows in the base table on the covariate key")
    joined = gate[settings["key"]].merge(features, on=keys, how="left", indicator=True)
    unmatched = int((joined["_merge"] != "both").sum())
    if unmatched or len(joined) != len(gate):
        raise audit.JoinError(f"{unmatched} unmatched rows, {len(joined)} out of {len(gate)}")
    joined = joined.drop(columns="_merge").sort_values(settings["key"])
    return joined.reset_index(drop=True)


def display_path(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(repo_root):
        return str(resolved.relative_to(repo_root))
    return str(resolved)


def manifest_dict(
    covariates: pd.DataFrame,
    table_path: Path,
    base_path: Path,
    base_digest: str,
    settings: dict,
    repo_root: Path,
    files_read: pd.DataFrame,
) -> dict:
    return {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": primary_module.git_state(repo_root),
        "configs_sha256": overpass.config_hashes(repo_root, settings["config_files"]),
        "base_table": {
            "path": display_path(base_path, repo_root),
            "sha256": base_digest,
            "rows": int(len(covariates)),
        },
        "output": {
            "path": display_path(table_path, repo_root),
            "sha256": primary_module.file_sha256(table_path),
            "rows": int(len(covariates)),
            "columns": list(covariates.columns),
            "key": settings["key"],
        },
        "files_read": files_read.to_dict(orient="records"),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }


def run(out_dir: Path, repo_root: Path = REPO_ROOT) -> dict:
    settings = load_config()
    audit_settings = audit.load_config()
    base_path = repo_root / audit_settings["table_path"]
    base_digest = audit.verify_table(base_path, audit_settings["expected_sha256_prefix"])
    gate = pd.read_parquet(base_path)
    if len(gate) != audit_settings["expected_overpass_rows"]:
        raise audit.JoinError(f"base table has {len(gate)} rows")
    audit.assert_within_period(gate["utc_date"], audit_settings, "overpass table")
    assert_turbidity_positive(gate, audit_settings)
    sites = table.site_layers(table.read_yaml(audit.SITES_PATH))
    areas = drainage_areas(sites, gate, audit_settings["core_layer"])
    matching = table.read_yaml(audit.MATCHING_PATH)
    qc_config = qc_rules.load_config()
    features, paths = build_features(
        gate, areas, settings, audit_settings, matching, qc_config, repo_root
    )
    covariates = attach_features(gate, features, settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / settings["output_file"]
    overpass.write_table(covariates, table_path, read_only=True)
    if primary_module.file_sha256(base_path) != base_digest:
        raise audit.TableHashError("the base table changed during the run")
    roles = {path: "USGS site-year series" for path in paths}
    roles[base_path] = "base overpass table"
    files_read = audit.files_read_table([base_path, *paths], repo_root, roles)
    manifest = manifest_dict(
        covariates, table_path, base_path, base_digest, settings, repo_root, files_read
    )
    manifest_path = out_dir / settings["manifest_file"]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {
        "gate": gate,
        "covariates": covariates,
        "areas": areas,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "table_path": table_path,
        "files_read": files_read,
    }
