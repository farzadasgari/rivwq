from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from rivwq.matching import overpass_diagnostics, table
from rivwq.matching import primary as primary_module

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "config" / "gate_table_audit.yaml"
GATE_A_PATH = REPO_ROOT / "config" / "gate_a.yaml"
MATCHING_PATH = REPO_ROOT / "config" / "matching.yaml"
SITES_PATH = REPO_ROOT / "config" / "sites.yaml"
FULL_RUN_PATH = REPO_ROOT / "config" / "full_run.yaml"
QC_PATH = REPO_ROOT / "config" / "qc.yaml"
LIST_SEPARATOR = "|"
BELOW = "below"
AT_OR_ABOVE = "at_or_above"
UNDEFINED = "undefined"


class TableHashError(RuntimeError):
    pass


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def verify_table(path: Path, expected_prefix: str) -> str:
    digest = primary_module.file_sha256(path)
    if not digest.startswith(expected_prefix):
        raise TableHashError(f"{path.name}: sha256 {digest} does not start with {expected_prefix}")
    return digest


def threshold_label(threshold: float) -> str:
    return f"rows_below_{str(threshold).replace('.', 'p')}"


def gate_a_filter(gate: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, dict]:
    core = gate[gate["site_layer"] == settings["core_layer"]]
    standard = core[core["qc_level"] == settings["qc_level"]]
    removed = {
        "rows_in_table": len(gate),
        "rows_not_core": len(gate) - len(core),
        "rows_core_not_standard_qc": len(core) - len(standard),
        "rows_after_filters": len(standard),
        "rows_sensitivity_only_kept": int(standard["sensitivity_only"].sum()),
    }
    return standard, removed


def read_catalog(path: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, usecols=columns, dtype=str)


def fchl_station_list(sites: dict[str, dict], settings: dict) -> list[tuple[str, str]]:
    core = sorted(
        site_no
        for site_no, info in sites.items()
        if info["layer"] == settings["core_layer"] and info["targets"].get(settings["fchl_target"])
    )
    separate = [str(site) for site in settings["separate_fchl_stations"]]
    return [(site, "core") for site in core] + [(site, "separate") for site in separate]


def fchl_codes_table(
    gate: pd.DataFrame, sites: dict[str, dict], catalog: pd.DataFrame, settings: dict
) -> pd.DataFrame:
    missing = settings["missing_text"]
    fchl_rows = gate[gate["target"] == settings["fchl_target"]].groupby("site_no").size()
    rows = []
    for site_no, group in fchl_station_list(sites, settings):
        info = sites.get(site_no, {})
        code = info.get("fchl_code")
        in_catalog = catalog[(catalog["site_no"] == site_no) & (catalog["parameter_code"] == code)]
        units = sorted(in_catalog["unit_of_measure"].dropna().unique())
        rows.append(
            {
                "set": group,
                "site_no": site_no,
                "site_layer": info.get("layer", missing),
                "parameter_code": code if code else missing,
                "code_source": "config/sites.yaml fchl_code",
                "unit": LIST_SEPARATOR.join(units) if units else missing,
                "unit_source": "raw USGS series_catalog.csv unit_of_measure",
                "series_in_catalog": len(in_catalog),
                "rows": int(fchl_rows.get(site_no, 0)),
            }
        )
    return pd.DataFrame(rows)


def turbidity_threshold_table(
    gate: pd.DataFrame, settings: dict, layer: str | None = None
) -> pd.DataFrame:
    turbidity = gate[gate["target"] == settings["turbidity_target"]]
    if layer is not None:
        turbidity = turbidity[turbidity["site_layer"] == layer]
    thresholds = settings["turbidity_thresholds_fnu"]
    rows = []
    for site_no, part in turbidity.groupby("site_no", sort=True):
        rows.append(threshold_row(site_no, part["value"], thresholds))
    result = pd.DataFrame(rows)
    total = threshold_row("total", turbidity["value"], thresholds)
    return pd.concat([result, pd.DataFrame([total])], ignore_index=True)


def threshold_row(label: str, values: pd.Series, thresholds: list[float]) -> dict:
    row = {
        "site_no": label,
        "rows": len(values),
        "rows_value_missing": int(values.isna().sum()),
        "rows_le_0": int((values <= 0).sum()),
    }
    for threshold in thresholds:
        row[threshold_label(threshold)] = int((values < threshold).sum())
    return row


def fchl_nonpositive_table(
    gate: pd.DataFrame, stations: pd.DataFrame, settings: dict
) -> pd.DataFrame:
    fchl = gate[gate["target"] == settings["fchl_target"]]
    rows = []
    for _, station in stations.iterrows():
        values = fchl[fchl["site_no"] == station["site_no"]]["value"]
        rows.append(
            {
                "set": station["set"],
                "site_no": station["site_no"],
                "rows": len(values),
                "rows_value_missing": int(values.isna().sum()),
                "rows_le_0": int((values <= 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def rows_before_by_station(core: pd.DataFrame) -> pd.DataFrame:
    keys = ["site_no", "cv_group", "target"]
    return core.groupby(keys, sort=True).size().rename("rows_before").reset_index()


def rows_before_by_group(core: pd.DataFrame) -> pd.DataFrame:
    keys = ["cv_group", "target"]
    return core.groupby(keys, sort=True).size().rename("rows_before").reset_index()


def groups_under_minimum(by_group: pd.DataFrame, minimum: int) -> pd.DataFrame:
    return by_group[by_group["rows_before"] < minimum].reset_index(drop=True)


def years_text(dates: pd.Series) -> str:
    return LIST_SEPARATOR.join(str(year) for year in sorted(dates.dt.year.unique()))


def station_effective_n(core: pd.DataFrame, gate_a_settings: dict) -> pd.DataFrame:
    return overpass_diagnostics.effective_n_station(core, gate_a_settings)


def n_eff_status(total: float, defined: int, minimum: int) -> str:
    if defined == 0:
        return UNDEFINED
    return BELOW if total < minimum else AT_OR_ABOVE


def group_table(core: pd.DataFrame, stations: pd.DataFrame, minimum: int) -> pd.DataFrame:
    rows = []
    for (group, target), part in core.groupby(["cv_group", "target"], sort=True):
        members = stations[(stations["cv_group"] == group) & (stations["target"] == target)]
        defined = members[members["n_eff"].notna()]
        total = float(defined["n_eff"].sum())
        rows.append(
            {
                "cv_group": group,
                "target": target,
                "rows": len(part),
                "stations": part["site_no"].nunique(),
                "years_covered": part["utc_date"].dt.year.nunique(),
                "years": years_text(part["utc_date"]),
                "stations_with_n_eff": len(defined),
                "n_eff_sum": total if len(defined) else float("nan"),
                "n_eff_status": n_eff_status(total, len(defined), minimum),
                "rows_below_min": len(part) < minimum,
            }
        )
    return pd.DataFrame(rows)


def group_summary(groups: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target, part in groups.groupby("target", sort=True):
        rows.append(
            {
                "target": target,
                "groups": len(part),
                "groups_rows_below_min": int(part["rows_below_min"].sum()),
                "groups_n_eff_below_min": int((part["n_eff_status"] == BELOW).sum()),
                "groups_n_eff_undefined": int((part["n_eff_status"] == UNDEFINED).sum()),
            }
        )
    return pd.DataFrame(rows)


def provenance_table(path: Path, digest: str, gate: pd.DataFrame, filters: dict) -> pd.DataFrame:
    rows = [
        {"item": "table_path", "value": str(path.relative_to(REPO_ROOT))},
        {"item": "table_sha256", "value": digest},
        {"item": "table_rows", "value": len(gate)},
    ]
    rows += [{"item": name, "value": value} for name, value in filters.items()]
    return pd.DataFrame(rows)


def filter_consistency(core: pd.DataFrame, matching: dict) -> pd.DataFrame:
    settings = matching["gate_a"]
    checks = {
        "roi": (core["roi"] == settings["roi_headline"]),
        "erosion_px": (core["erosion_px"] == settings["erosion_headline"]),
        "cloud_variant": (core["cloud_variant"] == settings["cloud_headline"]),
        "matching_variant": (core["matching_variant"] == "nearest"),
    }
    return pd.DataFrame(
        [{"check": name, "rows_violating": int((~mask).sum())} for name, mask in checks.items()]
    )


class JoinError(RuntimeError):
    pass


class DateRangeError(RuntimeError):
    pass


def last_allowed_timestamp(settings: dict) -> pd.Timestamp:
    return pd.Timestamp(settings["last_allowed_date"], tz="UTC") + pd.Timedelta(days=1)


def assert_within_period(times: pd.Series, settings: dict, name: str) -> None:
    if times.max() >= last_allowed_timestamp(settings):
        raise DateRangeError(f"{name}: latest timestamp {times.max()} is after the allowed period")


def covariate_variables(settings: dict, bands: list[str]) -> list[str]:
    return [*settings["covariate_columns"], *band_columns(bands)]


def band_columns(bands: list[str]) -> list[str]:
    return [f"{band}_mean" for band in bands]


def primary_filters(matching: dict, settings: dict) -> list[tuple]:
    headline = matching["gate_a"]
    return [
        ("roi", "==", headline["roi_headline"]),
        ("erosion_px", "==", headline["erosion_headline"]),
        ("cloud_variant", "==", headline["cloud_headline"]),
    ]


def read_site_covariates(path: Path, settings: dict, matching: dict) -> pd.DataFrame:
    columns = ["site_no", "system_index", "time_utc", *settings["covariate_columns"].values()]
    filters = [
        *primary_filters(matching, settings),
        ("variant", "==", settings["per_site_variant"]),
        ("qc_level", "==", settings["qc_level"]),
        ("time_utc", "<", last_allowed_timestamp(settings)),
    ]
    frame = pd.read_parquet(path, columns=columns, filters=filters)
    return frame.rename(columns={v: k for k, v in settings["covariate_columns"].items()})


def read_site_bands(
    gee_dir: Path, site_no: str, settings: dict, matching: dict, bands: list[str]
) -> tuple[pd.DataFrame, list[Path]]:
    columns = ["site_no", "system_index", "time_utc", *band_columns(bands)]
    filters = [
        *primary_filters(matching, settings),
        ("time_utc", "<", last_allowed_timestamp(settings)),
    ]
    parts, paths = [], []
    for year in range(settings["first_year"], settings["last_year"] + 1):
        path = gee_dir / site_no / settings["gee_file_pattern"].format(site_no=site_no, year=year)
        if path.exists():
            parts.append(pd.read_parquet(path, columns=columns, filters=filters))
            paths.append(path)
    return pd.concat(parts, ignore_index=True), paths


def read_covariates(
    gate: pd.DataFrame, settings: dict, matching: dict, bands: list[str], repo_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[Path]]:
    per_site_dir = repo_root / settings["per_site_dir"]
    gee_dir = repo_root / settings["gee_tidy_dir"]
    site_parts, band_parts, paths = [], [], []
    for site_no in sorted(gate["site_no"].unique()):
        site_path = per_site_dir / settings["per_site_pattern"].format(site_no=site_no)
        site_parts.append(read_site_covariates(site_path, settings, matching))
        paths.append(site_path)
        site_bands, band_paths = read_site_bands(gee_dir, site_no, settings, matching, bands)
        band_parts.append(site_bands)
        paths += band_paths
    return pd.concat(site_parts, ignore_index=True), pd.concat(band_parts, ignore_index=True), paths


def files_read_table(paths: list[Path], repo_root: Path, roles: dict[Path, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "path": str(path.relative_to(repo_root)),
                "role": roles.get(path, "read"),
                "sha256": primary_module.file_sha256(path),
            }
            for path in paths
        ]
    )


def join_one_to_one(
    gate: pd.DataFrame, extra: pd.DataFrame, name: str
) -> tuple[pd.DataFrame, dict]:
    keys = ["site_no", "system_index"]
    gate_keys = [*keys, "target"]
    if gate.duplicated(gate_keys).any():
        raise JoinError(f"{name}: duplicate gate rows on {gate_keys}")
    if extra.duplicated(keys).any():
        raise JoinError(f"{name}: duplicate rows on {keys} in the joined source")
    joined = gate.merge(
        extra.rename(columns={"time_utc": "time_utc_source"}),
        on=keys,
        how="left",
        indicator=True,
    )
    unmatched = int((joined["_merge"] != "both").sum())
    if unmatched or len(joined) != len(gate):
        raise JoinError(
            f"{name}: {unmatched} unmatched rows, {len(joined)} rows out of {len(gate)}"
        )
    mismatched = int((joined["time_utc_source"] != joined["time_utc"]).sum())
    checks = {
        f"{name}_rows_in": len(gate),
        f"{name}_rows_out": len(joined),
        f"{name}_duplicate_gate_keys": 0,
        f"{name}_duplicate_source_keys": 0,
        f"{name}_unmatched_rows": unmatched,
        f"{name}_time_utc_mismatch_rows": mismatched,
    }
    return joined.drop(columns=["_merge", "time_utc_source"]), checks


def attach_covariates(
    gate: pd.DataFrame, per_site: pd.DataFrame, bands: pd.DataFrame, settings: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    assert_within_period(per_site["time_utc"], settings, "per-site covariates")
    assert_within_period(bands["time_utc"], settings, "GEE scene files")
    first, first_checks = join_one_to_one(gate, per_site, "per_site")
    second, second_checks = join_one_to_one(first, bands, "gee_bands")
    if len(second) != settings["expected_overpass_rows"]:
        raise JoinError(f"{len(second)} rows out, expected {settings['expected_overpass_rows']}")
    checks = {
        **first_checks,
        **second_checks,
        "max_time_utc_per_site": str(per_site["time_utc"].max()),
        "max_time_utc_gee": str(bands["time_utc"].max()),
    }
    return second, pd.DataFrame([{"check": k, "value": v} for k, v in checks.items()])


def complete_case_counts(
    frame: pd.DataFrame, keys: list[str], variables: list[str], not_computable: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = frame[variables].isna()
    missing_count = missing.sum(axis=1)
    work = frame[keys].assign(
        complete=missing_count == 0, one=missing_count == 1, several=missing_count > 1
    )
    summary = (
        work.groupby(keys, sort=True)
        .agg(
            rows_before=("complete", "size"),
            rows_after_a=("complete", "sum"),
            rows_lost_one_variable=("one", "sum"),
            rows_lost_several_variables=("several", "sum"),
        )
        .reset_index()
    )
    summary["rows_lost_a"] = summary["rows_before"] - summary["rows_after_a"]
    summary["rows_after_b_with_temperature"] = not_computable
    parts = []
    for variable in variables:
        part = work.assign(
            rows_missing=missing[variable], rows_lost_only_because=missing[variable] & work["one"]
        )
        counted = part.groupby(keys, sort=True)[["rows_missing", "rows_lost_only_because"]].sum()
        counted = counted.reset_index()
        counted.insert(len(keys), "variable", variable)
        parts.append(counted)
    return summary, pd.concat(parts, ignore_index=True)


def groups_under_minimum_after(by_group: pd.DataFrame, minimum: int) -> pd.DataFrame:
    return by_group[by_group["rows_after_a"] < minimum].reset_index(drop=True)


def matched_coverage_table(joined: pd.DataFrame, settings: dict) -> pd.DataFrame:
    rows = []
    for (site_no, target), part in joined.groupby(["site_no", "target"], sort=True):
        row = {
            "site_no": site_no,
            "site_layer": part["site_layer"].iloc[0],
            "cv_group": part["cv_group"].iloc[0],
            "target": target,
            "rows": len(part),
        }
        for name in settings["covariate_columns"]:
            present = int(part[name].notna().sum())
            row[f"{name}_non_missing"] = present
            row[f"{name}_share"] = present / len(part)
        row[f"{settings['temperature_label']}_non_missing"] = settings["temperature_not_computable"]
        rows.append(row)
    return pd.DataFrame(rows)


def temperature_catalog_table(
    gate: pd.DataFrame, catalog: pd.DataFrame, code: str, missing_text: str
) -> pd.DataFrame:
    layers = gate.groupby("site_no")["site_layer"].first()
    series = catalog[catalog["parameter_code"] == code]
    rows = []
    for site_no, layer in layers.items():
        part = series[series["site_no"] == site_no]
        begin = pd.to_datetime(part["begin"], utc=True, errors="coerce").dt.year
        end = pd.to_datetime(part["end"], utc=True, errors="coerce").dt.year
        first = begin.min()
        last = end.max()
        rows.append(
            {
                "site_no": site_no,
                "site_layer": layer,
                "parameter_code": code,
                "present_in_catalog": len(part) > 0,
                "catalog_series_rows": len(part),
                "first_year": int(first) if pd.notna(first) else missing_text,
                "last_year": int(last) if pd.notna(last) else missing_text,
            }
        )
    return pd.DataFrame(rows)


def unit_tables(
    cores: dict[str, pd.DataFrame], gate_a_settings: dict, minimum: int
) -> dict[str, pd.DataFrame]:
    stations, groups = [], []
    for label, core in cores.items():
        by_station = station_effective_n(core, gate_a_settings)
        stations.append(by_station.assign(unit=label))
        groups.append(group_table(core, by_station, minimum).assign(unit=label))
    groups_frame = pd.concat(groups, ignore_index=True)
    summaries = [
        group_summary(part).assign(unit=label) for label, part in groups_frame.groupby("unit")
    ]
    return {
        "t5_station_n_eff": pd.concat(stations, ignore_index=True),
        "t5_groups": groups_frame,
        "t5_summary": pd.concat(summaries, ignore_index=True),
    }


def reference_comparison(
    stations: pd.DataFrame, reference: dict[str, int], label: str
) -> pd.DataFrame:
    rows = []
    for unit, part in stations.groupby("unit", sort=False):
        totals = part[part["site_layer"] == "core"].groupby("target")["n_eff"].sum()
        for target, expected in reference.items():
            total = float(totals.get(target, float("nan")))
            rows.append(
                {
                    "unit": unit,
                    "target": target,
                    "n_eff_label": label,
                    "total": total,
                    "gate_a_reference": expected,
                    "difference": total - expected,
                    "rounds_to_reference": bool(round(total) == expected),
                }
            )
    return pd.DataFrame(rows)


def read_row_unit_table(settings: dict, repo_root: Path) -> tuple[pd.DataFrame, str]:
    path = repo_root / settings["primary_table_path"]
    digest = verify_table(path, settings["primary_sha256_prefix"])
    columns = ["site_no", "site_layer", "cv_group", "target", "qc_level", "sensitivity_only"]
    frame = pd.read_parquet(path, columns=[*columns, "utc_date", "value"])
    if len(frame) != settings["primary_expected_rows"]:
        raise JoinError(f"row-unit table has {len(frame)} rows")
    assert_within_period(frame["utc_date"], settings, "row-unit table")
    return frame, digest


def run(settings: dict, repo_root: Path = REPO_ROOT) -> dict[str, pd.DataFrame]:
    path = repo_root / settings["table_path"]
    digest = verify_table(path, settings["expected_sha256_prefix"])
    gate = pd.read_parquet(path)
    sites = table.site_layers(table.read_yaml(SITES_PATH))
    gate_a_rule = table.read_yaml(GATE_A_PATH)
    matching = table.read_yaml(MATCHING_PATH)
    bands = table.read_yaml(FULL_RUN_PATH)["reflectance_flag"]["bands"]
    qc_config = table.read_yaml(QC_PATH)
    catalog = read_catalog(repo_root / settings["usgs_catalog_path"], settings["catalog_columns"])
    assert_within_period(gate["utc_date"], settings, "overpass table")
    per_site, scene_bands, covariate_paths = read_covariates(
        gate, settings, matching, bands, repo_root
    )
    joined, join_checks = attach_covariates(gate, per_site, scene_bands, settings)
    row_unit, row_digest = read_row_unit_table(settings, repo_root)
    core, filters = gate_a_filter(gate, settings)
    core_joined, _ = gate_a_filter(joined, settings)
    minimum = gate_a_rule["evaluable_group_min_rows"]
    fchl_codes = fchl_codes_table(gate, sites, catalog, settings)
    variables = covariate_variables(settings, bands)
    keys_station = ["site_no", "cv_group", "target"]
    keys_group = ["cv_group", "target"]
    not_computable = settings["temperature_not_computable"]
    station_summary, station_variables = complete_case_counts(
        core_joined, keys_station, variables, not_computable
    )
    group_summary_after, group_variables = complete_case_counts(
        core_joined, keys_group, variables, not_computable
    )
    row_core, _ = gate_a_filter(row_unit, settings)
    units = unit_tables({"overpass_unit": core, "row_unit": row_core}, matching["gate_a"], minimum)
    files = [
        (path, "overpass gate table"),
        (repo_root / settings["primary_table_path"], "row-unit gate table (n_eff only)"),
        (repo_root / settings["usgs_catalog_path"], "USGS series catalog"),
        *[
            (p, "per-site matched" if p.parent.name == "standard" else "GEE site-year")
            for p in covariate_paths
        ],
    ]
    roles = {p: role for p, role in files}
    provenance = provenance_table(path, digest, gate, filters)
    extra = pd.DataFrame(
        [
            {"item": "row_unit_table_path", "value": settings["primary_table_path"]},
            {"item": "row_unit_table_sha256", "value": row_digest},
            {"item": "row_unit_table_rows", "value": len(row_unit)},
        ]
    )
    return {
        "provenance": pd.concat([provenance, extra], ignore_index=True),
        "files_read": files_read_table([p for p, _ in files], repo_root, roles),
        "join_checks": join_checks,
        "filter_consistency": filter_consistency(core, matching),
        "t1_fchl_codes": fchl_codes,
        "t2_turbidity_thresholds": turbidity_threshold_table(
            gate, settings, settings["core_layer"]
        ),
        "t2_fchl_nonpositive": fchl_nonpositive_table(gate, fchl_codes, settings),
        "t3_matched_coverage": matched_coverage_table(joined, settings),
        "t3_temperature_catalog": temperature_catalog_table(
            gate,
            catalog,
            qc_config["temperature_zero_run"]["parameter_code"],
            settings["missing_text"],
        ),
        "t4_complete_case_by_station": station_summary,
        "t4_complete_case_by_group": group_summary_after,
        "t4_missing_by_variable_station": station_variables,
        "t4_missing_by_variable_group": group_variables,
        "t4_groups_under_min_rows_before": groups_under_minimum(group_summary_after, minimum),
        "t4_groups_under_min_rows_after_a": groups_under_minimum_after(
            group_summary_after, minimum
        ),
        **units,
        "t5_reference_comparison": reference_comparison(
            units["t5_station_n_eff"], settings["reference_n_eff"], settings["n_eff_label"]
        ),
    }


def write(tables: dict[str, pd.DataFrame], report_dir: Path, prefix: str) -> list[Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in tables.items():
        path = report_dir / f"{prefix}{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths
