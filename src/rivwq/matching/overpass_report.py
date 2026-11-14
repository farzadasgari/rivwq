from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rivwq.matching import (
    full_counts,
    full_run,
    overpass,
    overpass_diagnostics,
    readings,
)
from rivwq.matching import primary as primary_module

ROW_UNIT = "row_unit_registered"
OVERPASS_UNIT = "overpass_unit"
DATATAKE_UNIT = "datatake_key_sensitivity"
WITHOUT_SUFFIX = "_without_"
SEALED_EXTRA_COLUMNS = ["mgrs_tile"]
SAME_READING_COLUMNS = ["time_utc", "dt_min", "sensor_id", "value"]
REDUCERS = overpass_diagnostics.REDUCERS


def split_consequences(text) -> set[str]:
    if not isinstance(text, str):
        return set()
    return {part for part in text.split("|") if part}


def governing_verdicts(verdicts: pd.DataFrame, unit: dict) -> pd.DataFrame:
    order = unit["verdict_order"]
    rows = []
    for target in verdicts["target"].unique():
        part = verdicts[verdicts["target"] == target].set_index("configuration")
        registered = part.loc[ROW_UNIT]
        proposed = part.loc[OVERPASS_UNIT]
        rank_row, rank_new = order[registered["verdict"]], order[proposed["verdict"]]
        governing = registered if rank_row >= rank_new else proposed
        consequences = split_consequences(registered.get("consequences")) | split_consequences(
            proposed.get("consequences")
        )
        rows.append(
            {
                "target": target,
                "row_unit_verdict": registered["verdict"],
                "overpass_unit_verdict": proposed["verdict"],
                "governing_verdict": governing["verdict"],
                "overpass_less_favourable": rank_new > rank_row,
                "row_unit_consequences": "|".join(
                    sorted(split_consequences(registered.get("consequences")))
                ),
                "overpass_unit_consequences": "|".join(
                    sorted(split_consequences(proposed.get("consequences")))
                ),
                "applied_consequences": "|".join(sorted(consequences)),
            }
        )
    return pd.DataFrame(rows)


def unit_counts(label: str, gate: pd.DataFrame, sealed: pd.DataFrame, rule: dict) -> pd.DataFrame:
    pooled = full_counts.pooled_counts(gate, rule)
    sealed_rows = (
        sealed.groupby(["site_layer", "target"]).size().rename("rows_sealed").reset_index()
    )
    result = pooled.merge(sealed_rows, on=["site_layer", "target"], how="left")
    result["rows_sealed"] = result["rows_sealed"].fillna(0).astype(int)
    result.insert(0, "unit", label)
    return result.rename(columns={"rows": "rows_gate", "station_days": "station_days_gate"})


def rows_per_target(gate: pd.DataFrame, sealed: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for label, frame in (("gate", gate), ("sealed", sealed)):
        grouped = frame.groupby(["site_layer", "target"], sort=True)
        result = grouped.agg(rows=("system_index", "size")).reset_index()
        days = frame.groupby(["site_layer", "target", "site_no", "utc_date"]).size()
        distinct = days.groupby(["site_layer", "target"]).size().rename("station_days")
        result = result.merge(distinct.reset_index(), on=["site_layer", "target"])
        result["rows_equal_station_days"] = result["rows"] == result["station_days"]
        parts.append(result.assign(file=label))
    return pd.concat(parts, ignore_index=True)


def station_target_counts(
    gate: pd.DataFrame,
    sealed: pd.DataFrame,
    dropped_gate: pd.DataFrame,
    dropped_sealed: pd.DataFrame,
) -> pd.DataFrame:
    keys = ["site_no", "site_layer", "cv_group", "target"]
    result = None
    for name, frame in (
        ("rows_gate", gate),
        ("rows_sealed", sealed),
        ("dropped_gate", dropped_gate),
        ("dropped_sealed", dropped_sealed),
    ):
        part = frame.groupby(keys, sort=True).size().rename(name).reset_index()
        result = part if result is None else result.merge(part, on=keys, how="outer")
    columns = ["rows_gate", "rows_sealed", "dropped_gate", "dropped_sealed"]
    result[columns] = result[columns].fillna(0).astype(int)
    return result.sort_values(keys).reset_index(drop=True)


def check_new_files(manifest: dict, repo_root: Path) -> None:
    for name, entry in manifest["outputs"].items():
        digest = primary_module.file_sha256(repo_root / entry["path"])
        if digest != entry["sha256"]:
            raise primary_module.IntegrityError(f"{name} does not match the overpass manifest")


def without_site(frame: pd.DataFrame, site_no: str) -> pd.DataFrame:
    return frame[frame["site_no"] != site_no]


def verdict_table(
    frames: dict[str, pd.DataFrame], sites: dict, rule: dict, excluded: str
) -> pd.DataFrame:
    rows = []
    for label, frame in frames.items():
        rows += full_run.verdict_rows(label, frame, sites, rule)
        if label in (ROW_UNIT, OVERPASS_UNIT):
            rows += full_run.verdict_rows(
                f"{label}{WITHOUT_SUFFIX}{excluded}", without_site(frame, excluded), sites, rule
            )
    return pd.DataFrame(rows)


def diagnostics_tables(
    old_gate: pd.DataFrame,
    old_sealed: pd.DataFrame,
    attributes: pd.DataFrame,
    full: dict,
    unit: dict,
    final_year: int,
) -> dict[str, pd.DataFrame]:
    settings = unit["diagnostics"]
    band_names = full["reflectance_flag"]["bands"]
    both = pd.concat([old_gate, old_sealed], ignore_index=True)
    through_final_year = both[both["utc_date"].dt.year <= final_year]
    scenes = overpass_diagnostics.matched_scene_attributes(both, attributes)
    evidence = overpass_diagnostics.group_evidence(scenes)
    pairs = overpass_diagnostics.pair_agreement(scenes, band_names)
    target_rows = overpass_diagnostics.target_group_counts(
        old_gate, "gate"
    ) + overpass_diagnostics.target_group_counts(old_sealed, "sealed")
    return {
        "station_counts": pd.concat(
            [
                overpass_diagnostics.station_counts(old_gate, "gate"),
                overpass_diagnostics.station_counts(old_sealed, "sealed"),
            ],
            ignore_index=True,
        ),
        "pooled_counts": pd.DataFrame(
            [
                overpass_diagnostics.pooled_counts(old_gate, "gate"),
                overpass_diagnostics.pooled_counts(old_sealed, "sealed"),
                overpass_diagnostics.pooled_counts(both, "gate+sealed"),
                overpass_diagnostics.pooled_counts(
                    through_final_year, f"gate+sealed_to_{final_year}"
                ),
                overpass_diagnostics.pooled_counts(
                    through_final_year[through_final_year["site_layer"] == "core"],
                    f"core_to_{final_year}",
                ),
            ]
        ),
        "target_group_counts": pd.DataFrame(target_rows),
        "group_evidence": evidence,
        "overpass_evidence": overpass_diagnostics.evidence_summary(evidence, scenes),
        "same_reading_by_class": pd.concat(
            [
                overpass_diagnostics.same_reading_by_class(old_gate, evidence, "gate"),
                overpass_diagnostics.same_reading_by_class(old_sealed, evidence, "sealed"),
            ],
            ignore_index=True,
        ),
        "tile_band_agreement": overpass_diagnostics.agreement_summary(
            pairs, band_names, settings["agreement_quantile"]
        ),
        "tile_pixel_counts": overpass_diagnostics.count_summary(pairs, settings["count_quantiles"]),
        "tile_overlap_split": overpass_diagnostics.overlap_split(
            pairs, band_names, settings["same_pixel_set_min_total_count_ratio"]
        ),
    }


def effective_n_tables(
    old_gate: pd.DataFrame, new_gate: pd.DataFrame, config: dict
) -> dict[str, pd.DataFrame]:
    settings = config["gate_a"]
    stations = pd.concat(
        [
            overpass_diagnostics.effective_n_station(old_gate, settings).assign(unit=ROW_UNIT),
            overpass_diagnostics.effective_n_station(new_gate, settings).assign(unit=OVERPASS_UNIT),
        ],
        ignore_index=True,
    )
    targets = pd.concat(
        [
            overpass_diagnostics.effective_n_target(part.drop(columns="unit")).assign(unit=label)
            for label, part in stations.groupby("unit", sort=False)
        ],
        ignore_index=True,
    )
    return {"effective_n_station": stations, "effective_n_target": targets}


def run_reports(
    config: dict,
    full: dict,
    rule: dict,
    unit: dict,
    gee_run_id: str,
    overpass_dir: Path,
    report_dir: Path,
    repo_root: Path,
) -> list[Path]:
    paths = unit["paths"]
    input_dir = repo_root / paths["input_root"] / gee_run_id
    old_manifest, old_frames = overpass.verified_inputs(input_dir, full, repo_root)
    old_gate = old_frames["gate"]
    manifest = json.loads((overpass_dir / paths["manifest_file"]).read_text(encoding="utf-8"))
    check_new_files(manifest, repo_root)
    new_gate = pd.read_parquet(repo_root / manifest["outputs"]["gate"]["path"])
    new_sealed = pd.read_parquet(
        repo_root / manifest["outputs"]["sealed"]["path"], columns=full_counts.SEALED_COUNT_COLUMNS
    )
    old_sealed = pd.read_parquet(
        repo_root / old_manifest["outputs"]["sealed"]["path"],
        columns=[*full_counts.SEALED_COUNT_COLUMNS, *SEALED_EXTRA_COLUMNS, *SAME_READING_COLUMNS],
    )
    dropped_gate = pd.read_parquet(repo_root / manifest["outputs"]["dropped_gate"]["path"])
    dropped_sealed = pd.read_parquet(
        repo_root / manifest["outputs"]["dropped_sealed"]["path"],
        columns=["site_no", "site_layer", "cv_group", "target"],
    )
    sites = primary_module.site_infos(repo_root, config)
    datatake_gate, _ = overpass.collapse(old_gate, unit["unit"]["datatake_key"], unit)
    datatake_sealed, _ = overpass.collapse(old_sealed, unit["unit"]["datatake_key"], unit)
    gee_dir = repo_root / config["gee_root"] / gee_run_id
    attributes = overpass_diagnostics.read_scene_attributes(
        gee_dir,
        rule["primary"],
        unit,
        [f"{b}_{r}" for b in full["reflectance_flag"]["bands"] for r in REDUCERS],
    )
    tables: dict[str, tuple[str, pd.DataFrame]] = {}
    for name, frame in diagnostics_tables(
        old_gate, old_sealed, attributes, full, unit, config["audit"]["report_year"]
    ).items():
        tables[name] = (unit["paths"]["report_prefix"], frame)
    comparison_prefix = paths["comparison_prefix"]
    frames = {ROW_UNIT: old_gate, OVERPASS_UNIT: new_gate, DATATAKE_UNIT: datatake_gate}
    verdicts = verdict_table(frames, sites, rule, unit["excluded_sensitivity_site"])
    outputs = {
        "unit_counts": pd.concat(
            [
                unit_counts(ROW_UNIT, old_gate, old_sealed, rule),
                unit_counts(OVERPASS_UNIT, new_gate, new_sealed, rule),
                unit_counts(DATATAKE_UNIT, datatake_gate, datatake_sealed, rule),
            ],
            ignore_index=True,
        ),
        "rows_per_target": rows_per_target(new_gate, new_sealed),
        "station_target_counts": station_target_counts(
            new_gate, new_sealed, dropped_gate, dropped_sealed
        ),
        "gate_a_verdict": verdicts,
        "gate_a_governing": governing_verdicts(verdicts, unit),
        "gate_a_regime": pd.DataFrame(
            full_run.regime_rows(ROW_UNIT, old_gate, rule)
            + full_run.regime_rows(OVERPASS_UNIT, new_gate, rule)
        ),
        "out_of_time_scenarios": pd.concat(
            [
                full_counts.approval_scenarios(old_sealed, rule).assign(unit=ROW_UNIT),
                full_counts.approval_scenarios(new_sealed, rule).assign(unit=OVERPASS_UNIT),
                full_counts.approval_scenarios(datatake_sealed, rule).assign(unit=DATATAKE_UNIT),
            ],
            ignore_index=True,
        ),
        "out_of_time_adequacy": pd.concat(
            [
                full_run.out_of_time_rows(old_sealed, rule).assign(unit=ROW_UNIT),
                full_run.out_of_time_rows(new_sealed, rule).assign(unit=OVERPASS_UNIT),
            ],
            ignore_index=True,
        ),
        "integrity_checks": pd.DataFrame(
            [{"check": name, "violations": count} for name, count in manifest["checks"].items()]
        ),
        **effective_n_tables(old_gate, new_gate, config),
    }
    for name, frame in outputs.items():
        tables[name] = (comparison_prefix, frame)
    report_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (prefix, frame) in tables.items():
        path = report_dir / f"{prefix}{name}.csv"
        frame.to_csv(path, index=False)
        written.append(path)
    return written


def load_objects() -> tuple[dict, dict, dict, dict]:
    config, full, rule = full_run.load_context_objects()
    return config, full, rule, overpass.load_unit_config()


def default_overpass_dir(unit: dict, run_id: str) -> Path:
    return readings.REPO_ROOT / unit["paths"]["output_root"] / run_id
