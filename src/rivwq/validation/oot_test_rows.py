from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.matching import table
from rivwq.usgs import qc_rules
from rivwq.validation import amendments as am
from rivwq.validation import covariates_overpass as cov
from rivwq.validation import features as ft
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import metrics, scoring
from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_config as oc
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_sealed_build as osb
from rivwq.validation import out_of_time_scenarios as scen
from rivwq.validation import rating_baseline as rb
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp

ROW_INDEX = sp.ROW_INDEX
SYSTEM_INDEX = md.SYSTEM_INDEX
APPROVAL = osb.APPROVAL
OBSERVED = metrics.OBSERVED
OBSERVED_RAW = scoring.OBSERVED_RAW
ID_COLUMNS = [ROW_INDEX, *md.ID_COLUMNS]
RATED = "rated"
NO_RATING_TEXT = str(rb.NO_RATING)


class TestRowsError(RuntimeError):
    pass


class StationListError(TestRowsError):
    pass


def feature_columns(inputs: dict, config: dict) -> list[str]:
    names: list[str] = []
    for feature_set in config["feature_sets"]:
        names += [name for name in inputs["registry"][feature_set].features if name not in names]
    return names


def spacecraft_column(config: dict) -> str:
    return config["inputs"]["spacecraft_column"]


def sealed_extra(
    allow: oal.AllowList,
    permit: object,
    path: Path,
    rows: pd.DataFrame,
    settings: dict,
    config: dict,
) -> pd.Series:
    keys = list(settings["scope"]["join_keys"])
    column = spacecraft_column(config)
    frame, _ = allow.read_parquet(path, permit, columns=[*keys, column])
    if len(frame) != len(rows) or not frame[keys].reset_index(drop=True).equals(
        rows[keys].reset_index(drop=True)
    ):
        raise TestRowsError("the row keys of the spacecraft read differ from the metadata read")
    return pd.Series(frame[column].astype(str).to_numpy(), index=rows[ROW_INDEX].to_numpy())


def assert_turbidity_positive(rows: pd.DataFrame, values: pd.Series, audit_settings: dict) -> int:
    frame = pd.DataFrame(
        {"target": rows[sp.TARGET].to_numpy(), "value": values.loc[rows[ROW_INDEX]].to_numpy()}
    )
    cov.assert_turbidity_positive(frame, audit_settings)
    return int((frame["target"] == audit_settings["turbidity_target"]).sum())


def series_files(paths: ol.RunPaths, config: dict, covariates: dict, site_no: str) -> list:
    files = [
        osb.SeriesFile(path, False)
        for path in ol.plain_usgs_files(paths, config, covariates)
        if path.parent.name == site_no
    ]
    files += [
        osb.SeriesFile(entry["absolute"], True)
        for entry in ol.entries_of(paths, "usgs")
        if entry["absolute"].parent.name == site_no
    ]
    return files


def covariates_by_station(
    scoped: pd.DataFrame, paths: ol.RunPaths, config: dict, inputs: dict, allow, permit
) -> tuple[pd.DataFrame, dict[str, str]]:
    settings = inputs["settings"]
    covariates = cov.load_config()
    audit_settings = audit.load_config()
    matching = table.read_yaml(audit.MATCHING_PATH)
    qc_config = qc_rules.load_config()
    areas = cov.drainage_areas(inputs["sites"], scoped, audit_settings["core_layer"])
    stations = sorted(scoped[sp.SITE].unique())
    unknown = sorted(set(stations) - set(oc.stations(config)))
    if unknown:
        raise StationListError(f"out-of-time rows at stations without allow-listed files {unknown}")
    parts, digests = [], {}
    with scoring.Progress("out-of-time covariates by station", len(stations)) as progress:
        for site_no in stations:
            files = series_files(paths, config, covariates, site_no)
            series, read = osb.sealed_site_series(
                files, allow, permit, covariates, inputs["runner"], settings
            )
            digests.update(read)
            site_rows = scoped[scoped[sp.SITE] == site_no]
            parts.append(
                osb.covariate_features(
                    site_rows,
                    {site_no: series},
                    areas,
                    covariates,
                    audit_settings,
                    matching,
                    qc_config,
                )
            )
            progress.step()
    joined = pd.concat(parts, ignore_index=True).sort_values(covariates["key"])
    return joined.reset_index(drop=True), digests


def scoped_rows(rows: pd.DataFrame, inputs: dict) -> pd.DataFrame:
    universes = ft.universe_rows(rows, inputs["settings"], inputs["sites"])
    scope = np.unique(np.concatenate([part[ROW_INDEX].to_numpy() for part in universes.values()]))
    return rows[rows[ROW_INDEX].isin(scope)]


def target_features(
    universe: pd.DataFrame, joined: pd.DataFrame, inputs: dict, patterns: dict
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = joined.loc[universe[ROW_INDEX].to_numpy()]
    features, _ = ft.feature_table(rows, inputs["settings"], inputs["amendments"], patterns)
    return rows, features


def stage_counts(
    features: pd.DataFrame, universe: pd.DataFrame, full: pd.Index, inputs: dict
) -> dict:
    settings = inputs["settings"]
    covariate_names = [name for name in ft.covariate_features(settings) if name in features]
    seasonal = set(ft.seasonal_names(settings))
    full_names = list(inputs["registry"][ft.FULL_RULE].features)
    optical = [name for name in full_names if name not in covariate_names and name not in seasonal]
    return {
        "universe_rows": int(len(universe)),
        "rows_with_all_covariates": int(features[covariate_names].notna().all(axis=1).sum()),
        "rows_with_all_band_features": int(features[optical].notna().all(axis=1).sum()),
        "full_rows": int(len(full)),
    }


def target_frame(
    target: str,
    rows: pd.DataFrame,
    features: pd.DataFrame,
    full: pd.Index,
    values: pd.Series,
    extra: pd.Series,
    inputs: dict,
    config: dict,
) -> pd.DataFrame:
    chosen = np.sort(np.asarray(full, dtype="int64"))
    frame = rows.loc[chosen, md.ID_COLUMNS].copy()
    frame.insert(0, ROW_INDEX, chosen)
    frame[sp.YEAR] = frame[sp.DATE].dt.year.astype("int64")
    frame[APPROVAL] = rows.loc[chosen, APPROVAL].to_numpy()
    frame[spacecraft_column(config)] = extra.loc[chosen].to_numpy()
    raw = values.loc[chosen].to_numpy(dtype=float)
    frame[OBSERVED_RAW] = raw
    frame[OBSERVED] = metrics.to_model_scale(raw, target, inputs["settings"])
    for name in feature_columns(inputs, config):
        frame[name] = features.loc[chosen, name].to_numpy(dtype=float)
    return frame.reset_index(drop=True)


def offset_text(offset: dict) -> dict:
    return {
        "status": offset["status"],
        "stop_decision": offset["stop_decision"],
        "groups": {name: group["scenes"] for name, group in offset["groups"].items()},
        "differences": {str(key): float(value) for key, value in offset["differences"].items()},
    }


def relative_keys(digests: dict[str, str], root: Path) -> dict[str, str]:
    return {ol.display_path(Path(name), root): digest for name, digest in sorted(digests.items())}


def build_sealed(paths: ol.RunPaths, config: dict, inputs: dict, permit: object) -> dict:
    settings, amendments = inputs["settings"], inputs["amendments"]
    allow = ol.allow_list(paths)
    table_path = ol.sealed_table_path(paths)
    audit_settings = audit.load_config()
    band = am.band_source_settings(amendments, sp.REPO_ROOT)
    rows, digest = osb.sealed_rows(allow, permit, table_path, settings, inputs["sites"])
    values = osb.sealed_target_values(allow, permit, table_path, rows, settings, inputs["runner"])
    extra = sealed_extra(allow, permit, table_path, rows, settings, config)
    turbidity_rows = assert_turbidity_positive(rows, values, audit_settings)
    gee = [entry["absolute"] for entry in ol.entries_of(paths, "gee")]
    scenes, band_digests = osb.sealed_scene_bands(allow, permit, gee, band, settings)
    scoped = scoped_rows(rows, inputs)
    covariates, series_digests = covariates_by_station(scoped, paths, config, inputs, allow, permit)
    rule = am.dn_comparison_rule(amendments, sp.REPO_ROOT)
    result = osb.feature_rows(rows, covariates, scenes, inputs, band, rule)
    universes = ft.universe_rows(rows, settings, inputs["sites"])
    full = osb.full_rows(result)
    frames, stages = {}, {}
    for target in config["targets"]:
        rows_of_target, features = target_features(
            universes[target], result["joined"], inputs, band["column_patterns"]
        )
        frames[target] = target_frame(
            target, rows_of_target, features, full[target], values, extra, inputs, config
        )
        stages[target] = stage_counts(features, universes[target], full[target], inputs)
    record = {
        "sealed_table": {
            "path": ol.display_path(table_path, paths.allow_root),
            "sha256": digest,
            "rows": int(len(rows)),
        },
        "sealed_rows_per_target": {
            str(k): int(v) for k, v in rows[sp.TARGET].value_counts().sort_index().items()
        },
        "scoped_rows": int(len(scoped)),
        "turbidity_rows_checked_positive": turbidity_rows,
        "band_files": relative_keys(band_digests, paths.allow_root),
        "series_files": relative_keys(series_digests, paths.allow_root),
        "stages": stages,
        "dn_flag_rows_in_full_rows": osb.dn_flag_counts(result),
        "offset_check": offset_text(result["offset_check"]),
    }
    return {"frames": frames, "record": record}


def rehearsal_unit(inputs: dict, target: str) -> object:
    learner = inputs["settings"]["learners"]["primary"]
    chosen = [
        unit
        for unit in rp.frozen_bo_units(inputs, learner)
        if unit.target == target and unit.feature_set == ft.FULL_RULE
    ]
    (unit,) = chosen
    return unit


def metadata_extra(sources: rd.Sources, inputs: dict, config: dict) -> pd.DataFrame:
    settings = inputs["settings"]
    keys = list(settings["scope"]["join_keys"])
    columns = [*keys, APPROVAL, spacecraft_column(config)]
    with md.guarded_reads(inputs):
        frame = pd.read_parquet(sources.modelling_table, columns=columns)
        metadata = sp.read_metadata(sources.modelling_table, settings)
    if not frame[keys].reset_index(drop=True).equals(metadata[keys].reset_index(drop=True)):
        raise TestRowsError("the approval read differs from the metadata read")
    frame.index = metadata[ROW_INDEX].to_numpy()
    return frame


def build_rehearsal(sources: rd.Sources, config: dict, inputs: dict) -> dict:
    settings = inputs["settings"]
    year = config["rehearsal"]["pseudo_test_year"]
    extra = metadata_extra(sources, inputs, config)
    metadata = sp.read_metadata(sources.modelling_table, settings)
    raw_values = md.read_target_values(sources, inputs, metadata)
    frames, stages = {}, {}
    for target in config["targets"]:
        data = md.load_unit_data(rehearsal_unit(inputs, target), sources, inputs)
        years = data.ids[sp.DATE].dt.year
        chosen = data.rows[(years == year).to_numpy()]
        frame = data.ids.loc[chosen].copy()
        frame.insert(0, ROW_INDEX, chosen)
        frame[sp.YEAR] = frame[sp.DATE].dt.year.astype("int64")
        frame[APPROVAL] = extra.loc[chosen, APPROVAL].to_numpy()
        frame[spacecraft_column(config)] = (
            extra.loc[chosen, spacecraft_column(config)].astype(str).to_numpy()
        )
        frame[OBSERVED_RAW] = raw_values.loc[chosen].to_numpy(dtype=float)
        frame[OBSERVED] = data.values.loc[chosen].to_numpy(dtype=float)
        rating_names = [name for name in rating_inputs(config) if name in data.features]
        for name in rating_names:
            frame[name] = data.features.loc[chosen, name].to_numpy(dtype=float)
        frames[target] = frame.reset_index(drop=True)
        stages[target] = {
            "training_rows_all_years": int(len(data.rows)),
            "pseudo_test_rows": int(len(chosen)),
        }
    record = {"pseudo_test_year": year, "stages": stages, "wording": config["rehearsal"]["wording"]}
    return {"frames": frames, "record": record}


def rating_inputs(config: dict) -> list[str]:
    rating = rb.load_config(sp.REPO_ROOT / config["rating"]["config"])
    return list(dict.fromkeys([rating["x_feature"], *rating["harmonics"]]))


def rating_tables(folder: Path, config: dict, recorded: dict) -> dict[str, rb.RatingTable]:
    rating = rb.load_config(sp.REPO_ROOT / config["rating"]["config"])
    tables = {}
    for option in config["rating"]["options"]:
        name = rating["outputs"]["coefficients"][option]
        path = Path(folder) / name
        data = path.read_bytes()
        if oal.sha256_of(data) != recorded[name]:
            raise TestRowsError(f"{path} differs from the sha256 in the config")
        tables[option] = rb.RatingTable(rb.read_coefficients(path), rating)
    return tables


def rating_predictions(frames: dict[str, pd.DataFrame], tables: dict, config: dict) -> pd.DataFrame:
    parts = []
    names = rating_inputs(config)
    for target, frame in frames.items():
        for option, rating_table in tables.items():
            if frame.empty:
                continue
            predicted = rating_table.predict_frame(target, option, frame[[sp.SITE, *names]])
            rated = predicted["prediction"].map(lambda value: value is not rb.NO_RATING)
            parts.append(
                pd.DataFrame(
                    {
                        ROW_INDEX: frame[ROW_INDEX].to_numpy(),
                        sp.TARGET: target,
                        sp.SITE: frame[sp.SITE].astype(str).to_numpy(),
                        "option": option,
                        "rating_status": np.where(rated, RATED, NO_RATING_TEXT),
                        "prediction": [
                            float(v) if ok else np.nan
                            for v, ok in zip(predicted["prediction"], rated, strict=True)
                        ],
                        "extrapolated": pd.array(
                            [
                                bool(v) if ok else pd.NA
                                for v, ok in zip(predicted["extrapolated"], rated, strict=True)
                            ],
                            dtype="boolean",
                        ),
                    }
                )
            )
    columns = [
        ROW_INDEX,
        sp.TARGET,
        sp.SITE,
        "option",
        "rating_status",
        "prediction",
        "extrapolated",
    ]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.concat(parts, ignore_index=True)[columns]


def rating_counts(ratings: pd.DataFrame) -> dict:
    result = {}
    for (target, option), part in ratings.groupby([sp.TARGET, "option"], sort=True):
        rated = part[part["rating_status"] == RATED]
        per_station = {}
        for site_no, station in rated.groupby(sp.SITE, sort=True):
            share = float(station["extrapolated"].astype(bool).mean())
            per_station[str(site_no)] = {
                "rated_rows": int(len(station)),
                "extrapolated_share": share,
            }
        result.setdefault(target, {})[option] = {
            "rows": int(len(part)),
            "rows_without_rating": int(len(part) - len(rated)),
            "stations_without_rating": sorted(set(part[sp.SITE]) - set(rated[sp.SITE])),
            "per_station": per_station,
        }
    return result


def frame_counts(frames: dict[str, pd.DataFrame], config: dict, min_rows: int) -> dict:
    scenarios_config = scen.load_config(sp.REPO_ROOT / oc.SCENARIOS_NAME)
    column = spacecraft_column(config)
    result = {}
    for target, frame in frames.items():
        entry = {
            "rows": int(len(frame)),
            "rows_per_year": {
                str(k): int(v) for k, v in frame[sp.YEAR].value_counts().sort_index().items()
            },
        }
        if not frame.empty:
            parts = scen.scenario_rows(frame, scenarios_config)
            entry["rows_per_scenario"] = {name: int(len(part)) for name, part in parts.items()}
            entry["missing_approval_per_scenario"] = scen.missing_approval_counts(
                frame, scenarios_config
            )
            entry["spacecraft_per_scenario"] = {
                name: {str(k): int(v) for k, v in part[column].value_counts().sort_index().items()}
                for name, part in parts.items()
            }
            entry["groups_below_min_rows_per_scenario"] = {
                name: sorted(
                    str(group)
                    for group, size in part.groupby(sp.CV_GROUP).size().items()
                    if size < min_rows
                )
                for name, part in parts.items()
            }
            entry["stations"] = sorted(frame[sp.SITE].astype(str).unique())
        result[target] = entry
    return result


def stations_without_files(config: dict) -> dict[str, list[str]]:
    stations = oc.stations(config)
    result = {}
    for source in ("gee", "usgs"):
        for year in config["test"]["years"]:
            names = {f"{source}_{site_no}_{year}" for site_no in stations}
            present = {entry["name"] for entry in config["inputs"]["tidy_entries"]}
            result[f"{source}_{year}"] = sorted(name.split("_")[1] for name in names - present)
    return result
