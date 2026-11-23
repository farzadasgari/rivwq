from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import covariates_overpass as cov
from rivwq.validation import features as ft
from rivwq.validation import oot_allow_list as oal
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_model_data as md
from rivwq.validation import splits as sp

ROW_INDEX = sp.ROW_INDEX
TIME = "time_utc"
APPROVAL = "approval"
PARAMETER_CODE = "parameter_code"
NOT_COMPUTABLE = "not computable"
COMPUTED = "computed"


class SealedYearError(RuntimeError):
    pass


@dataclass(frozen=True)
class SeriesFile:
    path: Path
    allowed: bool


def sealed_first_year(settings: dict) -> int:
    return int(settings["scope"]["sealed_first_year"])


def assert_sealed_years(years: pd.Series, settings: dict) -> None:
    first = sealed_first_year(settings)
    early = sorted(int(year) for year in years[years < first].unique())
    if early:
        raise SealedYearError(f"years {early} are before the out-of-time start year {first}")


def assert_sealed_file_year(path: Path, settings: dict) -> None:
    year = ft.file_year(Path(path))
    if year < sealed_first_year(settings):
        raise SealedYearError(f"{Path(path).name}: year {year} is not an out-of-time year")


def metadata_read_columns(settings: dict) -> list[str]:
    return [*sp.metadata_columns(settings), TIME, APPROVAL]


def prepared_rows(frame: pd.DataFrame, settings: dict) -> pd.DataFrame:
    prepared = frame.copy()
    prepared.insert(0, ROW_INDEX, np.arange(len(prepared), dtype="int64"))
    keys = settings["scope"]["join_keys"]
    duplicated = int(prepared.duplicated(keys).sum())
    if duplicated:
        raise sp.RowIdError(f"{duplicated} rows share the row ID {keys}")
    if not prepared[sp.DATE].equals(prepared[sp.DATE].dt.normalize()):
        raise sp.RowIdError(f"{sp.DATE} holds times of day, not dates")
    prepared[sp.YEAR] = prepared[sp.DATE].dt.year.astype("int64")
    return prepared


def sealed_rows(
    allow: oal.AllowList, permit: object, path: Path, settings: dict, sites: dict
) -> tuple[pd.DataFrame, str]:
    frame, digest = allow.read_parquet(path, permit, columns=metadata_read_columns(settings))
    rows = prepared_rows(frame, settings)
    assert_sealed_years(rows[sp.YEAR], settings)
    sp.assert_cv_groups_match_sites(rows, sites)
    return rows, digest


def values_from_frame(
    frame: pd.DataFrame, rows: pd.DataFrame, settings: dict, value_column: str
) -> pd.Series:
    keys = list(settings["scope"]["join_keys"])
    read_keys = frame[keys].reset_index(drop=True)
    if len(frame) != len(rows) or not read_keys.equals(rows[keys].reset_index(drop=True)):
        raise md.TargetValueError("the row keys of the value read differ from the metadata read")
    values = pd.to_numeric(frame[value_column], errors="coerce").to_numpy(dtype=float)
    md.assert_finite_values(values)
    return pd.Series(values, index=rows[ROW_INDEX].to_numpy(), name=value_column)


def value_column(runner: dict) -> str:
    columns = list(runner["target_value_columns"])
    if len(columns) != 1:
        raise md.TargetValueError(f"expected one target value column, config lists {columns}")
    return columns[0]


def sealed_target_values(
    allow: oal.AllowList,
    permit: object,
    path: Path,
    rows: pd.DataFrame,
    settings: dict,
    runner: dict,
) -> pd.Series:
    column = value_column(runner)
    keys = list(settings["scope"]["join_keys"])
    frame, _ = allow.read_parquet(path, permit, columns=[*keys, column])
    return values_from_frame(frame, rows, settings, column)


def band_filters(band_settings: dict) -> list[tuple]:
    return [(column, "==", value) for column, value in band_settings["variant"].items()]


def read_band_file(
    allow: oal.AllowList, permit: object, path: Path, band_settings: dict, settings: dict
) -> tuple[pd.DataFrame, str]:
    columns = ft.tidy_columns(band_settings, settings)
    ft.assert_read_list(columns)
    return allow.read_parquet(path, permit, columns=columns, filters=band_filters(band_settings))


def scene_frame(parts: list[pd.DataFrame], band_settings: dict) -> pd.DataFrame:
    scenes = pd.concat(parts, ignore_index=True)
    keys = band_settings["join_keys"]
    duplicated = int(scenes.duplicated(keys).sum())
    if duplicated:
        raise ft.SceneJoinError(f"{duplicated} scenes share {keys} after the variant filter")
    return scenes.drop(columns=list(band_settings["variant"]))


def band_files(
    allow: oal.AllowList, permit: object, paths: list[Path], band_settings: dict, settings: dict
) -> tuple[pd.DataFrame, dict[str, str]]:
    parts, digests = [], {}
    for path in paths:
        frame, digest = read_band_file(allow, permit, path, band_settings, settings)
        parts.append(frame)
        digests[str(path)] = digest
    return scene_frame(parts, band_settings), digests


def sealed_scene_bands(
    allow: oal.AllowList, permit: object, paths: list[Path], band_settings: dict, settings: dict
) -> tuple[pd.DataFrame, dict[str, str]]:
    for path in paths:
        assert_sealed_file_year(path, settings)
    return band_files(allow, permit, paths, band_settings, settings)


def series_filters(settings: dict) -> list[tuple]:
    return [(PARAMETER_CODE, "in", list(settings["series"].values()))]


def read_plain_series(path: Path, settings: dict, rules: dict) -> tuple[pd.DataFrame, str]:
    guards.assert_input_allowed(path, rules)
    data = Path(path).read_bytes()
    frame = pd.read_parquet(io.BytesIO(data), filters=series_filters(settings))
    return frame, hashlib.sha256(data).hexdigest()


def series_files(
    files: list[SeriesFile], allow: oal.AllowList, permit: object, settings: dict, rules: dict
) -> tuple[pd.DataFrame, dict[str, str]]:
    frames, digests = [], {}
    for item in files:
        if item.allowed:
            frame, digest = allow.read_parquet(item.path, permit, filters=series_filters(settings))
        else:
            frame, digest = read_plain_series(item.path, settings, rules)
        digests[str(item.path)] = digest
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame(), digests
    return pd.concat(frames, ignore_index=True), digests


def sealed_site_series(
    files: list[SeriesFile],
    allow: oal.AllowList,
    permit: object,
    covariate_settings: dict,
    runner: dict,
    settings: dict,
) -> tuple[pd.DataFrame, dict[str, str]]:
    for item in files:
        if item.allowed:
            assert_sealed_file_year(item.path, settings)
    rules = runner["forbidden_inputs"]
    return series_files(files, allow, permit, covariate_settings, rules)


def covariate_features(
    rows: pd.DataFrame,
    series: dict[str, pd.DataFrame],
    areas: pd.Series,
    settings: dict,
    audit_settings: dict,
    matching: dict,
    qc_config: dict,
) -> pd.DataFrame:
    parts = []
    for site_no in sorted(rows[sp.SITE].unique()):
        scenes = cov.scenes_of_site(rows, site_no)
        parts.append(
            cov.site_features(
                series.get(site_no, pd.DataFrame()),
                scenes,
                float(areas[site_no]),
                matching,
                qc_config,
                audit_settings["qc_level"],
                settings,
            )
        )
    features = pd.concat(parts, ignore_index=True)
    return cov.attach_features(rows, features, settings)


def offset_result(scenes: pd.DataFrame, amendments: dict, column: str, patterns: dict) -> dict:
    result = ft.offset_check(scenes, amendments, column, patterns)
    groups = result["groups"].values()
    empty = any(group["scenes"] == 0 for group in groups)
    missing = any(np.isnan(value) for value in result["differences"].values())
    result["status"] = NOT_COMPUTABLE if empty or missing else COMPUTED
    result["stop_decision"] = None
    return result


def feature_rows(
    rows: pd.DataFrame,
    covariates: pd.DataFrame,
    scenes: pd.DataFrame,
    inputs: dict,
    band_settings: dict,
    comparison_rule: dict,
) -> dict:
    settings, amendments = inputs["settings"], inputs["amendments"]
    patterns = band_settings["column_patterns"]
    registry = list(inputs["registry"].values())
    universes = ft.universe_rows(rows, settings, inputs["sites"])
    scope = np.unique(np.concatenate([u[ROW_INDEX].to_numpy() for u in universes.values()]))
    scoped = rows[rows[ROW_INDEX].isin(scope)]
    covariate_frame = covariates[ft.covariate_columns(settings)]
    joined = ft.join_inputs(scoped, covariate_frame, scenes, settings)
    in_scope = pd.concat(universes.values())[band_settings["join_keys"]].drop_duplicates()
    matched = scenes.merge(in_scope, on=band_settings["join_keys"], how="inner")
    offset = offset_result(matched, amendments, band_settings["offset_check_column"], patterns)
    targets = {}
    for target, universe in universes.items():
        checks, common = ft.target_checks(
            target, universe, joined, registry, settings, amendments, patterns, comparison_rule
        )
        targets[target] = {"checks": checks, "rows": common}
    return {"joined": joined, "targets": targets, "offset_check": offset}


def full_rows(result: dict) -> dict[str, pd.Index]:
    return {target: entry["rows"][ft.FULL_RULE] for target, entry in result["targets"].items()}


def dn_flag_counts(result: dict) -> dict[str, int]:
    return {
        target: entry["checks"]["dn_flag_rows_in_full_rows"]
        for target, entry in result["targets"].items()
    }
