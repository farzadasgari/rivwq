from __future__ import annotations

import json
import platform
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow

from rivwq.matching import primary as primary_module
from rivwq.matching import table
from rivwq.validation import amendments as am
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import splits as sp

REPO_ROOT = sp.REPO_ROOT
ROW_INDEX = sp.ROW_INDEX
TARGET_VALUE_COLUMNS = frozenset({"value"})
FULL_RULE = "Full"
R0_RULE = "R0"
OWN_RULE = "own"
MEAN_SUFFIX = "_mean"
MANIFEST_FILE = "manifest_features.json"
CHECKSUM_FILE = "sha256sums.txt"
BASELINE_BELOW = "below"
BASELINE_AT_OR_ABOVE = "at_or_above"
YEAR_IN_FILE_NAME = re.compile(r"_(\d{4})\.parquet$")


class RegistryError(RuntimeError):
    pass


class ExcludedFeatureError(RuntimeError):
    pass


class DuplicateFeatureError(RuntimeError):
    pass


class TargetColumnError(RuntimeError):
    pass


class FileYearError(RuntimeError):
    pass


class SceneJoinError(RuntimeError):
    pass


class UniverseError(RuntimeError):
    pass


class AddedVariantMissingError(RuntimeError):
    pass


class OffsetCheckError(RuntimeError):
    pass


@dataclass(frozen=True)
class FeatureSet:
    name: str
    features: tuple[str, ...]
    rows_rule: str


def optical(settings: dict) -> dict:
    return settings["features"]["optical"]


def mean_name(feature: str) -> str:
    return f"{feature}{MEAN_SUFFIX}"


def seasonal_names(settings: dict) -> list[str]:
    harmonics = settings["features"]["seasonal"]["harmonics"]
    names = []
    for order in range(1, harmonics + 1):
        names += [f"doy_sin_{order}", f"doy_cos_{order}"]
    return names


def index_names(settings: dict) -> list[str]:
    return list(optical(settings)["indices"])


def primary_bands(settings: dict) -> list[str]:
    return list(optical(settings)["primary_bands"])


def all_bands(settings: dict) -> list[str]:
    return primary_bands(settings) + list(optical(settings)["sensitivity_added_bands"])


def covariate_features(settings: dict) -> list[str]:
    groups = settings["features"]["groups"]
    return list(groups["H"]) + list(groups["T"])


def registered_features(settings: dict) -> set[str]:
    groups = settings["features"]["groups"]
    names = {name for members in groups.values() for name in members}
    names |= set(all_bands(settings))
    names |= {mean_name(name) for name in primary_bands(settings) + index_names(settings)}
    return names


def forbidden_features(settings: dict) -> set[str]:
    features = settings["features"]
    forbidden = set(features["excluded"]) | set(features["excluded_scene_metadata"])
    forbidden |= set(optical(settings)["dropped_duplicate_indices"])
    return forbidden


def without(features: list[str], dropped: list[str]) -> tuple[str, ...]:
    return tuple(name for name in features if name not in set(dropped))


def base_sets(settings: dict) -> list[FeatureSet]:
    return [
        FeatureSet(name, tuple(members), FULL_RULE)
        for name, members in settings["features"]["sets"].items()
    ]


def r0_name(settings: dict, name: str) -> str:
    return f"{name}_without_{settings['features']['sensitivity_r0']['dropped_feature']}"


def r0_sets(settings: dict) -> list[FeatureSet]:
    rule = settings["features"]["sensitivity_r0"]
    if rule["common_complete_case"] != OWN_RULE or FULL_RULE not in rule["sets"]:
        raise RegistryError(f"unsupported R0 rule {rule}")
    return [
        FeatureSet(
            r0_name(settings, name),
            without(settings["features"]["sets"][name], [rule["dropped_feature"]]),
            R0_RULE,
        )
        for name in rule["sets"]
    ]


def rule_anchors(settings: dict) -> dict[str, str]:
    return {FULL_RULE: FULL_RULE, R0_RULE: r0_name(settings, FULL_RULE)}


def ablation_sets(settings: dict) -> list[FeatureSet]:
    rule = settings["features"]["ablations"]
    base = list(settings["features"]["sets"][rule["base_set"]])
    result = [
        FeatureSet(f"{rule['base_set']}_without_{group}", without(base, members), FULL_RULE)
        for group, members in rule["drop_one_group"].items()
    ]
    result.append(
        FeatureSet(
            f"{rule['base_set']}_adjacency_check",
            without(base, rule["adjacency_check_drop"]),
            FULL_RULE,
        )
    )
    return result


def added_feature_sets(settings: dict, amendments: dict) -> list[FeatureSet]:
    rule = amendments["added_feature_sensitivities"]
    base = list(settings["features"]["sets"][rule["base_set"]])
    replaced = set(primary_bands(settings))
    if rule["mean_variant_indices_from"] == optical(settings)["sensitivity_statistic"]:
        replaced |= set(index_names(settings))
    means = tuple(mean_name(name) if name in replaced else name for name in base)
    added = tuple(base) + tuple(optical(settings)["sensitivity_added_bands"])
    statistic = optical(settings)["sensitivity_statistic"]
    names = "_".join(optical(settings)["sensitivity_added_bands"])
    return [
        FeatureSet(f"{rule['base_set']}_band_{statistic}s", means, rule["rows"]),
        FeatureSet(f"{rule['base_set']}_with_{names}", added, rule["rows"]),
    ]


def assert_allowed_features(feature_sets: list[FeatureSet], settings: dict) -> None:
    allowed = registered_features(settings)
    forbidden = forbidden_features(settings)
    for feature_set in feature_sets:
        bad = sorted(set(feature_set.features) & forbidden)
        unknown = sorted(set(feature_set.features) - allowed)
        if bad or unknown:
            raise ExcludedFeatureError(
                f"{feature_set.name}: excluded {bad}, unregistered {unknown}"
            )


def assert_registry_consistent(feature_sets: list[FeatureSet], settings: dict) -> None:
    names = [feature_set.name for feature_set in feature_sets]
    if len(names) != len(set(names)):
        raise RegistryError(f"duplicate set names in {names}")
    for feature_set in feature_sets:
        if len(feature_set.features) != len(set(feature_set.features)):
            raise RegistryError(f"{feature_set.name} repeats a feature")
    if seasonal_names(settings) != list(settings["features"]["groups"]["S"]):
        raise RegistryError("seasonal names differ from features.groups.S")
    if list(settings["features"]["groups"]["O"]) != primary_bands(settings) + index_names(settings):
        raise RegistryError("features.groups.O differs from the primary bands plus indices")


def build_registry(settings: dict, amendments: dict) -> list[FeatureSet]:
    registry = (
        base_sets(settings)
        + r0_sets(settings)
        + ablation_sets(settings)
        + added_feature_sets(settings, amendments)
    )
    assert_registry_consistent(registry, settings)
    assert_allowed_features(registry, settings)
    return registry


def registry_by_name(registry: list[FeatureSet]) -> dict[str, FeatureSet]:
    return {feature_set.name: feature_set for feature_set in registry}


def seasonal_features(dates: pd.Series, settings: dict) -> pd.DataFrame:
    seasonal = settings["features"]["seasonal"]
    day = dates.dt.day_of_year.to_numpy(dtype="float64")
    columns = {}
    for order in range(1, seasonal["harmonics"] + 1):
        angle = 2.0 * np.pi * order * day / seasonal["period_days"]
        columns[f"doy_sin_{order}"] = np.sin(angle)
        columns[f"doy_cos_{order}"] = np.cos(angle)
    return pd.DataFrame(columns, index=dates.index)


def normalized_difference(
    first: pd.Series, second: pd.Series, valid_above: float
) -> tuple[pd.Series, int]:
    denominator = first + second
    invalid = denominator.notna() & (denominator <= valid_above)
    result = (first - second) / denominator.where(~invalid)
    return result, int(invalid.sum())


def band_column(band: str, statistic: str, patterns: dict) -> str:
    return patterns[statistic].format(band=band)


def optical_features(
    scenes: pd.DataFrame, settings: dict, statistic: str, patterns: dict, suffix: str = ""
) -> tuple[pd.DataFrame, dict[str, int]]:
    rules = optical(settings)
    reflectance = {
        band: scenes[band_column(band, statistic, patterns)] / rules["reflectance_divisor"]
        for band in rules["primary_bands"]
    }
    columns = {f"{band}{suffix}": values for band, values in reflectance.items()}
    invalid = {}
    for name, (first, second) in rules["indices"].items():
        values, count = normalized_difference(
            reflectance[first], reflectance[second], rules["denominator_valid_above"]
        )
        columns[f"{name}{suffix}"] = values
        invalid[f"{name}{suffix}"] = count
    return pd.DataFrame(columns, index=scenes.index), invalid


def added_band_features(scenes: pd.DataFrame, settings: dict, patterns: dict) -> pd.DataFrame:
    rules = optical(settings)
    return pd.DataFrame(
        {
            band: scenes[band_column(band, rules["statistic"], patterns)]
            / rules["reflectance_divisor"]
            for band in rules["sensitivity_added_bands"]
        },
        index=scenes.index,
    )


def dn_flag(scenes: pd.DataFrame, settings: dict, amendments: dict, patterns: dict) -> pd.Series:
    rules = optical(settings)
    statistic = amendments["dn_flag"]["statistic"]
    columns = [band_column(band, statistic, patterns) for band in primary_bands(settings)]
    return (scenes[columns] > rules["dn_flag_threshold"]).any(axis=1)


def dn_flag_comparison(scenes: pd.DataFrame, rule: dict, patterns: dict) -> pd.Series:
    columns = [
        band_column(band, reducer, patterns)
        for band in rule["bands"]
        for reducer in rule["reducers"]
    ]
    return (scenes[columns] > rule["threshold_dn"]).any(axis=1)


def without_flagged(frame: pd.DataFrame, flag: pd.Series) -> pd.DataFrame:
    return frame[~flag.reindex(frame.index).astype(bool)]


def feature_table(
    rows: pd.DataFrame, settings: dict, amendments: dict, patterns: dict
) -> tuple[pd.DataFrame, dict[str, int]]:
    statistic = optical(settings)["statistic"]
    mean_statistic = optical(settings)["sensitivity_statistic"]
    seasonal = seasonal_features(rows[sp.DATE], settings)
    medians, invalid = optical_features(rows, settings, statistic, patterns)
    means, mean_invalid = optical_features(rows, settings, mean_statistic, patterns, MEAN_SUFFIX)
    added = added_band_features(rows, settings, patterns)
    parts = [seasonal, rows[covariate_features(settings)], medians, means, added]
    features = pd.concat(parts, axis=1)
    if amendments["added_feature_sensitivities"]["mean_variant_indices_from"] != mean_statistic:
        mean_invalid = {}
    return features, {**invalid, **mean_invalid}


def complete_mask(features: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    return features[list(names)].notna().all(axis=1)


def common_rows(
    features: pd.DataFrame, registry: list[FeatureSet], settings: dict
) -> dict[str, pd.Index]:
    by_name = registry_by_name(registry)
    return {
        rule: features.index[complete_mask(features, by_name[anchor].features)]
        for rule, anchor in rule_anchors(settings).items()
    }


def rows_for_set(feature_set: FeatureSet, rows: dict[str, pd.Index]) -> pd.Index:
    return rows[feature_set.rows_rule]


def missing_on_rows(
    features: pd.DataFrame, registry: list[FeatureSet], rows: dict[str, pd.Index]
) -> dict[str, dict[str, int]]:
    result = {}
    for feature_set in registry:
        subset = features.loc[rows_for_set(feature_set, rows), list(feature_set.features)]
        missing = subset.isna().sum()
        result[feature_set.name] = {name: int(count) for name, count in missing.items() if count}
    return result


def assert_sets_complete_on_rows(
    features: pd.DataFrame, registry: list[FeatureSet], rows: dict[str, pd.Index], target: str
) -> None:
    missing = missing_on_rows(features, registry, rows)
    gaps = {name: counts for name, counts in missing.items() if counts}
    if gaps:
        raise AddedVariantMissingError(f"{target}: missing values on the common rows {gaps}")


def max_abs_spearman(features: pd.DataFrame) -> dict:
    ranks = features.rank(method="average")
    correlation = ranks.corr(method="pearson").abs()
    names = list(correlation.columns)
    best = {"value": float("nan"), "pair": None}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            value = correlation.loc[first, second]
            if np.isnan(value):
                continue
            if best["pair"] is None or value > best["value"]:
                best = {"value": float(value), "pair": [first, second]}
    return best


def assert_no_duplicate_features(features: pd.DataFrame, settings: dict, name: str) -> dict:
    guard = settings["features"]["duplicate_guard"]
    if guard["method"] != "spearman" or guard["uses_targets"]:
        raise RegistryError(f"unsupported duplicate guard {guard}")
    best = max_abs_spearman(features)
    if best["pair"] is not None and best["value"] > guard["absolute_correlation_limit"]:
        raise DuplicateFeatureError(f"{name}: {best['pair']} have |Spearman| {best['value']:.6f}")
    return best


def assert_read_list(columns: list[str]) -> None:
    requested = sorted(set(columns) & TARGET_VALUE_COLUMNS)
    if requested:
        raise TargetColumnError(f"the read list contains the target value column {requested}")


def file_year(path: Path) -> int:
    match = YEAR_IN_FILE_NAME.search(path.name)
    if match is None:
        raise FileYearError(f"{path.name} has no year in its name")
    return int(match.group(1))


def assert_file_year_allowed(path: Path, first_year: int, last_year: int) -> None:
    year = file_year(path)
    if not first_year <= year <= last_year:
        raise FileYearError(f"{path.name}: year {year} is outside {first_year} to {last_year}")


def assert_period_before_sealed(band_settings: dict, settings: dict) -> None:
    sealed = settings["scope"]["sealed_first_year"]
    if band_settings["last_year"] >= sealed:
        raise FileYearError(f"band years reach {band_settings['last_year']}, sealed from {sealed}")


def tidy_columns(band_settings: dict, settings: dict) -> list[str]:
    patterns = band_settings["column_patterns"]
    bands = [
        band_column(band, statistic, patterns)
        for band in all_bands(settings)
        for statistic in patterns
    ]
    return [
        *band_settings["join_keys"],
        *band_settings["variant"],
        band_settings["offset_check_column"],
        *bands,
    ]


def tidy_paths(gee_dir: Path, sites: list[str], band_settings: dict, settings: dict) -> list[Path]:
    assert_period_before_sealed(band_settings, settings)
    paths = []
    for site_no in sites:
        for year in range(band_settings["first_year"], band_settings["last_year"] + 1):
            name = band_settings["file_pattern"].format(site_no=site_no, year=year)
            path = gee_dir / site_no / name
            assert_file_year_allowed(path, band_settings["first_year"], band_settings["last_year"])
            if path.exists():
                paths.append(path)
    return paths


def read_scene_bands(
    paths: list[Path], band_settings: dict, settings: dict
) -> tuple[pd.DataFrame, list[str]]:
    assert_period_before_sealed(band_settings, settings)
    columns = tidy_columns(band_settings, settings)
    assert_read_list(columns)
    filters = [(column, "==", value) for column, value in band_settings["variant"].items()]
    parts = []
    for path in paths:
        assert_file_year_allowed(path, band_settings["first_year"], band_settings["last_year"])
        parts.append(pd.read_parquet(path, columns=columns, filters=filters))
    scenes = pd.concat(parts, ignore_index=True)
    keys = band_settings["join_keys"]
    duplicated = int(scenes.duplicated(keys).sum())
    if duplicated:
        raise SceneJoinError(f"{duplicated} scenes share {keys} after the variant filter")
    return scenes.drop(columns=list(band_settings["variant"])), columns


def covariate_columns(settings: dict) -> list[str]:
    return list(settings["scope"]["join_keys"]) + covariate_features(settings)


def read_covariates(path: Path, settings: dict) -> tuple[pd.DataFrame, list[str]]:
    columns = covariate_columns(settings)
    assert_read_list(columns)
    frame = pd.read_parquet(path, columns=columns)
    keys = settings["scope"]["join_keys"]
    if frame.duplicated(keys).any():
        raise SceneJoinError(f"covariates table repeats {keys}")
    return frame, columns


def join_inputs(
    metadata: pd.DataFrame, covariate_frame: pd.DataFrame, scenes: pd.DataFrame, settings: dict
) -> pd.DataFrame:
    keys = list(settings["scope"]["join_keys"])
    joined = metadata.merge(covariate_frame, on=keys, how="left", validate="one_to_one")
    if len(joined) != len(metadata):
        raise SceneJoinError("covariates join changed the row count")
    scene_keys = [key for key in keys if key in scenes.columns]
    with_scenes = joined.merge(
        scenes, on=scene_keys, how="left", validate="many_to_one", indicator=True
    )
    unmatched = int((with_scenes.pop("_merge") != "both").sum())
    if unmatched:
        raise SceneJoinError(f"{unmatched} rows have no scene band row")
    return with_scenes.set_index(ROW_INDEX, drop=False).sort_index()


def universe_rows(metadata: pd.DataFrame, settings: dict, sites: dict) -> dict[str, pd.DataFrame]:
    core = sp.scope_rows(metadata, settings)
    result = {}
    for target in sp.headline_targets(settings):
        result[target] = core[core[sp.TARGET] == target]
    for target in sp.station_targets(settings):
        stations = sp.target_stations(sites, settings, target)
        result[target] = sp.station_universe(core, stations, target)
    return result


def split_files(settings: dict) -> dict[str, list[str]]:
    splits = settings["splits"]
    result = {}
    for target in sp.headline_targets(settings):
        result[target] = [f"headline_{splits['headline']['scheme']}__{target}.parquet"]
    for target in sp.station_targets(settings):
        result[target] = [
            f"{target}_{scheme}__{target}.parquet" for scheme in splits[target]["schemes"]
        ]
    return result


def read_split(path: Path, settings: dict) -> pd.DataFrame:
    columns = ["outer_fold", "fold", "role", ROW_INDEX, *settings["scope"]["join_keys"]]
    assert_read_list(columns)
    return pd.read_parquet(path, columns=columns)


def assert_split_matches(
    split: pd.DataFrame, universe: pd.DataFrame, settings: dict, name: str
) -> None:
    keys = list(settings["scope"]["join_keys"])
    split_rows = split[[ROW_INDEX, *keys]].drop_duplicates().sort_values(ROW_INDEX)
    expected = universe[[ROW_INDEX, *keys]].sort_values(ROW_INDEX)
    if not split_rows.reset_index(drop=True).equals(expected.reset_index(drop=True)):
        raise UniverseError(f"{name}: rows or keys differ from the target universe")


def held_out_rows_per_fold(split: pd.DataFrame, rows: dict[str, pd.Index]) -> list[dict]:
    test = split[split["role"] == sp.TEST]
    result = []
    for fold, part in test.groupby("fold", sort=True):
        entry = {"fold": str(fold), "before": int(len(part))}
        for rule, index in rows.items():
            entry[rule] = int(part[ROW_INDEX].isin(index).sum())
        result.append(entry)
    return result


def group_counts(universe: pd.DataFrame, rows: dict[str, pd.Index], column: str) -> list[dict]:
    result = []
    for label, part in universe.groupby(column, sort=True):
        entry = {column: str(label), "before": int(len(part))}
        for rule, index in rows.items():
            entry[rule] = int(part[ROW_INDEX].isin(index).sum())
        result.append(entry)
    return result


def under_minimum(counts: list[dict], minimum: int, column: str) -> list[dict]:
    result = []
    for entry in counts:
        for rule, value in entry.items():
            if rule != column and value < minimum:
                result.append({column: entry[column], "rule": rule, "rows": value})
    return result


def baseline_number(text: str) -> float:
    return float(text)


def offset_check(scenes: pd.DataFrame, amendments: dict, column: str, patterns: dict) -> dict:
    rule = amendments["reflectance_offset"]["check"]
    split = baseline_number(rule["split_baseline"])
    baseline = scenes[column].map(baseline_number, na_action="ignore")
    groups = {
        BASELINE_BELOW: scenes[baseline < split],
        BASELINE_AT_OR_ABOVE: scenes[baseline >= split],
    }
    result = {"baseline_missing": int(baseline.isna().sum()), "groups": {}, "differences": {}}
    for label, part in groups.items():
        entry = {"scenes": int(len(part))}
        for band in rule["bands"]:
            values = part[band_column(band, rule["statistic"], patterns)].dropna()
            entry[band] = {str(q): float(values.quantile(q)) for q in rule["quantiles"]}
            entry[band]["count"] = int(len(values))
        result["groups"][label] = entry
    stop = []
    for band in rule["bands"]:
        for q in rule["stop_quantiles"]:
            newer = result["groups"][BASELINE_AT_OR_ABOVE][band][str(q)]
            older = result["groups"][BASELINE_BELOW][band][str(q)]
            difference = newer - older
            result["differences"][f"{band}_{q}"] = difference
            if difference >= rule["stop_if_newer_higher_by_dn_at_least"]:
                stop.append(f"{band} at {q}: {difference:.1f} DN")
    result["stop"] = stop
    return result


def assert_offset_check(result: dict) -> None:
    if result["stop"]:
        raise OffsetCheckError(f"baseline 04.00+ scenes are higher: {result['stop']} {result}")


def target_checks(
    target: str,
    universe: pd.DataFrame,
    joined: pd.DataFrame,
    registry: list[FeatureSet],
    settings: dict,
    amendments: dict,
    patterns: dict,
    comparison_rule: dict,
) -> tuple[dict, dict[str, pd.Index]]:
    rows = joined.loc[universe[ROW_INDEX].to_numpy()]
    features, invalid = feature_table(rows, settings, amendments, patterns)
    common = common_rows(features, registry, settings)
    assert_sets_complete_on_rows(features, registry, common, target)
    by_name = registry_by_name(registry)
    duplicate = {}
    for feature_set in registry:
        subset = features.loc[rows_for_set(feature_set, common), list(feature_set.features)]
        duplicate[feature_set.name] = assert_no_duplicate_features(
            subset, settings, f"{target} {feature_set.name}"
        )
    flag = dn_flag(rows, settings, amendments, patterns)
    comparison = dn_flag_comparison(rows, comparison_rule, patterns)
    checks = {
        "rows": int(len(rows)),
        "complete_case_rows": {rule: int(len(index)) for rule, index in common.items()},
        "missing_per_feature": {name: int(count) for name, count in features.isna().sum().items()},
        "invalid_denominators": invalid,
        "dn_flag_rows": int(flag.sum()),
        "dn_flag_rows_in_full_rows": int(flag.loc[common[FULL_RULE]].sum()),
        "dn_flag_rows_report_06d_rule": int(comparison.sum()),
        "full_max_abs_spearman": duplicate[FULL_RULE],
        "max_abs_spearman_per_set": duplicate,
        "feature_counts": {
            name: len(feature_set.features) for name, feature_set in by_name.items()
        },
    }
    return checks, common


def complete_case_table(index: pd.Index, joined: pd.DataFrame, settings: dict) -> pd.DataFrame:
    keys = list(settings["scope"]["join_keys"])
    frame = joined.loc[np.sort(index.to_numpy()), [ROW_INDEX, *keys]]
    return frame.reset_index(drop=True)


def output_name(target: str, rule: str) -> str:
    return f"complete_case__{target}__{rule}.parquet"


def assert_out_dir_allowed(out_dir: Path) -> None:
    sp.assert_out_dir_allowed(out_dir)


def covariates_path(modelling_path: Path, settings: dict) -> Path:
    path = modelling_path.with_name(f"{settings['scope']['covariates_table']}.parquet")
    if not path.exists():
        raise SceneJoinError(f"{path} does not exist")
    return path


def relative(path: Path, repo_root: Path) -> str:
    return primary_module.recorded_path(path.resolve(), repo_root.resolve())


def registry_dict(registry: list[FeatureSet]) -> list[dict]:
    return [
        {"name": item.name, "features": list(item.features), "rows_rule": item.rows_rule}
        for item in registry
    ]


def load_all(repo_root: Path) -> dict:
    settings = sp.load_config()
    amendments = am.load_amendments()
    audit_settings = audit.load_config()
    band_settings = am.band_source_settings(amendments, repo_root)
    comparison_rule = am.dn_comparison_rule(amendments, repo_root)
    sites = table.site_layers(table.read_yaml(audit.SITES_PATH))
    return {
        "settings": settings,
        "amendments": amendments,
        "audit": audit_settings,
        "band": band_settings,
        "comparison": comparison_rule,
        "sites": sites,
    }


def run(out_dir: Path, splits_dir: Path, repo_root: Path = REPO_ROOT) -> dict:
    assert_out_dir_allowed(out_dir)
    config = load_all(repo_root)
    settings, amendments, band_settings = config["settings"], config["amendments"], config["band"]
    patterns = band_settings["column_patterns"]
    registry = build_registry(settings, amendments)
    modelling_path = sp.table_path(settings, config["audit"], repo_root)
    modelling_digest = audit.verify_table(modelling_path, config["audit"]["expected_sha256_prefix"])
    metadata_read = sp.metadata_columns(settings)
    assert_read_list(metadata_read)
    metadata = sp.read_metadata(modelling_path, settings)
    universes = universe_rows(metadata, settings, config["sites"])
    covariate_path = covariates_path(modelling_path, settings)
    covariate_digest = primary_module.file_sha256(covariate_path)
    covariate_frame, covariate_read = read_covariates(covariate_path, settings)
    sites = sorted({site for universe in universes.values() for site in universe[sp.SITE]})
    gee_dir = repo_root / band_settings["tidy_dir"]
    paths = tidy_paths(gee_dir, sites, band_settings, settings)
    scenes, tidy_read = read_scene_bands(paths, band_settings, settings)
    in_scope = pd.concat(universes.values())[band_settings["join_keys"]].drop_duplicates()
    matched_scenes = scenes.merge(in_scope, on=band_settings["join_keys"], how="inner")
    offset = offset_check(
        matched_scenes, amendments, band_settings["offset_check_column"], patterns
    )
    assert_offset_check(offset)
    scope_index = np.unique(np.concatenate([u[ROW_INDEX].to_numpy() for u in universes.values()]))
    scoped = metadata[metadata[ROW_INDEX].isin(scope_index)]
    joined = join_inputs(scoped, covariate_frame, scenes, settings)
    split_names = split_files(settings)
    split_entries, checks, outputs = [], {}, []
    out_dir.mkdir(parents=True, exist_ok=True)
    for target, universe in universes.items():
        target_check, common = target_checks(
            target,
            universe,
            joined,
            registry,
            settings,
            amendments,
            patterns,
            config["comparison"],
        )
        group_column = sp.CV_GROUP
        target_check["groups"] = group_counts(universe, common, group_column)
        target_check["groups_under_minimum"] = under_minimum(
            target_check["groups"], settings["metrics"]["min_rows_for_macro_average"], group_column
        )
        if target in sp.station_targets(settings):
            target_check["stations"] = group_counts(universe, common, sp.SITE)
            target_check["stations_under_minimum"] = under_minimum(
                target_check["stations"], settings["metrics"]["min_rows_for_macro_average"], sp.SITE
            )
        target_check["held_out_rows_per_fold"] = {}
        for name in split_names[target]:
            path = splits_dir / name
            split = read_split(path, settings)
            assert_split_matches(split, universe, settings, name)
            split_entries.append({"file": name, "sha256": primary_module.file_sha256(path)})
            target_check["held_out_rows_per_fold"][name] = held_out_rows_per_fold(split, common)
        checks[target] = target_check
        for rule, index in common.items():
            path = out_dir / output_name(target, rule)
            complete_case_table(index, joined, settings).to_parquet(path, index=False)
            outputs.append(
                {
                    "file": path.name,
                    "target": target,
                    "rule": rule,
                    "rows": int(len(index)),
                    "sha256": primary_module.file_sha256(path),
                }
            )
    if primary_module.file_sha256(modelling_path) != modelling_digest:
        raise audit.TableHashError("the modelling table changed during the run")
    if primary_module.file_sha256(covariate_path) != covariate_digest:
        raise audit.TableHashError("the covariates table changed during the run")
    config_paths = [
        sp.CONFIG_PATH,
        am.AMENDMENTS_PATH,
        audit.CONFIG_PATH,
        audit.SITES_PATH,
        repo_root / amendments["band_source"]["variant"]["file"],
        repo_root / amendments["dn_flag"]["comparison_rule"]["file"],
    ]
    manifest = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": primary_module.git_state(repo_root),
        "configs_sha256": {
            relative(path, repo_root): primary_module.file_sha256(path) for path in config_paths
        },
        "inputs": [
            {
                "path": relative(modelling_path, repo_root),
                "sha256": modelling_digest,
                "rows": int(len(metadata)),
                "columns_read": metadata_read,
            },
            {
                "path": relative(covariate_path, repo_root),
                "sha256": covariate_digest,
                "rows": int(len(covariate_frame)),
                "columns_read": covariate_read,
            },
            {
                "path": relative(gee_dir, repo_root),
                "files": [
                    {"path": relative(path, repo_root), "sha256": primary_module.file_sha256(path)}
                    for path in paths
                ],
                "variant": band_settings["variant"],
                "columns_read": tidy_read,
            },
            {"path": relative(splits_dir, repo_root), "files": split_entries},
        ],
        "target_value_columns_read": [],
        "row_id": settings["scope"]["join_keys"],
        "row_index": "position of the row in the modelling table",
        "registry": registry_dict(registry),
        "reflectance_offset_check": offset,
        "checks": checks,
        "outputs": outputs,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
    }
    manifest_path = out_dir / MANIFEST_FILE
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    lines = [f"{entry['sha256']}  {entry['file']}" for entry in outputs]
    checksum_path = out_dir / CHECKSUM_FILE
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"manifest": manifest, "manifest_path": manifest_path, "checksum_path": checksum_path}
