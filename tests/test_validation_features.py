import copy
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from rivwq.matching import primary as primary_module
from rivwq.validation import amendments as am
from rivwq.validation import features as ft
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import splits as sp

SETTINGS = sp.load_config()
AMENDMENTS = am.load_amendments()
BAND_SETTINGS = am.band_source_settings(AMENDMENTS)
PATTERNS = BAND_SETTINGS["column_patterns"]
COMPARISON = am.dn_comparison_rule(AMENDMENTS)
REGISTRY = ft.build_registry(SETTINGS, AMENDMENTS)
BY_NAME = ft.registry_by_name(REGISTRY)
KEYS = SETTINGS["scope"]["join_keys"]
ENTRY_POINT = ft.REPO_ROOT / "pipeline" / "validation_features.py"
TABLE_PATH = ft.REPO_ROOT / audit.load_config()["table_path"]
SPLITS_DIR = ft.REPO_ROOT / "data" / "interim" / "validation_splits" / "gee_20261109"
ROWS = 60
FIXTURE_SEED = 3
SHUFFLE_SEED = 5
TYPICAL_DN = 500.0
needs_real_data = pytest.mark.skipif(
    not (TABLE_PATH.exists() and SPLITS_DIR.exists()), reason="modelling table or splits missing"
)
EXPECTED_SIZES = {
    "S": 4,
    "S_H": 6,
    "R": 7,
    "O": 15,
    "O_S": 19,
    "Full": 22,
    "R_without_dlogq_24h": 6,
    "Full_without_dlogq_24h": 21,
    "Full_without_visible": 19,
    "Full_without_red_edge": 19,
    "Full_without_nir": 20,
    "Full_without_swir": 20,
    "Full_without_indices": 17,
    "Full_adjacency_check": 19,
    "Full_band_means": 22,
    "Full_with_B1_B9": 24,
}
SCENE_METADATA_COLUMNS = [
    "valid_fraction",
    "valid_count",
    "total_count",
    "B2_std",
    "solar_zenith",
    "solar_azimuth",
    "view_zenith_b8a",
    "view_azimuth_b8a",
    "cloudy_pixel_percentage",
    "processing_baseline",
]
IDENTITY_COLUMNS = ["site_no", "stage_ft", "drainage_area_sqmi", "year", "value", "time_utc"]


def band_columns() -> list[str]:
    return [
        ft.band_column(band, statistic, PATTERNS)
        for band in ft.all_bands(SETTINGS)
        for statistic in PATTERNS
    ]


def synthetic_rows(rows: int = ROWS) -> pd.DataFrame:
    rng = np.random.default_rng(FIXTURE_SEED)
    frame = pd.DataFrame(
        {
            ft.ROW_INDEX: np.arange(rows, dtype="int64"),
            sp.SITE: [f"s{index % 3}" for index in range(rows)],
            sp.TARGET: "turbidity",
            sp.DATE: pd.date_range("2019-01-01", periods=rows, freq="6D", tz="UTC"),
            "system_index": [f"scene_{index}" for index in range(rows)],
            sp.CV_GROUP: [f"g{index % 3}" for index in range(rows)],
        }
    )
    for name in ft.covariate_features(SETTINGS):
        frame[name] = rng.normal(size=rows)
    for column in band_columns():
        frame[column] = rng.uniform(TYPICAL_DN / 2, TYPICAL_DN * 2, size=rows)
    return frame.set_index(ft.ROW_INDEX, drop=False)


def features_of(rows: pd.DataFrame) -> pd.DataFrame:
    return ft.feature_table(rows, SETTINGS, AMENDMENTS, PATTERNS)[0]


def test_registered_set_sizes():
    assert {item.name: len(item.features) for item in REGISTRY} == EXPECTED_SIZES


def test_registered_core_sets_equal_the_group_compositions():
    groups = SETTINGS["features"]["groups"]
    compose = {
        "S": groups["S"],
        "S_H": groups["S"] + groups["H"],
        "R": groups["S"] + groups["H"] + groups["T"],
        "O": groups["O"],
        "O_S": groups["O"] + groups["S"],
        "Full": groups["S"] + groups["H"] + groups["T"] + groups["O"],
    }
    for name, members in compose.items():
        assert list(BY_NAME[name].features) == list(members)


def test_full_counts_by_group():
    full = set(BY_NAME["Full"].features)
    groups = SETTINGS["features"]["groups"]
    assert [len(full & set(groups[name])) for name in ["S", "H", "T", "O"]] == [4, 2, 1, 15]


def test_r0_sets_drop_only_the_24h_change_and_share_one_rule():
    for name in ["R", "Full"]:
        r0 = BY_NAME[f"{name}_without_dlogq_24h"]
        assert set(BY_NAME[name].features) - set(r0.features) == {"dlogq_24h"}
        assert r0.rows_rule == ft.R0_RULE
    assert ft.rule_anchors(SETTINGS)[ft.R0_RULE] == "Full_without_dlogq_24h"


def test_every_other_set_uses_the_full_rows():
    others = [item for item in REGISTRY if item.rows_rule != ft.R0_RULE]
    assert all(item.rows_rule == ft.FULL_RULE for item in others)


def test_ablations_drop_exactly_their_group():
    full = set(BY_NAME["Full"].features)
    for group, members in SETTINGS["features"]["ablations"]["drop_one_group"].items():
        assert full - set(BY_NAME[f"Full_without_{group}"].features) == set(members)
    assert full - set(BY_NAME["Full_adjacency_check"].features) == {"B7", "B8", "B8A"}


def test_means_variant_replaces_bands_and_indices_with_means():
    means = BY_NAME["Full_band_means"].features
    optical = set(ft.primary_bands(SETTINGS)) | set(ft.index_names(SETTINGS))
    assert not optical & set(means)
    assert {ft.mean_name(name) for name in optical} <= set(means)
    assert set(BY_NAME["Full_with_B1_B9"].features) - set(BY_NAME["Full"].features) == {
        "B1",
        "B9",
    }


def test_no_set_holds_a_dropped_duplicate_index_or_a_year():
    names = {feature for item in REGISTRY for feature in item.features}
    assert not names & set(SETTINGS["features"]["optical"]["dropped_duplicate_indices"])
    assert not names & set(SETTINGS["features"]["excluded"])
    assert not names & set(SETTINGS["features"]["excluded_scene_metadata"])


@pytest.mark.parametrize(
    "planted",
    [
        *SETTINGS["features"]["excluded"],
        *SETTINGS["features"]["excluded_scene_metadata"],
        *SETTINGS["features"]["optical"]["dropped_duplicate_indices"],
        *SCENE_METADATA_COLUMNS,
        *IDENTITY_COLUMNS,
    ],
)
def test_guard_fails_if_an_excluded_or_metadata_column_enters_any_set(planted):
    for item in REGISTRY:
        changed = ft.FeatureSet(item.name, (*item.features, planted), item.rows_rule)
        others = [other for other in REGISTRY if other.name != item.name]
        with pytest.raises(ft.ExcludedFeatureError):
            ft.assert_allowed_features([*others, changed], SETTINGS)


def test_registry_build_fails_if_the_config_lists_an_excluded_column():
    changed = copy.deepcopy(SETTINGS)
    changed["features"]["sets"]["R"].append("raw_stage")
    with pytest.raises(ft.ExcludedFeatureError):
        ft.build_registry(changed, AMENDMENTS)


def test_seasonal_features_use_the_utc_scene_date_only():
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2023-07-02"], utc=True))
    seasonal = ft.seasonal_features(dates, SETTINGS)
    assert list(seasonal.columns) == SETTINGS["features"]["groups"]["S"]
    day = np.array([1.0, 183.0])
    expected = np.sin(2.0 * np.pi * 2 * day / 365.25)
    assert np.allclose(seasonal["doy_sin_2"].to_numpy(), expected)
    same_day_other_year = ft.seasonal_features(
        pd.Series(pd.to_datetime(["2018-01-01", "2024-07-01"], utc=True)), SETTINGS
    )
    assert np.allclose(seasonal.iloc[0], same_day_other_year.iloc[0])


def test_reflectance_is_dn_over_the_divisor_without_offset():
    rows = synthetic_rows()
    features = features_of(rows)
    assert np.allclose(features["B4"], rows["B4_median"] / 10000)
    assert np.allclose(features["B4_mean"], rows["B4_mean"] / 10000)


def test_indices_follow_the_registered_band_pairs():
    rows = synthetic_rows()
    features = features_of(rows)
    for name, (first, second) in SETTINGS["features"]["optical"]["indices"].items():
        a, b = rows[f"{first}_median"], rows[f"{second}_median"]
        assert np.allclose(features[name], (a - b) / (a + b))
        a, b = rows[f"{first}_mean"], rows[f"{second}_mean"]
        assert np.allclose(features[ft.mean_name(name)], (a - b) / (a + b))


def test_non_positive_denominator_gives_missing_and_is_counted():
    first = pd.Series([0.1, 0.0, -0.2, np.nan, 0.3])
    second = pd.Series([-0.1, 0.0, 0.1, 0.2, 0.1])
    values, count = ft.normalized_difference(first, second, 0)
    assert count == 3
    assert values.isna().tolist() == [True, True, True, True, False]
    assert values.iloc[4] == pytest.approx(0.5)


def test_feature_table_counts_invalid_denominators_per_index():
    rows = synthetic_rows()
    rows.loc[rows.index[:2], ["B5_median", "B4_median"]] = 0.0
    features, invalid = ft.feature_table(rows, SETTINGS, AMENDMENTS, PATTERNS)
    assert invalid["NDCI"] == 2
    assert features["NDCI"].isna().sum() == 2
    assert invalid["NDVI"] == 0


def test_dn_flag_flags_without_clipping_and_is_not_a_feature():
    rows = synthetic_rows()
    rows.loc[rows.index[0], "B8_median"] = 12000.0
    rows.loc[rows.index[1], "B8_mean"] = 12000.0
    rows.loc[rows.index[2], "B9_median"] = 12000.0
    flag = ft.dn_flag(rows, SETTINGS, AMENDMENTS, PATTERNS)
    assert flag.tolist()[:3] == [True, False, False]
    assert int(flag.sum()) == 1
    comparison = ft.dn_flag_comparison(rows, COMPARISON, PATTERNS)
    assert comparison.tolist()[:3] == [True, True, True]
    features = features_of(rows)
    assert features.loc[rows.index[0], "B8"] == pytest.approx(1.2)
    assert not any("flag" in column for column in features.columns)


def test_dn_flag_at_the_threshold_is_not_flagged():
    rows = synthetic_rows()
    rows.loc[rows.index[0], "B2_median"] = 10000.0
    assert not ft.dn_flag(rows, SETTINGS, AMENDMENTS, PATTERNS).any()


def test_flagged_rows_are_the_same_set_in_the_means_variant():
    rows = synthetic_rows()
    rows.loc[rows.index[4], "B3_median"] = 11000.0
    flag = ft.dn_flag(rows, SETTINGS, AMENDMENTS, PATTERNS)
    features = features_of(rows)
    kept = ft.without_flagged(features[list(BY_NAME["Full_band_means"].features)], flag)
    kept_full = ft.without_flagged(features[list(BY_NAME["Full"].features)], flag)
    assert kept.index.equals(kept_full.index)
    assert rows.index[4] not in kept.index
    assert len(kept) == len(rows) - 1


def test_duplicate_guard_fires_on_a_planted_duplicate():
    rows = synthetic_rows()
    features = features_of(rows)[list(BY_NAME["Full"].features)]
    planted = features.assign(B3=np.exp(features["B2"]))
    with pytest.raises(ft.DuplicateFeatureError, match="B2"):
        ft.assert_no_duplicate_features(planted, SETTINGS, "planted")


def test_duplicate_guard_passes_independent_features_and_reports_the_pair():
    features = features_of(synthetic_rows())[list(BY_NAME["Full"].features)]
    best = ft.assert_no_duplicate_features(features, SETTINGS, "synthetic")
    assert best["value"] <= SETTINGS["features"]["duplicate_guard"]["absolute_correlation_limit"]
    assert len(best["pair"]) == 2


def test_duplicate_guard_matches_pandas_spearman():
    features = features_of(synthetic_rows())[["B2", "B3", "temp_c"]]
    best = ft.max_abs_spearman(features)
    expected = features.corr(method="spearman").abs().where(~np.eye(3, dtype=bool)).max().max()
    assert best["value"] == pytest.approx(expected)


def holes(rows: pd.DataFrame) -> pd.DataFrame:
    changed = rows.copy()
    changed.loc[changed.index[0], "dlogq_24h"] = np.nan
    changed.loc[changed.index[1], "temp_c"] = np.nan
    changed.loc[changed.index[2], "B11_median"] = np.nan
    changed.loc[changed.index[3], "log_q_spec"] = np.nan
    changed.loc[changed.index[3], "dlogq_24h"] = np.nan
    return changed


def test_common_set_is_the_full_complete_rows():
    rows = holes(synthetic_rows())
    features = features_of(rows)
    common = ft.common_rows(features, REGISTRY, SETTINGS)
    assert list(common[ft.FULL_RULE]) == list(rows.index[4:])
    assert set(common) == {ft.FULL_RULE, ft.R0_RULE}


def test_every_smaller_set_is_scored_on_the_same_rows():
    rows = holes(synthetic_rows())
    features = features_of(rows)
    common = ft.common_rows(features, REGISTRY, SETTINGS)
    for item in REGISTRY:
        if item.rows_rule == ft.FULL_RULE:
            assert ft.rows_for_set(item, common).equals(common[ft.FULL_RULE])
    s_only = ft.complete_mask(features, BY_NAME["S"].features)
    assert int(s_only.sum()) == len(rows)
    assert len(ft.rows_for_set(BY_NAME["S"], common)) == len(rows) - 4


def test_r0_has_its_own_set():
    rows = holes(synthetic_rows())
    features = features_of(rows)
    common = ft.common_rows(features, REGISTRY, SETTINGS)
    expected = [rows.index[0], *rows.index[4:]]
    assert list(common[ft.R0_RULE]) == expected
    assert ft.rows_for_set(BY_NAME["R_without_dlogq_24h"], common).equals(common[ft.R0_RULE])


def test_no_imputation_no_clipping_no_smoothing():
    rows = holes(synthetic_rows())
    before = rows.copy()
    features = features_of(rows)
    pd.testing.assert_frame_equal(rows, before)
    assert features["dlogq_24h"].isna().sum() == 2
    assert features["temp_c"].isna().sum() == 1
    assert np.array_equal(features["temp_c"].to_numpy(), rows["temp_c"].to_numpy(), equal_nan=True)
    assert np.isnan(features.loc[rows.index[2], "B11"])


def test_added_variant_missing_on_full_rows_stops_with_counts():
    rows = synthetic_rows()
    rows.loc[rows.index[5], "B9_median"] = np.nan
    rows.loc[rows.index[6], "B2_mean"] = np.nan
    features = features_of(rows)
    common = ft.common_rows(features, REGISTRY, SETTINGS)
    with pytest.raises(ft.AddedVariantMissingError) as error:
        ft.assert_sets_complete_on_rows(features, REGISTRY, common, "turbidity")
    message = str(error.value)
    assert "Full_with_B1_B9" in message and "'B9': 1" in message
    assert "Full_band_means" in message and "'B2_mean': 1" in message
    assert len(common[ft.FULL_RULE]) == len(rows)


def test_read_list_guard_fires_on_the_target_value_column():
    with pytest.raises(ft.TargetColumnError):
        ft.assert_read_list(["site_no", "system_index", "value"])
    ft.assert_read_list(sp.metadata_columns(SETTINGS))


def test_covariate_reader_refuses_a_read_list_with_the_target_value(tmp_path):
    changed = copy.deepcopy(SETTINGS)
    changed["features"]["groups"]["T"] = ["value"]
    with pytest.raises(ft.TargetColumnError):
        ft.read_covariates(tmp_path / "never_opened.parquet", changed)


def test_scene_reader_refuses_a_read_list_with_the_target_value(tmp_path):
    changed = copy.deepcopy(BAND_SETTINGS)
    changed["offset_check_column"] = "value"
    with pytest.raises(ft.TargetColumnError):
        ft.read_scene_bands([tmp_path / "x_2020.parquet"], changed, SETTINGS)


def test_no_reader_requests_the_target_value_column():
    lists = [
        sp.metadata_columns(SETTINGS),
        ft.covariate_columns(SETTINGS),
        ft.tidy_columns(BAND_SETTINGS, SETTINGS),
    ]
    assert not any(ft.TARGET_VALUE_COLUMNS & set(columns) for columns in lists)


@pytest.mark.parametrize("year", [2017, 2025, 2026])
def test_file_year_guard_stops_outside_the_training_period(tmp_path, year):
    path = tmp_path / "s1" / f"s1_{year}.parquet"
    with pytest.raises(ft.FileYearError):
        ft.assert_file_year_allowed(path, 2018, 2024)


def test_scene_reader_never_opens_a_sealed_year_file(tmp_path):
    sealed = tmp_path / "s1_2025.parquet"
    sealed.write_text("not parquet", encoding="utf-8")
    with pytest.raises(ft.FileYearError):
        ft.read_scene_bands([sealed], BAND_SETTINGS, SETTINGS)


def test_tidy_paths_refuse_a_period_reaching_the_sealed_years(tmp_path):
    changed = {**BAND_SETTINGS, "last_year": 2025}
    with pytest.raises(ft.FileYearError):
        ft.tidy_paths(tmp_path, ["s1"], changed, SETTINGS)
    assert ft.tidy_paths(tmp_path, ["s1"], BAND_SETTINGS, SETTINGS) == []


def test_scene_reader_refuses_a_period_reaching_the_sealed_years(tmp_path):
    changed = {**BAND_SETTINGS, "last_year": 2026}
    with pytest.raises(ft.FileYearError):
        ft.read_scene_bands([tmp_path / "s1_2026.parquet"], changed, SETTINGS)


def test_tidy_paths_take_only_training_years(tmp_path):
    site = tmp_path / "s1"
    site.mkdir()
    for year in range(2017, 2027):
        (site / f"s1_{year}.parquet").write_text("", encoding="utf-8")
    paths = ft.tidy_paths(tmp_path, ["s1"], BAND_SETTINGS, SETTINGS)
    assert [ft.file_year(path) for path in paths] == list(range(2018, 2025))


def test_file_without_a_year_in_its_name_stops(tmp_path):
    with pytest.raises(ft.FileYearError):
        ft.file_year(tmp_path / "s1.parquet")


def write_scene_file(path, rows: pd.DataFrame, extra_variant: bool) -> None:
    frame = rows[["site_no", "system_index", *band_columns()]].copy()
    for column, value in BAND_SETTINGS["variant"].items():
        frame[column] = value
    frame["processing_baseline"] = "05.00"
    frame["value"] = 1.0
    if extra_variant:
        other = frame.copy()
        other["roi"] = "near_gauge"
        frame = pd.concat([frame, other], ignore_index=True)
    frame.to_parquet(path, index=False)


def test_scene_reader_keeps_the_headline_variant_and_never_returns_the_value(tmp_path):
    rows = synthetic_rows().reset_index(drop=True)
    path = tmp_path / "s_2020.parquet"
    write_scene_file(path, rows, extra_variant=True)
    scenes, read = ft.read_scene_bands([path], BAND_SETTINGS, SETTINGS)
    assert len(scenes) == len(rows)
    assert "value" not in scenes.columns and "value" not in read


def test_scene_reader_stops_on_duplicate_scenes(tmp_path):
    rows = synthetic_rows().reset_index(drop=True)
    write_scene_file(tmp_path / "s_2020.parquet", rows, extra_variant=False)
    write_scene_file(tmp_path / "s_2021.parquet", rows, extra_variant=False)
    paths = [tmp_path / "s_2020.parquet", tmp_path / "s_2021.parquet"]
    with pytest.raises(ft.SceneJoinError):
        ft.read_scene_bands(paths, BAND_SETTINGS, SETTINGS)


def test_join_stops_when_a_row_has_no_scene():
    rows = synthetic_rows().reset_index(drop=True)
    metadata = rows[[ft.ROW_INDEX, *KEYS]]
    covariate_frame = rows[[*KEYS, *ft.covariate_features(SETTINGS)]]
    scenes = rows[["site_no", "system_index", *band_columns()]].iloc[1:]
    with pytest.raises(ft.SceneJoinError):
        ft.join_inputs(metadata, covariate_frame, scenes, SETTINGS)


def test_join_keeps_one_row_per_modelling_row():
    rows = synthetic_rows().reset_index(drop=True)
    metadata = rows[[ft.ROW_INDEX, *KEYS]]
    covariate_frame = rows[[*KEYS, *ft.covariate_features(SETTINGS)]]
    scenes = rows[["site_no", "system_index", *band_columns()]]
    joined = ft.join_inputs(metadata, covariate_frame, scenes, SETTINGS)
    assert list(joined.index) == list(rows[ft.ROW_INDEX])


def outputs_for(rows: pd.DataFrame, path) -> str:
    features = features_of(rows)
    common = ft.common_rows(features, REGISTRY, SETTINGS)
    ft.complete_case_table(common[ft.FULL_RULE], rows, SETTINGS).to_parquet(path, index=False)
    return primary_module.file_sha256(path)


def test_stable_under_row_reordering(tmp_path):
    rows = holes(synthetic_rows())
    shuffled = rows.sample(frac=1.0, random_state=SHUFFLE_SEED)
    assert not shuffled.index.equals(rows.index)
    first = outputs_for(rows, tmp_path / "a.parquet")
    second = outputs_for(shuffled, tmp_path / "b.parquet")
    assert first == second
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / "a.parquet"), pd.read_parquet(tmp_path / "b.parquet")
    )


def test_hashes_are_deterministic(tmp_path):
    rows = holes(synthetic_rows())
    assert outputs_for(rows, tmp_path / "a.parquet") == outputs_for(rows, tmp_path / "b.parquet")


def test_complete_case_file_holds_keys_and_row_index_only(tmp_path):
    rows = synthetic_rows()
    outputs_for(rows, tmp_path / "a.parquet")
    written = pd.read_parquet(tmp_path / "a.parquet")
    assert list(written.columns) == [ft.ROW_INDEX, *KEYS]
    assert written[ft.ROW_INDEX].is_monotonic_increasing


def offset_scenes(shift: float) -> pd.DataFrame:
    rng = np.random.default_rng(FIXTURE_SEED)
    old = pd.DataFrame(
        {"processing_baseline": "02.14", "B11_median": rng.uniform(50, 300, 200)}
    ).assign(B12_median=lambda frame: frame["B11_median"] * 0.8)
    new = pd.DataFrame(
        {"processing_baseline": "05.10", "B11_median": rng.uniform(50, 300, 200) + shift}
    ).assign(B12_median=lambda frame: frame["B11_median"] * 0.8)
    return pd.concat([old, new], ignore_index=True)


def test_offset_check_passes_without_a_shift():
    result = ft.offset_check(offset_scenes(0.0), AMENDMENTS, "processing_baseline", PATTERNS)
    assert result["stop"] == []
    ft.assert_offset_check(result)
    assert result["groups"][ft.BASELINE_BELOW]["scenes"] == 200


def test_offset_check_stops_on_a_1000_dn_shift():
    result = ft.offset_check(offset_scenes(1000.0), AMENDMENTS, "processing_baseline", PATTERNS)
    assert result["stop"]
    with pytest.raises(ft.OffsetCheckError):
        ft.assert_offset_check(result)


def test_offset_check_splits_at_baseline_04_00():
    scenes = offset_scenes(0.0)
    scenes.loc[0, "processing_baseline"] = "04.00"
    result = ft.offset_check(scenes, AMENDMENTS, "processing_baseline", PATTERNS)
    assert result["groups"][ft.BASELINE_AT_OR_ABOVE]["scenes"] == 201


def test_held_out_rows_per_fold_counts_rows_after_complete_case():
    split = pd.DataFrame(
        {
            "fold": ["a", "a", "a", "b", "b"],
            "role": [sp.TEST, sp.TEST, sp.TRAIN, sp.TEST, sp.TRAIN],
            ft.ROW_INDEX: [0, 1, 2, 2, 0],
        }
    )
    counts = ft.held_out_rows_per_fold(split, {ft.FULL_RULE: pd.Index([1, 2])})
    assert counts == [
        {"fold": "a", "before": 2, ft.FULL_RULE: 1},
        {"fold": "b", "before": 1, ft.FULL_RULE: 1},
    ]


def test_under_minimum_lists_small_groups():
    counts = [{"cv_group": "g", "before": 40, "Full": 29, "R0": 30}]
    assert ft.under_minimum(counts, 30, "cv_group") == [
        {"cv_group": "g", "rule": "Full", "rows": 29}
    ]


def test_out_dir_inside_raw_data_is_refused(tmp_path):
    with pytest.raises(sp.OutDirError):
        ft.run(ft.REPO_ROOT / "data" / "raw" / "features", tmp_path)


def test_help_runs_nothing(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ENTRY_POINT), "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert "--out-dir" in result.stdout and "--splits-dir" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_entry_point_requires_out_dir():
    result = subprocess.run(
        [sys.executable, str(ENTRY_POINT), "--splits-dir", "x"], capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "--out-dir" in result.stderr


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("features")
    return ft.run(out_dir, SPLITS_DIR), out_dir


@needs_real_data
def test_real_run_reads_no_target_value_and_only_training_years(real_run):
    manifest = real_run[0]["manifest"]
    for entry in manifest["inputs"]:
        assert not ft.TARGET_VALUE_COLUMNS & set(entry.get("columns_read") or [])
    tidy = manifest["inputs"][2]["files"]
    assert tidy and all(2018 <= ft.file_year(ft.REPO_ROOT / item["path"]) <= 2024 for item in tidy)
    assert set(manifest["git"]) >= {"head", "dirty"}


@needs_real_data
def test_real_run_feature_counts_match_the_registry(real_run):
    for checks in real_run[0]["manifest"]["checks"].values():
        assert checks["feature_counts"] == EXPECTED_SIZES
        assert checks["full_max_abs_spearman"]["value"] <= 0.999


@needs_real_data
def test_real_run_hashes_match_the_checksum_file(real_run):
    result, out_dir = real_run
    for entry in result["manifest"]["outputs"]:
        assert primary_module.file_sha256(out_dir / entry["file"]) == entry["sha256"]
    manifest = json.loads(result["manifest_path"].read_text(encoding="utf-8"))
    assert manifest["outputs"] == result["manifest"]["outputs"]


@needs_real_data
def test_real_run_full_rows_are_inside_r0_rows(real_run):
    _, out_dir = real_run
    for target in SETTINGS["targets"]:
        full = pd.read_parquet(out_dir / ft.output_name(target, ft.FULL_RULE))
        r0 = pd.read_parquet(out_dir / ft.output_name(target, ft.R0_RULE))
        assert set(full[ft.ROW_INDEX]) <= set(r0[ft.ROW_INDEX])
