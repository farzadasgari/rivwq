import copy

import pandas as pd
import pytest

from rivwq.validation import amendments as am
from rivwq.validation import covariates_overpass as cov
from rivwq.validation import features as ft
from rivwq.validation import oot_sealed_build as osb
from rivwq.validation import out_of_time_scenarios as scen
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from tests import support_oot_inputs as soi
from tests import support_runner as support

RULES = soi.inputs()["runner"]["forbidden_inputs"]


@pytest.fixture(scope="module")
def training(tmp_path_factory):
    root = tmp_path_factory.mktemp("oot_training")
    sources = support.write_synthetic_sources(root, support.synthetic_tables())
    return root, sources


def training_band_paths(sources) -> list:
    return sorted(path for path in sources.tidy_dir.rglob("*.parquet") if "sealed" not in path.name)


def test_prepared_rows_equal_the_original_metadata_read(training):
    _, sources = training
    settings = soi.settings()
    frame = pd.read_parquet(sources.modelling_table, columns=sp.metadata_columns(settings))
    ours = osb.prepared_rows(frame, settings)
    original = sp.read_metadata(sources.modelling_table, settings)
    pd.testing.assert_frame_equal(ours, original)


def test_target_values_equal_the_original_value_read(training):
    root, sources = training
    settings = soi.settings()
    inputs = soi.inputs()
    metadata = sp.read_metadata(sources.modelling_table, settings)
    allow = soi.allow_list(root, [sources.modelling_table])
    permit = soi.permit(allow, root)
    ours = osb.sealed_target_values(
        allow, permit, sources.modelling_table, metadata, settings, inputs["runner"]
    )
    md.VALUES_READ.pop(str(sources.modelling_table.resolve()), None)
    original = md.read_target_values(sources, inputs, metadata)
    pd.testing.assert_series_equal(ours, original)


def test_band_files_equal_the_original_scene_read(training):
    root, sources = training
    settings = soi.settings()
    paths = training_band_paths(sources)
    allow = soi.allow_list(root, paths)
    ours, digests = osb.band_files(allow, soi.permit(allow, root), paths, sources.band, settings)
    original, _ = ft.read_scene_bands(paths, sources.band, settings)
    pd.testing.assert_frame_equal(ours, original)
    assert digests == {str(path): soi.sha256(path) for path in paths}


@pytest.mark.parametrize("allowed", [True, False])
def test_series_files_equal_the_original_site_series(tmp_path, allowed):
    site_no = soi.SITES[0]
    series = soi.site_series(site_no, ["2024-03-04", "2024-07-15"])
    folder = tmp_path / "usgs" / "tidy" / site_no
    folder.mkdir(parents=True)
    path = folder / soi.COVARIATES["tidy_file_pattern"].format(site_no=site_no, year=2024)
    series.to_parquet(path, index=False)
    allow = soi.allow_list(tmp_path, [path])
    files = [osb.SeriesFile(path, allowed)]
    ours, digests = osb.series_files(
        files, allow, soi.permit(allow, tmp_path), soi.COVARIATES, RULES
    )
    original, paths = cov.read_site_series(tmp_path / "usgs", site_no, soi.COVARIATES, soi.AUDIT)
    pd.testing.assert_frame_equal(ours, original)
    assert paths == [path]
    assert digests == {str(path): soi.sha256(path)}


def training_gate() -> pd.DataFrame:
    table = soi.sealed_table()
    table["utc_date"] = table["utc_date"] - pd.DateOffset(years=1)
    table["time_utc"] = table["time_utc"] - pd.DateOffset(years=1)
    table = table[table["utc_date"].dt.year == 2024].reset_index(drop=True)
    table["system_index"] = [
        soi.scene_id(site, f"{date:%Y-%m-%d}")
        for site, date in zip(table["site_no"], table["utc_date"], strict=True)
    ]
    return table


def test_covariate_features_equal_the_original_builder(tmp_path):
    gate = training_gate()
    series = {}
    for site_no in soi.SITES:
        days = [f"{date:%Y-%m-%d}" for date in gate.loc[gate["site_no"] == site_no, "utc_date"]]
        frame = soi.site_series(site_no, days)
        folder = tmp_path / "usgs" / "tidy" / site_no
        folder.mkdir(parents=True)
        name = soi.COVARIATES["tidy_file_pattern"].format(site_no=site_no, year=2024)
        frame.to_parquet(folder / name, index=False)
        series[site_no] = frame
    areas = cov.drainage_areas(soi.inputs()["sites"], gate, soi.AUDIT["core_layer"])
    matching = copy.deepcopy(soi.MATCHING)
    matching["usgs_run_dir"] = "usgs"
    built, _ = cov.build_features(
        gate, areas, soi.COVARIATES, soi.AUDIT, matching, soi.QC, tmp_path
    )
    original = cov.attach_features(gate, built, soi.COVARIATES)
    read = {
        site_no: osb.series_files(
            [
                osb.SeriesFile(path, False)
                for path in sorted((tmp_path / "usgs" / "tidy" / site_no).iterdir())
            ],
            None,
            None,
            soi.COVARIATES,
            RULES,
        )[0]
        for site_no in soi.SITES
    }
    ours = osb.covariate_features(
        gate, read, areas, soi.COVARIATES, soi.AUDIT, soi.MATCHING, soi.QC
    )
    pd.testing.assert_frame_equal(ours, original)


def test_feature_rows_equal_the_frozen_unit_rows_of_the_runner_loader(training):
    root, sources = training
    inputs = soi.inputs()
    settings = inputs["settings"]
    metadata = sp.read_metadata(sources.modelling_table, settings)
    covariates, _ = ft.read_covariates(sources.covariates_table, settings)
    paths = training_band_paths(sources)
    scenes, _ = ft.read_scene_bands(paths, sources.band, settings)
    rule = am.dn_comparison_rule(inputs["amendments"], soi.REPO_ROOT)
    result = osb.feature_rows(metadata, covariates, scenes, inputs, sources.band, rule)
    learner = settings["learners"]["primary"]
    for unit in rp.frozen_bo_units(inputs, learner):
        if unit.feature_set != ft.FULL_RULE:
            continue
        data = md.load_unit_data(unit, sources, inputs)
        assert osb.full_rows(result)[unit.target].tolist() == data.rows.tolist(), unit.target
    tables = rd.load_tables(sources, inputs)
    for target, universe in tables["universes"].items():
        checks, _ = ft.target_checks(
            target,
            universe,
            tables["joined"],
            list(inputs["registry"].values()),
            settings,
            inputs["amendments"],
            sources.band["column_patterns"],
            rule,
        )
        assert osb.dn_flag_counts(result)[target] == checks["dn_flag_rows_in_full_rows"]


@pytest.fixture
def sealed(tmp_path):
    table_path = soi.write_sealed_table(tmp_path)
    band_paths = soi.write_band_files(tmp_path)
    usgs = soi.write_usgs_files(tmp_path)
    allowed = [table_path, *band_paths]
    allowed += [
        path for paths in usgs.values() for path in paths if not path.name.endswith("2024.parquet")
    ]
    allow = soi.allow_list(tmp_path, allowed)
    return {
        "root": tmp_path,
        "table": table_path,
        "bands": band_paths,
        "usgs": usgs,
        "allow": allow,
        "permit": soi.permit(allow, tmp_path),
    }


def build_sealed(sealed: dict) -> dict:
    inputs = soi.inputs()
    settings = inputs["settings"]
    allow, permit = sealed["allow"], sealed["permit"]
    rows, digest = osb.sealed_rows(allow, permit, sealed["table"], settings, inputs["sites"])
    values = osb.sealed_target_values(
        allow, permit, sealed["table"], rows, settings, inputs["runner"]
    )
    band = soi.band_settings()
    scenes, band_digests = osb.sealed_scene_bands(allow, permit, sealed["bands"], band, settings)
    series = {}
    for site_no, paths in sealed["usgs"].items():
        files = [osb.SeriesFile(path, not path.name.endswith("2024.parquet")) for path in paths]
        series[site_no], _ = osb.sealed_site_series(
            files, allow, permit, soi.COVARIATES, inputs["runner"], settings
        )
    areas = cov.drainage_areas(inputs["sites"], rows, soi.AUDIT["core_layer"])
    covariates = osb.covariate_features(
        rows, series, areas, soi.COVARIATES, soi.AUDIT, soi.MATCHING, soi.QC
    )
    rule = am.dn_comparison_rule(inputs["amendments"], soi.REPO_ROOT)
    result = osb.feature_rows(rows, covariates, scenes, inputs, band, rule)
    return {
        "rows": rows,
        "values": values,
        "digest": digest,
        "covariates": covariates,
        "result": result,
    }


def row_of(rows, scene) -> int:
    site_no, day = scene
    chosen = rows[(rows["site_no"] == site_no) & (rows["utc_date"] == pd.Timestamp(day))]
    return int(chosen["row_index"].iloc[0])


def test_tiny_oot_tables_give_the_known_rows_and_flag_counts(sealed):
    built = build_sealed(sealed)
    rows = built["rows"]
    assert len(rows) == 28
    assert sorted(rows["year"].unique()) == [2025, 2026]
    assert built["values"].tolist() == [10.0 + k for k in range(14)] * 2
    assert built["digest"] == soi.sha256(sealed["table"])
    full = osb.full_rows(built["result"])
    assert len(full["turbidity"]) == 27
    assert row_of(rows, soi.NO_USGS_SCENE) not in full["turbidity"]
    assert len(full["dissolved_oxygen"]) == 0
    assert len(full["fchl"]) == 0
    assert osb.dn_flag_counts(built["result"]) == {"turbidity": 1, "dissolved_oxygen": 0, "fchl": 0}


def test_covariates_of_the_tiny_oot_tables_are_matched_values(sealed):
    built = build_sealed(sealed)
    covariates = built["covariates"].set_index("system_index")
    assert int(covariates["q_cfs"].notna().sum()) == 27
    boundary = covariates.loc[soi.scene_id(*soi.BOUNDARY_SCENE)]
    assert boundary["q_24h_cfs"] == 500.0 + 4 * (24 + soi.SCENE_HOUR)
    assert boundary["q_cfs"] == 500.0 + 4 * (48 + soi.SCENE_HOUR)
    missing = covariates.loc[soi.scene_id(*soi.NO_USGS_SCENE)]
    assert pd.isna(missing["log_q_spec"])


def test_offset_check_on_oot_scenes_is_reported_not_computable(sealed):
    offset = build_sealed(sealed)["result"]["offset_check"]
    assert offset["status"] == "not computable"
    assert offset["stop_decision"] is None
    assert offset["groups"]["below"]["scenes"] == 0
    assert offset["stop"] == []


def test_scenario_filters_on_the_tiny_oot_full_rows(sealed):
    built = build_sealed(sealed)
    rows = built["rows"].set_index("row_index")
    test_rows = rows.loc[osb.full_rows(built["result"])["turbidity"]].reset_index()
    counts = scen.scenario_counts(test_rows, scen.load_config())
    assert counts == {
        "all_data_with_provisional_labels": 27,
        "approved_only": 17,
        "without_high_provisional_stations": 27,
    }


def test_boundary_lag_reading_comes_from_the_plain_2024_file(sealed):
    without = dict(sealed)
    without["usgs"] = {
        site_no: [path for path in paths if not path.name.endswith("2024.parquet")]
        for site_no, paths in sealed["usgs"].items()
    }
    covariates = build_sealed(without)["covariates"].set_index("system_index")
    boundary = covariates.loc[soi.scene_id(*soi.BOUNDARY_SCENE)]
    assert pd.isna(boundary["q_24h_cfs"])
    assert boundary["q_cfs"] == 500.0 + 4 * (48 + soi.SCENE_HOUR)


def test_plain_and_allowed_series_files_are_hashed(sealed):
    inputs = soi.inputs()
    site_no = soi.SITES[0]
    paths = sealed["usgs"][site_no]
    files = [osb.SeriesFile(path, not path.name.endswith("2024.parquet")) for path in paths]
    _, digests = osb.sealed_site_series(
        files, sealed["allow"], sealed["permit"], soi.COVARIATES, inputs["runner"], soi.settings()
    )
    assert digests == {str(path): soi.sha256(path) for path in paths}
    assert any(path.endswith("2024.parquet") for path in digests)
