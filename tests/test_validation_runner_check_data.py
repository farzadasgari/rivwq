import dataclasses

import pytest

from rivwq.validation import runner_data as rd
from rivwq.validation import runner_guards as guards
from rivwq.validation import splits as sp
from tests import support_runner as support

MISSING_TEMPERATURE = 5


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    root = tmp_path_factory.mktemp("check_data")
    tables = support.synthetic_tables(missing_temperature=MISSING_TEMPERATURE)
    sources = support.write_synthetic_sources(root, tables)
    result = rd.check_data(support.plan().units, sources, support.inputs())
    return {"tables": tables, "sources": sources, "result": result, "root": root}


def label_rows(tables, target):
    rows = tables["modelling"]
    core = rows[(rows["site_layer"] == "core") & (rows["target"] == target)]
    settings = support.inputs()["settings"]
    if target in sp.station_targets(settings):
        stations = sp.target_stations(support.inputs()["sites"], settings, target)
        core = core[core["site_no"].isin(stations)]
    return core


@pytest.mark.parametrize("target", ["turbidity", "dissolved_oxygen", "fchl"])
def test_row_sets_equal_the_rows_labelled_with_the_target(synthetic, target):
    entry = synthetic["result"]["targets"][target]
    expected = label_rows(synthetic["tables"], target)
    assert entry["rows"] == len(expected)
    assert entry["stations"] == expected["site_no"].nunique()
    assert entry["cv_groups"] == expected["cv_group"].nunique()


def test_group_and_station_counts_follow_the_config(synthetic):
    targets = synthetic["result"]["targets"]
    assert targets["turbidity"]["cv_groups"] == 13
    assert targets["dissolved_oxygen"]["cv_groups"] == 11
    assert targets["fchl"]["stations"] == 4


@pytest.mark.parametrize("target", ["turbidity", "dissolved_oxygen", "fchl"])
def test_complete_case_counts(synthetic, target):
    entry = synthetic["result"]["targets"][target]
    assert entry["complete_case_rows"]["Full"] == support.full_rows(synthetic["tables"], target)
    for name in support.inputs()["settings"]["features"]["sets"]:
        assert entry["rows_per_feature_set"][name] == entry["complete_case_rows"]["Full"]


def test_missing_values_per_feature(synthetic):
    targets = synthetic["result"]["targets"]
    assert targets["turbidity"]["missing_per_feature"]["temp_c"] == MISSING_TEMPERATURE
    assert targets["dissolved_oxygen"]["missing_per_feature"]["temp_c"] == 0
    for entry in targets.values():
        assert entry["missing_per_feature"]["B4"] == 0
        assert entry["missing_per_feature"]["doy_sin_1"] == 0


def test_memory_of_the_loaded_frames_is_reported(synthetic):
    result = synthetic["result"]
    assert set(result["memory_bytes"]) >= {"metadata", "joined", "scenes", "features"}
    assert all(value > 0 for value in result["memory_bytes"].values())
    total = sum(result["memory_bytes"].values()) / rd.BYTES_PER_MIB
    assert result["memory_total_mib"] == pytest.approx(total, abs=0.01)


def test_folds_match_the_plan(synthetic):
    result = synthetic["result"]
    assert result["fold_mismatches"] == []
    inner = [entry for entry in result["inner_folds"] if entry["target"] == "turbidity"]
    assert len(inner) == 13
    assert {(entry["file"], entry["plan"]) for entry in inner} == {(12, 12)}
    scenarios = {(entry["target"], entry["scenario"]) for entry in result["folds"]}
    assert ("dissolved_oxygen", "with_stations_09180500") in scenarios
    assert ("fchl", "fchl_leave_year_out") in scenarios
    assert ("turbidity", "frozen") not in scenarios


def test_fold_counts_per_rule(synthetic):
    folds = [
        entry
        for entry in synthetic["result"]["folds"]
        if entry["target"] == "turbidity" and entry["scenario"] == "headline"
    ]
    assert len(folds) == 13
    full = support.full_rows(synthetic["tables"], "turbidity")
    assert sum(entry["test_rows_Full"] for entry in folds) == full
    for entry in folds:
        assert entry["train_rows_Full"] + entry["test_rows_Full"] == full


def test_no_target_value_is_read(synthetic):
    result = synthetic["result"]
    assert result["target_value_columns_read"] == []
    assert result["reads"]
    for read in result["reads"]:
        assert read["columns"] is not None
        assert "value" not in read["columns"]


def test_sealed_year_file_in_the_tidy_folder_is_never_opened(synthetic):
    assert list(synthetic["root"].rglob("*_2025.parquet"))
    assert not [read for read in synthetic["result"]["reads"] if "2025" in read["path"]]


def test_check_passes_without_dn_flagged_rows(synthetic):
    assert synthetic["result"]["dn_flag_equals_headline"]
    rd.assert_check_passed(synthetic["result"])
    text = rd.summary_text(synthetic["result"])
    assert "memory of the loaded frames" in text
    assert "fold mismatches: 0" in text


def test_any_read_of_target_values_raises(synthetic, monkeypatch):
    original = sp.metadata_columns
    monkeypatch.setattr(sp, "metadata_columns", lambda settings: [*original(settings), "value"])
    with pytest.raises(guards.TargetValueReadError, match="value"):
        rd.check_data(support.plan().units, synthetic["sources"], support.inputs())


def test_a_sealed_modelling_table_is_refused(synthetic, tmp_path):
    sealed = tmp_path / "matched_overpass_sealed_2025_plus.parquet"
    sealed.write_bytes(synthetic["sources"].modelling_table.read_bytes())
    sources = dataclasses.replace(synthetic["sources"], modelling_table=sealed)
    with pytest.raises(guards.ForbiddenInputError):
        rd.check_data(support.plan().units, sources, support.inputs())


def test_dn_flagged_full_rows_stop_the_check(tmp_path):
    tables = support.synthetic_tables(flagged_full_rows=2)
    sources = support.write_synthetic_sources(tmp_path, tables)
    result = rd.check_data(support.plan().units, sources, support.inputs())
    assert result["dn_flag_rows_in_full_rows"]["turbidity"] == 2
    assert not result["dn_flag_equals_headline"]
    with pytest.raises(rd.CheckDataError, match="DN-flag sensitivity no longer equals"):
        rd.assert_check_passed(result)


def test_a_plan_fold_missing_from_the_split_files_is_reported(synthetic):
    units = [
        unit
        for unit in support.plan().units
        if not (unit.target == "turbidity" and unit.scenario == "same_date_exclusion")
        or unit.fold != "kansas"
    ]
    renamed = [
        dataclasses.replace(unit, fold="not_a_group")
        if unit.target == "turbidity"
        and unit.scenario == "same_date_exclusion"
        and unit.fold == "taku"
        else unit
        for unit in units
    ]
    result = rd.check_data(renamed, synthetic["sources"], support.inputs())
    mismatch = [m for m in result["fold_mismatches"] if m.get("scenario") == "same_date_exclusion"]
    assert mismatch[0]["plan_only"] == ["not_a_group"]
    assert mismatch[0]["file_only"] == ["kansas", "taku"]
    with pytest.raises(rd.CheckDataError, match="fold names"):
        rd.assert_check_passed(result)
