import pandas as pd
import pytest

from rivwq.validation import runner_check_added as rca
from rivwq.validation import runner_guards as guards
from tests import support_runner as support
from tests import support_runner_models as sm

MISSING = 3


@pytest.fixture(scope="module")
def counted(tmp_path_factory):
    sources = sm.sources_with_missing_temperature(tmp_path_factory.mktemp("added"), MISSING)
    result = rca.added_station_counts(support.plan().units, sources, support.inputs())
    return {"sources": sources, "result": result}


def added_rows(tables):
    rows = tables["modelling"]
    chosen = (rows["site_no"] == sm.ADDED_STATION) & (rows["target"] == "dissolved_oxygen")
    return int(chosen.sum())


def test_only_the_registered_with_stations_scenario_is_counted():
    assert rca.with_stations_scenarios(support.plan().units) == [
        ("dissolved_oxygen", "with_stations_09180500")
    ]


def test_counts_added_rows_complete_case_and_missing_values(counted):
    (entry,) = counted["result"]["entries"]
    expected = added_rows(support.synthetic_tables())
    assert entry["stations"] == [sm.ADDED_STATION]
    assert entry["added_rows"] == expected
    assert entry["complete_case_rows"]["Full"] == expected - MISSING
    assert entry["missing_per_feature"]["temp_c"] == MISSING
    assert entry["missing_per_feature"]["log_q_spec"] == 0
    assert entry["file"] == "sensitivity_with_stations_09180500__dissolved_oxygen.parquet"


def test_no_target_value_is_read(counted):
    result = counted["result"]
    assert result["target_value_columns_read"] == []
    assert result["reads"]
    for read in result["reads"]:
        assert read["columns"] is not None
        assert "value" not in read["columns"]


def test_a_value_read_inside_the_count_raises(counted, monkeypatch):
    original = rca.ft.read_split

    def read_with_values(path, settings):
        pd.read_parquet(counted["sources"].modelling_table, columns=["value"])
        return original(path, settings)

    monkeypatch.setattr(rca.ft, "read_split", read_with_values)
    with pytest.raises(guards.TargetValueReadError):
        rca.added_station_counts(support.plan().units, counted["sources"], support.inputs())


def test_summary_lines_name_the_counts(counted):
    lines = rca.summary_lines(counted["result"])
    expected = added_rows(support.synthetic_tables())
    assert lines[0].startswith(
        f"dissolved_oxygen with_stations_09180500: {expected} added-station rows"
    )
    assert f"{expected - MISSING} complete-case on Full" in lines[0]
    assert "'temp_c': 3" in lines[1]
