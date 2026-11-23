import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from rivwq.matching import full_counts
from rivwq.validation import out_of_time as oot
from rivwq.validation import out_of_time_scenarios as scen
from tests import support_runner as support

CONFIG = scen.load_config()
REPO = support.REPO_ROOT
FOUR = ["01438500", "03378500", "01463500", "01184000"]


def read(name: str) -> dict:
    return yaml.safe_load((REPO / name).read_text(encoding="utf-8"))


def synthetic_test_rows(n_per_station: int = 6) -> pd.DataFrame:
    stations = [*FOUR, "06888990", "06892350"]
    rows = []
    for site_no in stations:
        for day in range(n_per_station):
            rows.append(
                {
                    "site_no": site_no,
                    "utc_date": pd.Timestamp("2025-03-01") + pd.Timedelta(days=day),
                    "target": "turbidity",
                    "site_layer": "core",
                    "approval": "approved" if day % 3 else "provisional",
                }
            )
    return pd.DataFrame(rows)


def test_config_has_no_problems_against_its_sources():
    assert scen.config_problems(CONFIG) == []


def test_scenario_names_equal_validation_yaml():
    assert list(CONFIG["scenarios"]) == read("config/validation.yaml")["out_of_time_scenarios"]


def test_code_names_are_the_names_used_by_full_counts():
    rows = synthetic_test_rows()
    counted = full_counts.approval_scenarios(rows, read("config/gate_a.yaml"))
    assert set(counted["scenario"]) == set(scen.code_names(CONFIG).values())
    assert scen.code_names(CONFIG) == {
        "all_data_with_provisional_labels": "a_all_labelled",
        "approved_only": "b_approved_only",
        "without_high_provisional_stations": "c_without_four_sites",
    }


def test_filters_select_the_same_rows_as_full_counts():
    rows = synthetic_test_rows()
    counted = full_counts.approval_scenarios(rows, read("config/gate_a.yaml"))
    totals = counted.groupby("scenario")["rows"].sum().to_dict()
    ours = scen.scenario_counts(rows, CONFIG)
    for name, code in scen.code_names(CONFIG).items():
        assert ours[name] == totals[code]


def test_four_station_lists_are_equal_in_all_three_files():
    validation = read("config/validation.yaml")["high_provisional"]["stations"]
    gate_a = read("config/gate_a.yaml")["out_of_time"]["scenario_c_excluded_sites"]
    assert CONFIG["excluded_stations"] == validation == gate_a == FOUR


def test_known_counts_of_each_scenario():
    rows = synthetic_test_rows()
    assert scen.scenario_counts(rows, CONFIG) == {
        "all_data_with_provisional_labels": 36,
        "approved_only": 24,
        "without_high_provisional_stations": 12,
    }


def test_scenario_b_keeps_only_approved_rows_and_keeps_the_index():
    rows = synthetic_test_rows()
    kept = scen.filter_rows(rows, "approved_only", CONFIG)
    assert set(kept["approval"]) == {"approved"}
    assert kept.index.tolist() == rows.index[rows["approval"] == "approved"].tolist()


def test_scenario_c_removes_exactly_the_four_stations():
    rows = synthetic_test_rows()
    kept = scen.filter_rows(rows, "without_high_provisional_stations", CONFIG)
    assert set(kept["site_no"]) == {"06888990", "06892350"}
    assert set(rows["site_no"]) - set(kept["site_no"]) == set(FOUR)


def test_scenario_a_keeps_every_row():
    rows = synthetic_test_rows()
    assert scen.filter_rows(rows, "all_data_with_provisional_labels", CONFIG) is rows


def with_missing_approval(positions: list[int]) -> pd.DataFrame:
    rows = synthetic_test_rows()
    rows["approval"] = rows["approval"].astype(object)
    rows.loc[positions, "approval"] = np.nan
    return rows


def test_missing_approval_is_kept_in_a_and_c_and_left_out_of_b():
    rows = with_missing_approval([5, 30])
    frames = scen.scenario_rows(rows, CONFIG)
    assert len(frames["all_data_with_provisional_labels"]) == 36
    assert len(frames["approved_only"]) == 24 - 1
    assert len(frames["without_high_provisional_stations"]) == 12
    assert frames["approved_only"]["approval"].notna().all()
    assert 30 in frames["without_high_provisional_stations"].index
    assert 5 not in frames["without_high_provisional_stations"].index


def test_missing_approval_is_counted_per_scenario():
    rows = with_missing_approval([5, 30])
    assert scen.missing_approval_counts(rows, CONFIG) == {
        "all_data_with_provisional_labels": 2,
        "approved_only": 0,
        "without_high_provisional_stations": 1,
    }


def test_missing_approval_matches_the_full_counts_scenarios():
    rows = with_missing_approval([5, 30])
    counted = full_counts.approval_scenarios(rows, read("config/gate_a.yaml"))
    totals = counted.groupby("scenario")["rows"].sum().to_dict()
    ours = scen.scenario_counts(rows, CONFIG)
    for name, code in scen.code_names(CONFIG).items():
        assert ours[name] == totals[code]


def test_other_approval_value_raises_with_the_row_count():
    rows = synthetic_test_rows()
    rows["approval"] = rows["approval"].astype(object)
    rows.loc[5, "approval"] = "estimated"
    with pytest.raises(scen.ApprovalValueError, match="1 test rows have another approval"):
        scen.filter_rows(rows, "approved_only", CONFIG)
    with pytest.raises(scen.ApprovalValueError, match="no row is dropped silently"):
        scen.scenario_rows(rows, CONFIG)


def test_approval_match_is_exact():
    rows = synthetic_test_rows()
    rows.loc[0, "approval"] = "Approved"
    with pytest.raises(scen.ApprovalValueError, match="Approved"):
        scen.filter_rows(rows, "approved_only", CONFIG)


def test_unknown_scenario_is_refused():
    with pytest.raises(scen.ScenarioConfigError, match="unknown scenario"):
        scen.filter_rows(synthetic_test_rows(), "b_approved_only", CONFIG)


def test_changed_station_list_is_reported():
    config = copy.deepcopy(CONFIG)
    config["excluded_stations"] = FOUR[:3]
    problems = scen.config_problems(config)
    assert any("validation.yaml" in problem for problem in problems)
    assert any("gate_a.yaml" in problem for problem in problems)
    with pytest.raises(scen.ScenarioConfigError):
        scen.assert_config(config)


def test_scenario_frames_are_accepted_by_the_out_of_time_statistics():
    settings = read("config/validation.yaml")
    frames = scen.scenario_rows(synthetic_test_rows(), CONFIG)
    assert set(frames) == set(settings["out_of_time_scenarios"])
    with pytest.raises(oot.ScenarioError):
        oot.out_of_time_by_scenario(
            {scen.code_names(CONFIG)[name]: frame for name, frame in frames.items()},
            "turbidity",
            settings,
            read("config/validation_amendments.yaml"),
        )
