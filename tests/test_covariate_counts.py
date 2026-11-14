import numpy as np
import pandas as pd
import pytest

from rivwq.validation import covariate_counts as counts
from rivwq.validation import covariates_overpass as covariates
from rivwq.validation import gate_table_audit as audit

SETTINGS = covariates.load_config()
REASONS = SETTINGS["reasons"]
BANDS = ["B1", "B2"]
NAN = np.nan


def make_rows(site, group, target, spec, change, temp, bands=1.0, reasons=None, layer="core"):
    size = len(spec)
    reasons = reasons or {}
    frame = pd.DataFrame(
        {
            "site_no": site,
            "site_layer": layer,
            "cv_group": group,
            "target": target,
            "system_index": [f"{site}_{target}_{index}" for index in range(size)],
            "log_q_spec": spec,
            "dlogq_24h": change,
            "temp_c": temp,
            "q_cfs": spec,
            "q_24h_cfs": change,
            "stage_ft": 1.0,
            "B1_mean": bands,
            "B2_mean": 1.0,
        }
    )
    for feature in SETTINGS["count_features"]:
        column = feature + SETTINGS["reason_suffix"]
        default = REASONS["no_valid_reading"]
        frame[column] = np.where(frame[feature].isna(), reasons.get(feature, default), None)
    return frame


def sample() -> pd.DataFrame:
    return pd.concat(
        [
            make_rows("01", "a", "turbidity", [1.0, 2.0, 3.0, 4.0], [0.1, NAN, 0.3, 0.4], 5.0),
            make_rows(
                "02",
                "a",
                "turbidity",
                [1.0, NAN, 3.0],
                [0.1, NAN, 0.3],
                [5.0, 6.0, NAN],
                reasons={"log_q_spec": REASONS["q_not_positive"]},
            ),
            make_rows("03", "b", "dissolved_oxygen", [1.0, 2.0], [0.1, 0.2], [5.0, 6.0]),
        ],
        ignore_index=True,
    )


def test_non_missing_counts_follow_the_values():
    result = counts.non_missing_table(sample(), SETTINGS)
    row = result[(result["site_no"] == "01") & (result["target"] == "turbidity")].iloc[0]
    assert row["rows"] == 4
    assert row["log_q_spec_non_missing"] == 4
    assert row["dlogq_24h_non_missing"] == 3
    other = result[result["site_no"] == "02"].iloc[0]
    assert other["temp_c_non_missing"] == 2


def test_reason_counts_add_up_to_the_missing_rows():
    frame = sample()
    result = counts.reason_table(frame, SETTINGS)
    per_feature = result.groupby(["site_no", "target", "feature"])["rows"].sum()
    assert per_feature[("01", "turbidity", "dlogq_24h")] == 1
    assert per_feature[("02", "turbidity", "log_q_spec")] == 1
    assert counts.reason_mismatches(frame, SETTINGS) == 0
    reason_row = result[(result["site_no"] == "02") & (result["feature"] == "log_q_spec")].iloc[0]
    assert reason_row["reason"] == REASONS["q_not_positive"]


def test_a_value_without_a_reason_is_counted_as_a_mismatch():
    frame = sample()
    frame.loc[0, "temp_c_reason"] = REASONS["no_valid_reading"]
    assert counts.reason_mismatches(frame, SETTINGS) == 1


def test_nonpositive_discharge_is_split_into_zero_and_negative():
    frame = pd.concat(
        [make_rows("01", "a", "turbidity", [0.0, -2.0, 5.0, NAN], [1.0] * 4, 5.0)],
        ignore_index=True,
    )
    frame["q_cfs"] = frame["log_q_spec"]
    row = counts.nonpositive_discharge_table(frame, SETTINGS).iloc[0]
    assert row["rows"] == 4
    assert row["rows_discharge_present"] == 3
    assert row["rows_discharge_le_0"] == 2
    assert row["rows_discharge_eq_0"] == 1
    assert row["rows_discharge_lt_0"] == 1


def test_drainage_area_table_marks_missing_areas():
    areas = pd.Series({"01": 10.0, "02": NAN}, name="drainage_area_sqmi")
    frame = sample()
    result = counts.drainage_area_table(areas, frame, SETTINGS)
    assert result["present"].tolist() == [True, False]


def test_consistency_reports_equal_different_and_largest_gap():
    ours = pd.Series([1.0, 2.0, NAN, 4.0, NAN])
    theirs = pd.Series([1.0, 2.5, NAN, NAN, 5.0])
    row = counts.consistency_row("all", ours, theirs)
    assert row["rows_compared"] == 5
    assert row["rows_equal"] == 2
    assert row["rows_different"] == 3
    assert row["rows_different_both_present"] == 1
    assert row["rows_different_one_missing"] == 2
    assert row["max_abs_difference"] == pytest.approx(0.5)


def test_identical_series_have_zero_differences():
    series = pd.Series([1.0, NAN, 3.0])
    row = counts.consistency_row("all", series, series.copy())
    assert row["rows_different"] == 0
    assert row["max_abs_difference"] == 0.0


def per_site_frame(frame: pd.DataFrame, shift: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "site_no": frame["site_no"],
            "system_index": frame["system_index"],
            "discharge": frame["q_cfs"] + shift,
        }
    ).drop_duplicates(["site_no", "system_index"])


def test_consistency_table_has_a_total_row_and_one_row_per_station():
    frame = sample()
    result = counts.consistency_table(frame, per_site_frame(frame, 0.25), SETTINGS)
    assert result["site_no"].tolist() == ["all", "01", "02", "03"]
    assert result.iloc[0]["rows_compared"] == len(frame)
    assert result.iloc[0]["max_abs_difference"] == pytest.approx(0.25)


def test_consistency_table_refuses_rows_without_a_per_site_value():
    frame = sample()
    with pytest.raises(audit.JoinError):
        counts.consistency_table(frame, per_site_frame(frame).iloc[1:], SETTINGS)


def complete_case_sample() -> pd.DataFrame:
    return pd.concat(
        [
            make_rows("01", "a", "turbidity", [1.0] * 4, [0.1, NAN, 0.3, 0.4], 5.0),
            make_rows("02", "a", "turbidity", [1.0] * 3, [0.1, 0.2, 0.3], [5.0, NAN, 5.0]),
            make_rows("03", "b", "turbidity", [1.0] * 2, [0.1, 0.2], 5.0, bands=[NAN, 1.0]),
        ],
        ignore_index=True,
    )


def test_the_r0_set_loses_fewer_rows_than_the_full_set():
    tables = counts.complete_case_tables(complete_case_sample(), SETTINGS, BANDS, 3)
    by_group = tables["c4_by_group"]
    full = by_group[(by_group["set"] == "full") & (by_group["cv_group"] == "a")].iloc[0]
    r0 = by_group[(by_group["set"] == "r0") & (by_group["cv_group"] == "a")].iloc[0]
    assert full["rows_before"] == r0["rows_before"] == 7
    assert full["rows_after_a"] == 5
    assert r0["rows_after_a"] == 6


def test_the_variable_causing_each_loss_is_reported():
    tables = counts.complete_case_tables(complete_case_sample(), SETTINGS, BANDS, 3)
    by_variable = tables["c4_missing_by_variable_group"]
    full_a = by_variable[(by_variable["set"] == "full") & (by_variable["cv_group"] == "a")]
    lost = full_a.set_index("variable")["rows_lost_only_because"]
    assert lost["dlogq_24h"] == 1
    assert lost["temp_c"] == 1
    r0 = by_variable[(by_variable["set"] == "r0") & (by_variable["cv_group"] == "b")]
    assert "dlogq_24h" not in r0["variable"].tolist()
    assert r0.set_index("variable")["rows_lost_only_because"]["B1_mean"] == 1


def test_the_complete_case_tables_do_not_carry_the_temperature_placeholder():
    tables = counts.complete_case_tables(complete_case_sample(), SETTINGS, BANDS, 3)
    assert counts.DROPPED_COLUMN not in tables["c4_by_station"].columns
    assert counts.DROPPED_COLUMN not in tables["c4_by_group"].columns


def test_groups_under_the_minimum_are_listed_before_and_after():
    tables = counts.complete_case_tables(complete_case_sample(), SETTINGS, BANDS, 3)
    listed = tables["c4_groups_under_min_rows"]
    full = listed[listed["set"] == "full"]
    before = full[full["stage"] == "before"]
    after = full[full["stage"] == "after"]
    assert before["cv_group"].tolist() == ["b"]
    assert sorted(after["cv_group"]) == ["b"]
    r0 = listed[(listed["set"] == "r0") & (listed["stage"] == "after")]
    assert r0["cv_group"].tolist() == ["b"]


def test_a_group_that_only_falls_under_the_minimum_after_the_filter_is_listed_once_after():
    frame = make_rows("01", "a", "turbidity", [1.0] * 4, [0.1, NAN, NAN, 0.4], 5.0)
    tables = counts.complete_case_tables(frame, SETTINGS, BANDS, 3)
    listed = tables["c4_groups_under_min_rows"]
    full = listed[listed["set"] == "full"]
    assert full["stage"].tolist() == ["after"]
    assert listed[listed["set"] == "r0"].empty
