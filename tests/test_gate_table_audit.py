import numpy as np
import pandas as pd
import pytest

from rivwq.matching import gate_a
from rivwq.validation import gate_table_audit as audit

SETTINGS = audit.load_config()
EFFECTIVE = {"autocorrelation_max_gap_days": 6.0, "autocorrelation_clip": 0.99}
MINIMUM = 30


def make_rows(site, group, target, values, layer="core", start="2020-01-01", qc="standard"):
    dates = pd.date_range(start, periods=len(values), freq="2D", tz="UTC")
    return pd.DataFrame(
        {
            "site_no": site,
            "site_layer": layer,
            "cv_group": group,
            "target": target,
            "qc_level": qc,
            "sensitivity_only": False,
            "utc_date": dates,
            "value": values,
        }
    )


def test_verify_table_rejects_a_wrong_hash(tmp_path):
    path = tmp_path / "table.parquet"
    path.write_bytes(b"content")
    with pytest.raises(audit.TableHashError):
        audit.verify_table(path, "b77916c4")


def test_verify_table_returns_the_full_digest(tmp_path):
    path = tmp_path / "table.parquet"
    path.write_bytes(b"content")
    digest = audit.verify_table(path, "")
    assert len(digest) == 64


def test_gate_a_filter_keeps_only_core_standard_rows():
    frame = pd.concat(
        [
            make_rows("01", "a", "turbidity", [1.0, 2.0]),
            make_rows("02", "b", "turbidity", [1.0], layer="extended_caveat"),
            make_rows("03", "c", "turbidity", [1.0], qc="lenient"),
        ]
    )
    kept, removed = audit.gate_a_filter(frame, SETTINGS)
    assert set(kept["site_no"]) == {"01"}
    assert removed["rows_not_core"] == 1
    assert removed["rows_core_not_standard_qc"] == 1


def test_thresholds_are_cumulative_and_total_matches_station_sum():
    frame = pd.concat(
        [
            make_rows("01", "a", "turbidity", [-1.0, 0.0, 0.3, 0.7, 1.5, 5.0]),
            make_rows("02", "b", "turbidity", [0.05, 3.0]),
        ]
    )
    result = audit.turbidity_threshold_table(frame, SETTINGS).set_index("site_no")
    assert result.loc["01", "rows_le_0"] == 2
    assert result.loc["01", "rows_below_0p1"] == 2
    assert result.loc["01", "rows_below_0p5"] == 3
    assert result.loc["01", "rows_below_1p0"] == 4
    assert result.loc["01", "rows_below_2p0"] == 5
    assert result.loc["total", "rows"] == 8
    assert result.loc["total", "rows_below_0p1"] == 3


def test_fchl_codes_take_unit_from_the_catalog_and_flag_missing_ones():
    gate = pd.concat(
        [
            make_rows("01", "a", "fchl", [1.0, 2.0]),
            make_rows("02", "b", "fchl", [1.0], layer="extended_caveat"),
        ]
    )
    sites = {
        "01": {"layer": "core", "targets": {"fchl": True}, "fchl_code": "32316"},
        "02": {"layer": "extended_caveat", "targets": {"fchl": True}, "fchl_code": "32315"},
    }
    catalog = pd.DataFrame(
        {"site_no": ["01"], "parameter_code": ["32316"], "unit_of_measure": ["ug/l"]}
    )
    settings = {**SETTINGS, "separate_fchl_stations": ["02"]}
    result = audit.fchl_codes_table(gate, sites, catalog, settings).set_index("site_no")
    assert result.loc["01", "unit"] == "ug/l"
    assert result.loc["01", "set"] == "core"
    assert result.loc["01", "rows"] == 2
    assert result.loc["02", "unit"] == SETTINGS["missing_text"]
    assert result.loc["02", "set"] == "separate"


def test_group_n_eff_is_the_sum_of_station_values_from_the_gate_a_function():
    first = make_rows("01", "g", "dissolved_oxygen", [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 5.0, 8.0])
    second = make_rows("02", "g", "dissolved_oxygen", [2.0, 1.0, 4.0, 3.0, 6.0, 5.0, 7.0, 9.0])
    core = pd.concat([first, second])
    stations = audit.station_effective_n(core, EFFECTIVE)
    groups = audit.group_table(core, stations, MINIMUM)
    expected = sum(
        gate_a.effective_n(part["utc_date"], part["value"], EFFECTIVE)["n_eff"]
        for part in (first, second)
    )
    assert groups.loc[0, "n_eff_sum"] == pytest.approx(expected)
    assert groups.loc[0, "stations"] == 2
    assert groups.loc[0, "n_eff_status"] == audit.BELOW
    assert groups.loc[0, "rows_below_min"]


def test_group_with_no_defined_n_eff_is_marked_undefined():
    core = make_rows("01", "g", "turbidity", [1.0, 2.0])
    stations = audit.station_effective_n(core, EFFECTIVE)
    groups = audit.group_table(core, stations, MINIMUM)
    assert groups.loc[0, "n_eff_status"] == audit.UNDEFINED
    assert np.isnan(groups.loc[0, "n_eff_sum"])


def test_years_covered_counts_distinct_calendar_years():
    core = make_rows("01", "g", "turbidity", [1.0] * 4, start="2020-12-30")
    groups = audit.group_table(core, audit.station_effective_n(core, EFFECTIVE), MINIMUM)
    assert groups.loc[0, "years_covered"] == 2
    assert groups.loc[0, "years"] == "2020|2021"


def test_groups_under_minimum_lists_only_small_groups():
    core = pd.concat(
        [
            make_rows("01", "small", "turbidity", [1.0] * 5),
            make_rows("02", "large", "turbidity", [1.0] * 40),
        ]
    )
    small = audit.groups_under_minimum(audit.rows_before_by_group(core), MINIMUM)
    assert list(small["cv_group"]) == ["small"]


def test_summary_counts_groups_by_status():
    groups = pd.DataFrame(
        {
            "target": ["dissolved_oxygen"] * 3,
            "rows_below_min": [True, False, False],
            "n_eff_status": [audit.BELOW, audit.BELOW, audit.UNDEFINED],
        }
    )
    summary = audit.group_summary(groups).iloc[0]
    assert summary["groups"] == 3
    assert summary["groups_rows_below_min"] == 1
    assert summary["groups_n_eff_below_min"] == 2
    assert summary["groups_n_eff_undefined"] == 1


def gate_rows():
    frame = make_rows("01", "a", "turbidity", [1.0, 2.0, 3.0])
    frame["system_index"] = ["s1", "s2", "s3"]
    frame["time_utc"] = frame["utc_date"]
    return frame


def source_rows(scenes):
    return pd.DataFrame(
        {
            "site_no": "01",
            "system_index": scenes,
            "time_utc": pd.date_range("2020-01-01", periods=len(scenes), freq="2D", tz="UTC"),
            "discharge": 1.0,
        }
    )


def test_join_keeps_rows_and_reports_clean_checks():
    joined, checks = audit.join_one_to_one(gate_rows(), source_rows(["s1", "s2", "s3", "s4"]), "x")
    assert len(joined) == 3
    assert checks["x_unmatched_rows"] == 0
    assert checks["x_time_utc_mismatch_rows"] == 0


def test_join_rejects_unmatched_gate_rows():
    with pytest.raises(audit.JoinError):
        audit.join_one_to_one(gate_rows(), source_rows(["s1", "s2"]), "x")


def test_join_rejects_duplicate_source_keys():
    with pytest.raises(audit.JoinError):
        audit.join_one_to_one(gate_rows(), source_rows(["s1", "s2", "s3", "s3"]), "x")


def test_join_rejects_duplicate_gate_keys():
    gate = pd.concat([gate_rows(), gate_rows().iloc[:1]])
    with pytest.raises(audit.JoinError):
        audit.join_one_to_one(gate, source_rows(["s1", "s2", "s3"]), "x")


def test_join_counts_time_mismatches():
    source = source_rows(["s1", "s2", "s3"])
    source.loc[0, "time_utc"] = pd.Timestamp("2019-01-01", tz="UTC")
    _, checks = audit.join_one_to_one(gate_rows(), source, "x")
    assert checks["x_time_utc_mismatch_rows"] == 1


def test_period_check_rejects_a_2025_timestamp():
    times = pd.Series(pd.to_datetime(["2024-12-31 23:00", "2025-01-01 00:00"], utc=True))
    with pytest.raises(audit.DateRangeError):
        audit.assert_within_period(times, SETTINGS, "x")
    audit.assert_within_period(times.iloc[:1], SETTINGS, "x")


def test_complete_case_counts_losses_by_variable():
    frame = make_rows("01", "g", "turbidity", [1.0] * 5)
    frame["discharge"] = [1.0, np.nan, 1.0, np.nan, 1.0]
    frame["stage"] = [1.0, 1.0, np.nan, np.nan, 1.0]
    frame["B2_mean"] = 1.0
    summary, by_variable = audit.complete_case_counts(
        frame, ["cv_group", "target"], ["discharge", "stage", "B2_mean"], "text"
    )
    row = summary.iloc[0]
    assert (row["rows_before"], row["rows_after_a"], row["rows_lost_a"]) == (5, 2, 3)
    assert row["rows_lost_one_variable"] == 2
    assert row["rows_lost_several_variables"] == 1
    assert row["rows_after_b_with_temperature"] == "text"
    counted = by_variable.set_index("variable")
    assert counted.loc["discharge", "rows_missing"] == 2
    assert counted.loc["discharge", "rows_lost_only_because"] == 1
    assert counted.loc["B2_mean", "rows_missing"] == 0


def test_matched_coverage_counts_non_missing_only():
    frame = make_rows("01", "g", "turbidity", [1.0] * 4)
    frame["discharge"] = [1.0, np.nan, 1.0, 1.0]
    frame["stage"] = np.nan
    result = audit.matched_coverage_table(frame, SETTINGS).iloc[0]
    assert result["discharge_non_missing"] == 3
    assert result["discharge_share"] == pytest.approx(0.75)
    assert result["stage_non_missing"] == 0


def test_temperature_catalog_reports_presence_and_years():
    gate = pd.concat(
        [make_rows("01", "a", "turbidity", [1.0]), make_rows("02", "b", "turbidity", [1.0])]
    )
    catalog = pd.DataFrame(
        {
            "site_no": ["01", "01", "02"],
            "parameter_code": ["00010", "00060", "00060"],
            "begin": ["2012-03-01 00:00:00+00:00"] * 3,
            "end": ["2026-01-01 00:00:00+00:00"] * 3,
        }
    )
    result = audit.temperature_catalog_table(gate, catalog, "00010", "none").set_index("site_no")
    assert result.loc["01", "present_in_catalog"]
    assert result.loc["01", "first_year"] == 2012
    assert result.loc["01", "last_year"] == 2026
    assert not result.loc["02", "present_in_catalog"]
    assert result.loc["02", "first_year"] == "none"


def test_reference_comparison_rounds_the_core_total():
    stations = pd.DataFrame(
        {
            "unit": "u",
            "site_layer": ["core", "core", "extended_caveat"],
            "target": "turbidity",
            "n_eff": [10.2, 5.4, 100.0],
        }
    )
    result = audit.reference_comparison(stations, {"turbidity": 16}, "label").iloc[0]
    assert result["total"] == pytest.approx(15.6)
    assert result["rounds_to_reference"]
