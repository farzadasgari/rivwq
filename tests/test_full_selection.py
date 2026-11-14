import numpy as np
import pandas as pd
import pytest

from rivwq.matching import full_funnel, full_selection, gate_rule, primary
from tests.support_matching import regular
from tests.test_matching_table import QC

RULE = gate_rule.load_rule()
SETTINGS = primary.load_full_config()["selection_audit"]
SITE = {"site_no": "0001", "layer": "core", "cv_group": "alpha"}


def stages(index, matched=None):
    return {
        "overpass_days": index,
        "valid_scene_days": index,
        "matched_days": index if matched is None else matched,
    }


def series(values, start="2020-01-01"):
    index = pd.date_range(start, periods=len(values), freq="D", tz="UTC")
    return pd.Series(values, index=index, dtype="float64")


def test_daily_values_are_utc_daily_means_inside_the_gate_period_only():
    tidy = regular("2024-12-31 00:00", 96 * 3, "15min", code="63680", values=list(range(288)))
    daily = full_selection.daily_values(tidy, QC, "standard", "63680", RULE)
    assert list(daily.index) == [pd.Timestamp("2024-12-31", tz="UTC")]
    assert daily.iloc[0] == pytest.approx(np.mean(range(96)))


def test_daily_values_leave_out_qc_excluded_readings():
    tidy = regular("2024-06-01 00:00", 96, "15min", code="63680", values=[10.0] * 96)
    tidy.loc[tidy.index[:48], "qualifiers"] = "ICE"
    tidy.loc[tidy.index[0], "value"] = 1000.0
    daily = full_selection.daily_values(tidy, QC, "standard", "63680", RULE)
    assert daily.iloc[0] == pytest.approx(10.0)


def test_discharge_classes_use_the_stations_own_quintiles():
    discharge = series(range(1, 101))
    classes = full_selection.discharge_class(discharge, SETTINGS["discharge_class_edges"])
    assert classes.iloc[0] == 0
    assert classes.iloc[-1] == 4
    counts = classes.value_counts().sort_index()
    assert counts.tolist() == [20, 20, 20, 20, 20]


def test_standardized_difference_is_zero_for_identical_samples_and_signed():
    a = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert full_selection.standardized_difference(a, a) == 0.0
    assert full_selection.standardized_difference(a + 1, a) > 0
    assert full_selection.standardized_difference(a - 1, a) < 0
    assert np.isnan(full_selection.standardized_difference(pd.Series([1.0]), a))


def test_all_days_stage_has_zero_difference_and_a_biased_stage_does_not():
    values = series(list(range(1, 101)))
    discharge = series(list(range(1, 101)))
    dates = {
        "overpass_days": values.index[::5],
        "valid_scene_days": values.index[:20],
        "matched_days": values.index[:10],
    }
    rows, _ = full_selection.selection_rows(
        SITE, "turbidity", values, discharge, dates, SETTINGS, 50.0
    )
    frame = pd.DataFrame(rows).set_index("stage")
    assert frame.loc["all_days", "smd"] == 0.0
    assert frame.loc["matched_days", "smd"] < -1.0
    assert frame.loc["matched_days", "share_above_threshold"] == 0.0
    assert frame.loc["all_days", "share_above_threshold"] == pytest.approx(0.5)
    assert frame.loc["matched_days", "q50"] == pytest.approx(5.5)
    assert frame.loc["matched_days", "discharge_class_1"] == 1.0


def test_season_shares_sum_to_one_and_follow_the_utc_month():
    values = series([1.0] * 366, "2020-01-01")
    discharge = series([1.0] * 366, "2020-01-01")
    rows, _ = full_selection.selection_rows(
        SITE,
        "turbidity",
        values,
        discharge,
        {
            "overpass_days": values.index,
            "valid_scene_days": values.index,
            "matched_days": values.index,
        },
        SETTINGS,
        None,
    )
    row = pd.DataFrame(rows).set_index("stage").loc["all_days"]
    seasons = [row[f"season_{name}"] for name in SETTINGS["seasons"]]
    assert sum(seasons) == pytest.approx(1.0)
    assert row["season_DJF"] == pytest.approx((31 + 29 + 31) / 366)


def test_days_without_a_value_are_counted_not_dropped_silently():
    values = series([1.0, 2.0, 3.0])
    discharge = series([1.0, 2.0, 3.0])
    extra = values.index.append(pd.DatetimeIndex([pd.Timestamp("2021-01-01", tz="UTC")]))
    rows, _ = full_selection.selection_rows(
        SITE,
        "turbidity",
        values,
        discharge,
        {"overpass_days": extra, "valid_scene_days": extra, "matched_days": extra},
        SETTINGS,
        None,
    )
    row = pd.DataFrame(rows).set_index("stage").loc["overpass_days"]
    assert row["days"] == 3
    assert row["days_without_value"] == 1


def test_pooled_summary_uses_within_station_z_scores_and_raw_threshold_share():
    first = series([10.0, 20.0, 30.0, 40.0])
    second = series([1000.0, 2000.0, 3000.0, 4000.0])
    frames = {}
    for name, values in (("a", first), ("b", second)):
        _, frames[name] = full_selection.selection_rows(
            {**SITE, "site_no": name},
            "turbidity",
            values,
            values,
            {
                "overpass_days": values.index,
                "valid_scene_days": values.index,
                "matched_days": values.index[:2],
            },
            SETTINGS,
            200.0,
        )
    rows = pd.DataFrame(full_selection.pooled_rows(frames, "turbidity", SETTINGS, 200.0)).set_index(
        "stage"
    )
    assert rows.loc["all_days", "smd"] == pytest.approx(0.0, abs=1e-9)
    assert rows.loc["matched_days", "smd"] < 0
    assert rows.loc["all_days", "share_above_threshold"] == pytest.approx(0.5)


def test_stage_dates_follow_scene_status_and_period():
    scenes = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(
                ["2020-01-01 10:00", "2020-01-01 10:05", "2020-01-05 00:00", "2025-01-02 00:00"],
                utc=True,
            ),
            "scene_status": ["valid", "valid", "below_minimum_valid_share", "valid"],
        }
    )
    matched = pd.Series(pd.to_datetime(["2020-01-01"], utc=True))
    result = full_selection.stage_dates(scenes, matched, RULE)
    assert len(result["overpass_days"]) == 2
    assert len(result["valid_scene_days"]) == 1
    assert len(result["matched_days"]) == 1


def test_pixel_loss_uses_pixel_counts_and_turbidity_deciles_only():
    times = pd.date_range("2020-01-01", periods=100, freq="D", tz="UTC")
    turbidity = pd.Series(np.arange(100, dtype=float), index=times)
    fraction = np.where(np.arange(100) >= 50, 0.9, 0.2)
    count = np.where(np.arange(100) >= 80, 0, np.where(np.arange(100) >= 50, 90, 20))
    scenes = pd.DataFrame(
        {
            "system_index": [f"s{i}" for i in range(100)],
            "time_utc": times + pd.Timedelta(hours=10),
            "total_count": 100,
            "valid_count": count,
            "valid_fraction": np.where(count == 0, 0.0, fraction),
        }
    )
    scenes["scene_status"] = full_funnel.scene_status(
        scenes.assign(has_cloud_score=True), RULE["primary"]["valid_fraction"]
    )
    result = full_selection.pixel_loss_by_decile(scenes, turbidity, 10, RULE)
    assert len(result) == 10
    assert result["scenes"].sum() == 100
    assert result.loc[0, "scenes_valid"] == 0
    assert result.loc[5, "scenes_valid"] == 10
    assert result.loc[9, "scenes_zero_valid_pixels"] == 10
    assert not any("B2" in column for column in result.columns)
    assert (
        result["scenes_zero_valid_pixels"]
        + result["scenes_valid"]
        + result["scenes_below_minimum_share"]
        == result["scenes"]
    ).all()
