import numpy as np
import pandas as pd
import pytest

from rivwq.matching import overpass
from rivwq.matching import overpass_diagnostics as diag
from tests.test_overpass import UNIT, make_row, table

BANDS = ["B2", "B3"]
SETTINGS = {"autocorrelation_max_gap_days": 6.0, "autocorrelation_clip": 0.99}


def scene(
    site, scene_name, tile, time, orbit=11, spacecraft="S2A", valid=500, total=600, level=100.0
):
    stamp = pd.Timestamp(time, tz="UTC")
    row = {
        "site_no": site,
        "system_index": scene_name,
        "time_utc": stamp,
        "utc_date": stamp.floor("D"),
        "mgrs_tile": tile,
        "relative_orbit": orbit,
        "spacecraft": spacecraft,
        "valid_count": valid,
        "total_count": total,
        overpass.DATATAKE: scene_name.split("_")[0],
    }
    for band in BANDS:
        for reducer in diag.REDUCERS:
            row[f"{band}_{reducer}"] = level
    return row


def two_scenes(**second):
    first = scene("01", "20240301T101010_a_T14SQJ", "14SQJ", "2024-03-01 16:00:01")
    other = {**first, **second}
    other["system_index"] = second.get("system_index", "20240301T101010_b_T14SQH")
    other["mgrs_tile"] = "14SQH"
    other["time_utc"] = pd.Timestamp("2024-03-01 16:00:07", tz="UTC")
    return pd.DataFrame([first, other])


def matched(rows):
    return table(rows)


def test_station_counts_ratio_and_share_of_rows_in_multi_scene_groups():
    rows = matched(
        [
            make_row("01", "s1", "14SQJ", "2024-03-01 16:00:01", 500),
            make_row("01", "s2", "14SQH", "2024-03-01 16:00:07", 500),
            make_row("01", "s3", "14SQJ", "2024-03-06 16:00:01", 500),
        ]
    )
    result = diag.station_counts(rows, "gate").iloc[0]
    assert result["scene_rows"] == 3
    assert result["station_days"] == 2
    assert result["scene_rows_per_station_day"] == pytest.approx(1.5)
    assert result["groups_multi_scene"] == 1
    assert result["share_scene_rows_in_multi"] == pytest.approx(2 / 3)


def test_pooled_counts_match_the_station_counts():
    rows = matched(
        [
            make_row("01", "s1", "14SQJ", "2024-03-01 16:00:01", 500),
            make_row("01", "s2", "14SQH", "2024-03-01 16:00:07", 500),
            make_row("02", "s3", "14SQJ", "2024-03-06 16:00:01", 500),
        ]
    )
    pooled = diag.pooled_counts(rows, "gate")
    stations = diag.station_counts(rows, "gate")
    assert pooled["scene_rows"] == stations["scene_rows"].sum()
    assert pooled["station_days"] == stations["station_days"].sum()
    assert pooled["max_scenes_in_a_group"] == 2


def test_target_group_counts_give_the_rows_a_collapse_would_remove():
    rows = matched(
        [
            make_row("01", "s1", "14SQJ", "2024-03-01 16:00:01", 500),
            make_row("01", "s2", "14SQH", "2024-03-01 16:00:07", 500),
            make_row("01", "s1", "14SQJ", "2024-03-01 16:00:01", 500, target="fchl"),
        ]
    )
    result = {row["target"]: row for row in diag.target_group_counts(rows, "gate")}
    assert result["turbidity"]["extra_rows_beyond_one_per_group"] == 1
    assert result["fchl"]["extra_rows_beyond_one_per_group"] == 0
    assert result["all"]["rows"] == 3


def test_the_collapse_removes_exactly_the_extra_rows_counted_by_the_diagnostics():
    rows = matched(
        [
            make_row("01", "s1", "14SQJ", "2024-03-01 16:00:01", 500),
            make_row("01", "s2", "14SQH", "2024-03-01 16:00:07", 400),
            make_row("01", "s3", "14SQJ", "2024-03-06 16:00:01", 500),
        ]
    )
    extra = diag.target_group_counts(rows, "gate")[-1]["extra_rows_beyond_one_per_group"]
    _, dropped = overpass.collapse(rows, UNIT["unit"]["key"], UNIT)
    assert len(dropped) == extra


def test_evidence_marks_same_datatake_neighbours_as_one_overpass():
    evidence = diag.group_evidence(two_scenes())
    row = evidence.iloc[0]
    assert (row["scenes"], row["orbits"], row["datatakes"], row["tiles"]) == (2, 1, 1, 2)
    assert row["gap_seconds"] == pytest.approx(6.0)


def test_evidence_flags_two_spacecraft_with_different_datatakes_and_orbits():
    frame = two_scenes(system_index="20240301T102010_b_T14SQH", relative_orbit=12, spacecraft="S2C")
    frame[overpass.DATATAKE] = frame["system_index"].str.split("_").str[0]
    row = diag.group_evidence(frame).iloc[0]
    assert (row["orbits"], row["datatakes"], row["spacecraft"]) == (2, 2, 2)
    summary = diag.evidence_summary(diag.group_evidence(frame), frame).iloc[0]
    assert summary["groups_more_than_one_datatake"] == 1
    assert summary["groups_same_orbit_and_datatake"] == 0


def test_an_overpass_on_two_utc_dates_is_counted():
    first = scene("01", "20240301T235950_a_T14SQJ", "14SQJ", "2024-03-01 23:59:55")
    second = scene("01", "20240301T235950_b_T14SQH", "14SQH", "2024-03-02 00:00:05")
    spans, ids = diag.overpass_date_spans(pd.DataFrame([first, second]))
    assert (spans, ids) == (1, 1)


def test_same_reading_identical_when_both_tiles_use_one_reading():
    frame = table(
        [
            make_row("01", "20240301T101010_a_T14SQJ", "14SQJ", "2024-03-01 16:00:01", 500),
            make_row("01", "20240301T101010_b_T14SQH", "14SQH", "2024-03-01 16:00:01", 400),
        ]
    )
    evidence = diag.group_evidence(
        pd.DataFrame(
            [
                scene("01", "20240301T101010_a_T14SQJ", "14SQJ", "2024-03-01 16:00:01"),
                scene("01", "20240301T101010_b_T14SQH", "14SQH", "2024-03-01 16:00:01"),
            ]
        )
    )
    result = diag.same_reading_by_class(frame, evidence, "gate").iloc[0]
    assert (result["groups"], result["identical"]) == (1, 1)
    assert result["group_class"] == diag.SAME_DATATAKE


def test_same_reading_detects_a_different_value():
    frame = table(
        [
            make_row(
                "01", "20240301T101010_a_T14SQJ", "14SQJ", "2024-03-01 16:00:01", 500, value=5.0
            ),
            make_row(
                "01", "20240301T101010_b_T14SQH", "14SQH", "2024-03-01 16:00:01", 400, value=6.0
            ),
        ]
    )
    evidence = pd.DataFrame(
        [{"site_no": "01", "utc_date": frame["utc_date"].iloc[0], "datatakes": 1}]
    )
    result = diag.same_reading_by_class(frame, evidence, "gate").iloc[0]
    assert result["different_value"] == 1


def test_pair_agreement_is_zero_for_equal_scenes_and_known_for_a_shifted_one():
    pairs = diag.pair_agreement(two_scenes(), BANDS)
    assert pairs["B2_mean"].iloc[0] == 0.0
    shifted = two_scenes()
    shifted.loc[1, "B2_mean"] = 150.0
    pairs = diag.pair_agreement(shifted, BANDS)
    assert pairs["B2_mean"].iloc[0] == pytest.approx(50.0 / 125.0)


def test_pair_agreement_drops_non_positive_reflectance():
    frame = two_scenes()
    frame.loc[1, "B3_median"] = 0.0
    pairs = diag.pair_agreement(frame, BANDS)
    assert np.isnan(pairs["B3_median"].iloc[0])
    summary = diag.agreement_summary(pairs, BANDS, 0.9)
    dropped = summary[(summary["band"] == "B3") & (summary["reducer"] == "median")]
    assert dropped["pairs_dropped_nonpositive"].iloc[0] == 1


def test_pair_counts_and_overlap_split():
    frame = two_scenes()
    frame.loc[1, ["valid_count", "total_count"]] = [100, 300]
    pairs = diag.pair_agreement(frame, BANDS)
    assert pairs["valid_count_abs_diff"].iloc[0] == 400
    assert pairs["total_count_ratio"].iloc[0] == pytest.approx(0.5)
    split = diag.overlap_split(pairs, BANDS, 0.95)
    assert split.set_index("overlap_class").loc["ratio_below_0.95", "pairs"] == 1
    counts = diag.count_summary(pairs, [0.1, 0.5, 0.9])
    assert set(counts["quantity"]) == {
        "valid_count_abs_diff",
        "valid_count_rel_diff",
        "total_count_ratio",
    }


def series(values, start="2024-01-01"):
    dates = pd.date_range(start, periods=len(values), freq="D", tz="UTC")
    rows = [
        make_row("01", f"s{i}", "14SQJ", str(date + pd.Timedelta(hours=10)), 500, value=value)
        for i, (date, value) in enumerate(zip(dates, values, strict=True))
    ]
    return table(rows)


def test_effective_n_of_a_strongly_autocorrelated_series_is_small():
    smooth = diag.effective_n_station(series(np.linspace(1.0, 30.0, 30)), SETTINGS).iloc[0]
    assert smooth["lag1_correlation_used"] == pytest.approx(0.99)
    assert smooth["n_eff"] < 0.02 * smooth["dates"]


def test_effective_n_of_an_alternating_series_clips_to_zero_correlation():
    alternating = diag.effective_n_station(series([1.0, 5.0] * 15), SETTINGS).iloc[0]
    assert alternating["lag1_correlation"] < 0
    assert alternating["lag1_correlation_used"] == 0.0
    assert alternating["n_eff"] == pytest.approx(alternating["dates"])


def test_effective_n_is_undefined_for_a_constant_or_short_series():
    constant = diag.effective_n_station(series([3.0] * 20), SETTINGS).iloc[0]
    short = diag.effective_n_station(series([1.0, 2.0]), SETTINGS).iloc[0]
    assert np.isnan(constant["n_eff"])
    assert np.isnan(short["n_eff"])


def test_effective_n_counts_a_station_day_once_after_collapse():
    frame = series(np.linspace(1.0, 20.0, 20))
    doubled = pd.concat([frame, frame.assign(system_index="twin")], ignore_index=True)
    once = diag.effective_n_station(frame, SETTINGS).iloc[0]
    twice = diag.effective_n_station(doubled, SETTINGS).iloc[0]
    assert twice["dates"] == once["dates"]
    assert twice["n_eff"] == pytest.approx(once["n_eff"])


def test_effective_n_target_sums_stations_and_reports_the_correlation_range():
    stations = pd.concat(
        [
            diag.effective_n_station(series(np.linspace(1.0, 30.0, 30)), SETTINGS),
            diag.effective_n_station(series([1.0, 5.0] * 15).assign(site_no="02"), SETTINGS),
        ],
        ignore_index=True,
    )
    result = diag.effective_n_target(stations)
    core = result[(result["scope"] == "core") & (result["target"] == "turbidity")].iloc[0]
    assert core["stations_with_n_eff"] == 2
    assert core["n_eff_sum"] == pytest.approx(stations["n_eff"].sum())
    assert core["lag1_correlation_min"] < 0 < core["lag1_correlation_max"]
