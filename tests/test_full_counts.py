import numpy as np
import pandas as pd
import pytest

from rivwq.matching import full_counts, gate_rule, primary
from tests.test_matching_table import build, gee_rows

RULE = gate_rule.load_rule()
FULL = primary.load_full_config()
SITES = {
    "A": {
        "site_no": "A",
        "layer": "core",
        "cv_group": "g1",
        "targets": {"turbidity": True, "dissolved_oxygen": True, "fchl": False},
        "est_scenes_matched": 100.0,
    },
    "B": {
        "site_no": "B",
        "layer": "extended_caveat",
        "cv_group": "g2",
        "targets": {"turbidity": True, "dissolved_oxygen": False, "fchl": False},
        "est_scenes_matched": 50.0,
    },
}


def long(site, layer, group, target, dates, approval="approved", scene_prefix="s"):
    stamps = pd.to_datetime(dates, utc=True, format="mixed")
    return pd.DataFrame(
        {
            "site_no": site,
            "site_layer": layer,
            "cv_group": group,
            "target": target,
            "system_index": [f"{scene_prefix}{i}" for i in range(len(stamps))],
            "time_utc": stamps,
            "utc_date": stamps.floor("D"),
            "approval": approval,
            "value": 1.0,
        }
    )


def test_counts_by_station_report_rows_and_distinct_days_and_zero_for_missing():
    gate = pd.concat(
        [
            long(
                "A",
                "core",
                "g1",
                "turbidity",
                ["2020-01-01 10:00", "2020-01-01 10:05", "2020-01-03"],
            ),
            long("A", "core", "g1", "dissolved_oxygen", ["2020-01-01 10:00"]),
        ]
    )
    sealed = long("A", "core", "g1", "turbidity", ["2025-02-01"])
    skeleton = full_counts.station_skeleton(SITES, ["turbidity", "dissolved_oxygen"])
    result = full_counts.counts_by_station(gate, sealed, skeleton).set_index(["site_no", "target"])
    assert result.loc[("A", "turbidity"), "rows_gate"] == 3
    assert result.loc[("A", "turbidity"), "station_days_gate"] == 2
    assert result.loc[("A", "dissolved_oxygen"), "rows_sealed"] == 0
    assert result.loc[("B", "turbidity"), "rows_gate"] == 0
    assert ("B", "dissolved_oxygen") not in result.index


def test_counts_by_year_split_rows_per_calendar_year():
    rows = long("A", "core", "g1", "turbidity", ["2019-12-31", "2020-01-01", "2020-06-01"])
    result = full_counts.counts_by_year(rows).set_index("year")
    assert result["rows"].to_dict() == {2019: 1, 2020: 2}


def test_group_counts_share_and_evaluable_flag():
    parts = [
        long("A", "core", "g1", "turbidity", ["2020-01-01"] * 30),
        long("C", "core", "g3", "turbidity", ["2020-01-01"] * 10),
        long("B", "extended_caveat", "g2", "turbidity", ["2020-01-01"] * 5),
    ]
    result = full_counts.group_counts(pd.concat(parts), RULE).set_index(["site_layer", "cv_group"])
    assert result.loc[("core", "g1"), "evaluable"]
    assert not result.loc[("core", "g3"), "evaluable"]
    assert result.loc[("core", "g1"), "share_of_layer_rows"] == pytest.approx(0.75)
    assert result.loc[("extended_caveat", "g2"), "share_of_layer_rows"] == 1.0


def test_core_bearing_groups_ignores_caveat_and_non_target_sites():
    assert full_counts.core_bearing_groups(SITES, "turbidity") == 1
    assert full_counts.core_bearing_groups(SITES, "dissolved_oxygen") == 1
    assert full_counts.core_bearing_groups(SITES, "fchl") == 0


def test_pooled_counts_report_largest_group():
    parts = [
        long("A", "core", "g1", "turbidity", ["2020-01-01"] * 30),
        long("C", "core", "g3", "turbidity", ["2020-01-01"] * 10),
    ]
    result = full_counts.pooled_counts(pd.concat(parts), RULE)
    row = result.iloc[0]
    assert row["rows"] == 40
    assert row["largest_group"] == "g1"
    assert row["largest_group_share"] == pytest.approx(0.75)
    assert row["evaluable_groups"] == 1


def test_estimated_versus_real_gives_layer_totals_and_ratios():
    gate = long("A", "core", "g1", "turbidity", ["2020-01-01", "2020-01-02"], scene_prefix="a")
    sealed = pd.concat(
        [
            long("A", "core", "g1", "turbidity", ["2025-01-01"], scene_prefix="b"),
            long("A", "core", "g1", "turbidity", ["2026-01-01"], scene_prefix="c"),
        ]
    )
    result = full_counts.estimated_versus_real(SITES, gate, sealed, 2025).set_index("site_no")
    assert result.loc["A", "real_turbidity_rows"] == 3
    assert result.loc["A", "ratio_turbidity_to_estimate"] == pytest.approx(0.03)
    assert result.loc["total_core", "est_scenes_matched"] == 100.0
    assert result.loc["total_core", "real_turbidity_rows"] == 3
    assert result.loc["total_extended_caveat", "est_scenes_matched"] == 50.0
    assert result.loc["A", "real_station_days_any_target"] == 3
    assert result.loc["A", "ratio_days_to_estimate"] == pytest.approx(0.03)
    assert result.loc["total_core", "real_station_days_any_target"] == 3
    assert result.loc["B", "real_turbidity_rows"] == 0


def test_variant_specs_cover_every_factor_once_and_label_the_sensitivity():
    specs = full_counts.variant_specs(RULE, FULL)
    factors = {spec["factor"] for spec in specs}
    assert factors == {"window", "qc_level", "cloud", "roi", "erosion_px", "valid_share"}
    labels = [(spec["factor"], spec["level"]) for spec in specs]
    assert len(labels) == len(set(labels))
    assert ("valid_share", "above_0_sensitivity") in labels
    assert [spec["level"] for spec in specs if spec["factor"] == "cloud"] == [
        "cs50",
        "cs60",
        "cs70",
        "scl",
    ]


def test_variant_counts_change_one_factor_at_a_time():
    gee = gee_rows("0001", ["2025-03-01 10:07", "2025-03-02 10:07"])
    frame = build(gee=gee)["table"]
    site = {
        "site_no": "0001",
        "layer": "core",
        "cv_group": "alpha",
        "targets": {"turbidity": True, "dissolved_oxygen": True},
    }
    rule = {**RULE, "primary": {**RULE["primary"], "cloud_variant": "cs50"}}
    specs = [
        spec
        for spec in full_counts.variant_specs(rule, FULL)
        if spec["factor"] in ("cloud", "valid_share")
    ]
    result = full_counts.variant_count_rows(
        {"standard": frame, "lenient": frame, "strict": frame},
        site,
        specs,
        ["turbidity", "dissolved_oxygen"],
        rule,
    )
    cloud = result[result["factor"] == "cloud"].set_index(["level", "target"])
    assert cloud.loc[("cs50", "turbidity"), "rows_sealed"] == 2
    assert cloud.loc[("scl", "turbidity"), "rows_sealed"] == 0
    assert cloud.loc[("scl", "turbidity"), "available"]
    assert cloud.loc[("cs50", "turbidity"), "rows_gate"] == 0


def test_variant_summary_counts_evaluable_groups_and_largest_share():
    counts = pd.DataFrame(
        {
            "factor": "window",
            "level": "nearest",
            "site_no": ["A", "C"],
            "site_layer": "core",
            "cv_group": ["g1", "g3"],
            "target": "turbidity",
            "rows_gate": [30, 10],
            "rows_sealed": [1, 2],
        }
    )
    row = full_counts.variant_summary(counts, RULE).iloc[0]
    assert row["rows_gate"] == 40
    assert row["rows_sealed"] == 3
    assert row["evaluable_groups"] == 1
    assert row["largest_group_share"] == pytest.approx(0.75)


def test_window_differences_compare_medians_with_nearest_on_shared_rows():
    gee = gee_rows("0001", ["2024-03-01 10:07", "2024-03-02 10:07"])
    from tests.test_matching_table import usgs_frame

    tidy = usgs_frame()
    tidy["datetime_utc"] = tidy["datetime_utc"] - pd.Timedelta(days=366)
    frame = build(gee=gee, tidy=tidy)["table"]
    rule = {**RULE, "primary": {**RULE["primary"], "cloud_variant": "cs50"}}
    result = full_counts.window_differences(
        frame, rule, ["turbidity"], ["nearest", "median_30", "daily_mean"]
    )
    assert set(result["window"]) == {"median_30", "daily_mean"}
    thirty = result[result["window"] == "median_30"].iloc[0]
    assert thirty["pairs"] == 2
    assert thirty["median_abs_difference"] >= 0


def test_approval_scenarios_apply_the_three_registered_filters():
    rows = pd.concat(
        [
            long("01438500", "core", "d", "turbidity", ["2025-02-01"] * 5, "provisional", "p"),
            long("A", "core", "g1", "turbidity", ["2025-02-01"] * 4, "approved", "q"),
            long("A", "core", "g1", "turbidity", ["2025-02-02"] * 2, "provisional", "r"),
        ]
    )
    result = full_counts.approval_scenarios(rows, RULE).set_index("scenario")
    assert result.loc["a_all_labelled", "rows"] == 11
    assert result.loc["b_approved_only", "rows"] == 4
    assert result.loc["c_without_four_sites", "rows"] == 6


def test_provisional_share_of_matched_rows_per_station():
    rows = pd.concat(
        [
            long("A", "core", "g1", "turbidity", ["2025-02-01"] * 3, "provisional", "p"),
            long("A", "core", "g1", "turbidity", ["2025-02-02"] * 1, "approved", "q"),
        ]
    )
    result = full_counts.provisional_matched(rows).iloc[0]
    assert result["provisional_share_rows"] == pytest.approx(0.75)


def test_provisional_share_is_split_by_calendar_year():
    rows = pd.concat(
        [
            long("A", "core", "g1", "turbidity", ["2025-02-01"] * 2, "approved", "p"),
            long("A", "core", "g1", "turbidity", ["2026-02-01"] * 2, "provisional", "q"),
        ]
    )
    result = full_counts.provisional_matched(rows).set_index("year")
    assert result.loc[2025, "provisional_share_rows"] == 0.0
    assert result.loc[2026, "provisional_share_rows"] == 1.0


def test_sealed_counts_reader_never_returns_target_values(tmp_path):
    rows = long("A", "core", "g1", "turbidity", ["2025-02-01"])
    rows["total_count"] = 10
    rows["valid_count"] = 9
    rows["valid_fraction"] = 0.9
    path = tmp_path / "sealed.parquet"
    rows.to_parquet(path, index=False)
    result = full_counts.read_sealed_counts(path)
    assert "value" not in result.columns
    assert "dt_min" not in result.columns


def test_valid_pixel_distribution_has_quantiles_per_station_and_target():
    rows = long("A", "core", "g1", "turbidity", ["2020-01-01"] * 5)
    rows["valid_count"] = [10, 20, 30, 40, 50]
    rows["total_count"] = 100
    rows["valid_fraction"] = rows["valid_count"] / 100
    result = full_counts.valid_pixel_distribution(rows, [0.0, 0.5, 1.0]).iloc[0]
    assert result["valid_count_q00"] == 10
    assert result["valid_count_q50"] == 30
    assert result["valid_count_q100"] == 50
    assert not np.isnan(result["total_count_q50"])
