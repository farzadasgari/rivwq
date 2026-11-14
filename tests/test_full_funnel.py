import numpy as np
import pandas as pd
import pytest

from rivwq.matching import full_funnel, gate_rule, primary
from tests.test_matching_table import CONFIG, QC, SITE, gee_rows, usgs_frame

RULE = gate_rule.load_rule()
FULL = primary.load_full_config()
PRIMARY = {**RULE["primary"], "cloud_variant": "cs50"}
VALID = PRIMARY["valid_fraction"]
SITE_INFO = {**SITE, "site_no": "0001"}


def scene_frame(rows):
    return pd.DataFrame(
        rows, columns=["total_count", "valid_count", "valid_fraction", "has_cloud_score"]
    )


def test_scene_status_gives_one_exclusive_reason_per_scene():
    frame = scene_frame(
        [
            (100, 80, 0.8, True),
            (100, 50, 0.5, True),
            (100, 49, 0.49, True),
            (100, 0, 0.0, True),
            (100, 0, 0.0, False),
            (0, 0, np.nan, True),
            (np.nan, np.nan, np.nan, np.nan),
        ]
    )
    status = full_funnel.scene_status(frame, VALID).tolist()
    assert status == [
        "valid",
        "valid",
        "below_minimum_valid_share",
        "no_valid_pixels",
        "no_cloud_score",
        "no_water_pixels",
        "no_primary_roi_row",
    ]


def test_headline_scenes_take_the_primary_roi_row_and_keep_every_scene():
    gee = gee_rows("0001", ["2025-03-01 10:07", "2025-03-02 10:07"])
    gee["has_cloud_score"] = True
    scenes = full_funnel.headline_scenes(gee, PRIMARY, VALID)
    assert len(scenes) == 2
    assert scenes["scene_status"].tolist() == ["valid", "valid"]
    scl = full_funnel.headline_scenes(gee, {**PRIMARY, "cloud_variant": "scl"}, VALID)
    assert scl["scene_status"].tolist() == ["no_valid_pixels", "no_valid_pixels"]


def build_funnel(tidy):
    gee = gee_rows(
        "0001", ["2025-03-01 10:07", "2025-03-02 10:07", "2025-03-20 10:07", "2024-03-01 10:07"]
    )
    gee["has_cloud_score"] = True
    gee.loc[gee["system_index"] == "scene3", ["valid_count", "valid_fraction"]] = [10, 0.1]
    scenes = full_funnel.headline_scenes(gee, PRIMARY, VALID)
    times = scenes["time_utc"]
    code = CONFIG["parameters"]["turbidity"]
    qc_none = full_funnel.with_no_qc_level(QC)
    pre = full_funnel.nearest_matches(tidy, CONFIG, qc_none, full_funnel.NO_QC, code, times)
    post = full_funnel.nearest_matches(tidy, CONFIG, QC, "standard", code, times)
    reasons = full_funnel.reading_reasons(tidy, QC, "standard", code)
    summary, detail = full_funnel.target_funnel(
        scenes, pre, post, reasons, SITE_INFO, "turbidity", CONFIG, RULE
    )
    return scenes, pd.DataFrame(summary).set_index("period"), pd.DataFrame(detail)


def test_funnel_counts_each_stage_and_splits_periods():
    tidy = usgs_frame()
    _, summary, _ = build_funnel(tidy)
    sealed = summary.loc["sealed"]
    assert sealed["scenes_extraction"] == 3
    assert sealed["scenes_valid"] == 3
    assert sealed["scenes_with_reading"] == 2
    assert sealed["scenes_valid_target"] == 2
    gate = summary.loc["gate"]
    assert gate["scenes_extraction"] == 1
    assert gate["scenes_valid"] == 0


def test_a_qc_excluded_reading_is_lost_at_the_qc_step_with_its_rule():
    tidy = usgs_frame()
    hit = (tidy["parameter_code"] == "63680") & (
        tidy["datetime_utc"] == pd.Timestamp("2025-03-01 10:00", tz="UTC")
    )
    tidy.loc[hit, "qualifiers"] = "ICE"
    _, summary, detail = build_funnel(tidy)
    sealed = summary.loc["sealed"]
    assert sealed["scenes_with_reading"] == 2
    assert sealed["scenes_valid_target"] == 1
    qc = detail[(detail["step"] == "qc") & (detail["period"] == "sealed")]
    assert qc["reason"].tolist() == ["unreliable_qualifier"]
    assert qc["scenes"].tolist() == [1]


def test_scene_without_any_reading_is_lost_at_the_reading_step():
    _, _, detail = build_funnel(usgs_frame())
    reading = detail[(detail["step"] == "reading_in_window") & (detail["period"] == "sealed")]
    assert reading["scenes"].tolist() == [1]


def test_funnel_stages_never_increase():
    _, summary, _ = build_funnel(usgs_frame())
    for _, row in summary.iterrows():
        assert row["scenes_extraction"] >= row["scenes_valid"] >= row["scenes_with_reading"]
        assert row["scenes_with_reading"] >= row["scenes_valid_target"]


def test_scene_mask_reasons_list_losses_only():
    scenes = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(["2024-01-01", "2024-01-02", "2025-02-01"], utc=True),
            "scene_status": ["valid", "no_valid_pixels", "below_minimum_valid_share"],
        }
    )
    rows = pd.DataFrame(
        full_funnel.scene_mask_reasons(scenes, {**SITE_INFO, "layer": "core"}, RULE)
    )
    assert sorted(zip(rows["period"], rows["reason"], rows["scenes"], strict=True)) == [
        ("gate", "no_valid_pixels", 1),
        ("sealed", "below_minimum_valid_share", 1),
    ]


def band_frame(values, valid_count=10):
    settings = FULL["reflectance_flag"]
    data = {column: [0.0] * len(values) for column in full_funnel.reflectance_columns(settings)}
    frame = pd.DataFrame(data)
    for index, (column, value) in enumerate(values):
        if column:
            frame.loc[index, column] = value
    frame["valid_count"] = valid_count
    frame["site_no"] = "0001"
    frame["system_index"] = [f"s{i}" for i in range(len(values))]
    return frame


def test_reflectance_flag_uses_the_registered_threshold_bands_and_reducers():
    settings = FULL["reflectance_flag"]
    frame = band_frame(
        [("B2_median", 10000.0), ("B2_median", 10000.1), ("B8A_mean", 12000.0), ("B2_std", 99999.0)]
    )
    frame["B2_std"] = [0, 0, 0, 99999.0]
    flag = full_funnel.reflectance_flag(frame, settings).tolist()
    assert flag == [False, True, True, False]


def test_rows_without_valid_pixels_are_never_flagged():
    settings = FULL["reflectance_flag"]
    frame = band_frame([("B2_median", 50000.0)], valid_count=0)
    assert not full_funnel.reflectance_flag(frame, settings).any()


def test_flag_counts_are_per_band_and_reducer_and_separate_the_primary_rows():
    settings = FULL["reflectance_flag"]
    frame = band_frame([("B2_median", 12000.0), ("B2_median", 13000.0), ("B3_mean", 1.0)])
    primary_mask = pd.Series([True, False, True])
    counts = full_funnel.reflectance_flag_counts(frame, settings, primary_mask)
    row = counts[(counts["band"] == "B2") & (counts["reducer"] == "median")].iloc[0]
    assert row["rows_flagged"] == 2
    assert row["primary_rows_flagged"] == 1
    assert row["rows_with_valid_pixels"] == 3
    other = counts[(counts["band"] == "B3") & (counts["reducer"] == "mean")].iloc[0]
    assert other["rows_flagged"] == 0
    assert len(counts) == len(settings["bands"]) * len(settings["reducers"])


def test_flag_outputs_contain_no_band_values_or_target_values():
    settings = FULL["reflectance_flag"]
    frame = band_frame([("B2_median", 12000.0)])
    counts = full_funnel.reflectance_flag_counts(frame, settings, pd.Series([True]))
    assert not any(
        column.startswith("B") and column.endswith(("mean", "median")) for column in counts.columns
    )
    rows = pd.DataFrame(
        {
            "site_no": "0001",
            "site_layer": "core",
            "cv_group": "alpha",
            "target": "turbidity",
            "system_index": ["s0", "s1", "s2"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    result = full_funnel.flagged_n(rows, {"s0"}, "gate")
    assert "value" not in result.columns
    assert result.iloc[0]["rows_flagged"] == 1
    assert result.iloc[0]["rows_without_flagged"] == 2
    assert result.iloc[0]["rows_total"] == 3


def test_flagged_scene_ids_use_only_primary_rows():
    settings = FULL["reflectance_flag"]
    frame = band_frame([("B2_median", 12000.0), ("B2_median", 12000.0)])
    ids = full_funnel.flagged_scene_ids(frame, settings, pd.Series([True, False]))
    assert ids == {"s0"}


def test_scene_months_report_covered_and_missing_months():
    scenes = pd.DataFrame(
        {
            "system_index": ["a", "b", "c", "d"],
            "time_utc": pd.to_datetime(
                ["2018-01-02", "2018-07-01", "2018-07-15", "2019-03-03"], utc=True
            ),
        }
    )
    result = full_funnel.scene_months(scenes).set_index("year")
    assert result.loc[2018, "scenes"] == 3
    assert result.loc[2018, "months_covered"] == 2
    assert result.loc[2018, "months_list"] == "1|7"
    assert result.loc[2018, "months_without_scenes"] == "2|3|4|5|6|8|9|10|11|12"
    assert result.loc[2019, "months_covered"] == 1


def test_no_qc_level_keeps_everything_and_other_levels_are_untouched():
    changed = full_funnel.with_no_qc_level(QC)
    assert changed["levels"][full_funnel.NO_QC] == []
    assert "standard" in changed["levels"]
    assert full_funnel.NO_QC not in QC["levels"]


@pytest.mark.parametrize("target_period", ["gate", "sealed"])
def test_period_masks_partition_the_scenes(target_period):
    scenes = pd.DataFrame(
        {"time_utc": pd.to_datetime(["2024-12-31 23:59", "2025-01-01 00:00"], utc=True)}
    )
    masks = full_funnel.period_masks(scenes, RULE)
    assert (masks["gate"] ^ masks["sealed"]).all()
    assert masks[target_period].sum() == 1
