import copy
import math

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import metrics
from tests import support_validation as sv

SETTINGS = sv.settings()
AMENDMENTS = sv.amendment_settings()


def scores(frame: pd.DataFrame, model: str = sv.FULL, reference: str = sv.REFERENCE):
    return metrics.group_scores(frame, model, reference, SETTINGS, AMENDMENTS)


def macro_vs_pooled_frame() -> pd.DataFrame:
    small_error = sv.frame_with_deltas({"a": 0.0})
    small_error[sv.FULL] = 0.5
    large_error = sv.frame_with_deltas({"b": 0.0}, rows={"b": 400})
    large_error[sv.REFERENCE] = 2.0
    large_error[sv.FULL] = 2.0
    return pd.concat([small_error, large_error], ignore_index=True)


def macro_by_group(frame: pd.DataFrame) -> float:
    return metrics.skill_summary(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)["macro_skill"]


def macro_by_pooling(frame: pd.DataFrame) -> float:
    return metrics.pooled_skill(frame, sv.FULL, sv.REFERENCE)


def check_headline_is_macro(implementation) -> None:
    assert implementation(macro_vs_pooled_frame()) == pytest.approx(0.375)


def small_group_frame() -> pd.DataFrame:
    return sv.frame_with_deltas({"a": -0.2, "b": -0.4, "small": 1.0}, rows={"small": 20})


def macro_over_included(frame: pd.DataFrame) -> float:
    return metrics.macro_skill(scores(frame))


def macro_over_all(frame: pd.DataFrame) -> float:
    return float(scores(frame)["skill"].mean())


def check_small_groups_left_out(implementation) -> None:
    expected = 1.0 - (math.exp(-0.2) + math.exp(-0.4)) / 2.0
    assert implementation(small_group_frame()) == pytest.approx(expected)


def test_perfect_predictor_has_skill_one_and_minus_infinite_delta():
    frame = sv.frame_with_deltas({"a": 0.0, "b": 0.0})
    frame[sv.FULL] = frame[sv.OBSERVED]
    table = scores(frame)
    assert table["skill"].tolist() == [1.0, 1.0]
    assert np.isneginf(table["delta"]).all()
    assert macro_by_group(frame) == 1.0
    assert metrics.pooled_skill(frame, sv.FULL, sv.REFERENCE) == 1.0


def test_predictor_equal_to_reference_has_skill_exactly_zero():
    frame = sv.frame_with_deltas({"a": 0.0, "b": 0.0})
    frame[sv.FULL] = frame[sv.REFERENCE]
    table = scores(frame)
    assert table["skill"].tolist() == [0.0, 0.0]
    assert table["delta"].tolist() == [0.0, 0.0]
    summary = metrics.skill_summary(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    assert summary["macro_skill"] == 0.0
    assert summary["wins"] == 0


def test_hand_computed_group_skill_and_delta():
    frame = sv.frame_with_deltas({"a": 0.0})
    frame[sv.FULL] = 0.5
    row = scores(frame).iloc[0]
    assert row["mse_reference"] == 1.0
    assert row["mse_model"] == 0.25
    assert row["skill"] == 0.75
    assert row["delta"] == pytest.approx(math.log(0.25))


def test_headline_is_macro_average_not_pooled():
    frame = macro_vs_pooled_frame()
    assert macro_by_pooling(frame) == pytest.approx(1.0 - 1610.0 / 1640.0)
    check_headline_is_macro(macro_by_group)


def test_pooled_score_posing_as_headline_is_caught():
    with pytest.raises(AssertionError):
        check_headline_is_macro(macro_by_pooling)


def test_summary_reports_pooled_score_as_secondary():
    summary = metrics.skill_summary(
        macro_vs_pooled_frame(), sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS
    )
    assert summary["macro_skill"] == pytest.approx(0.375)
    assert summary["pooled_skill_secondary"] == pytest.approx(1.0 - 1610.0 / 1640.0)


def test_min_rows_comes_from_the_frozen_config():
    assert (
        metrics.min_rows(SETTINGS, AMENDMENTS) == SETTINGS["metrics"]["min_rows_for_macro_average"]
    )


def test_group_under_min_rows_is_excluded_shown_and_flagged():
    frame = small_group_frame()
    table = scores(frame).set_index(sv.GROUP)
    assert table.loc["small", "test_rows"] == 20
    assert not table.loc["small", "included"]
    assert table.loc["small", "flag_below_min_rows"]
    assert table.loc["a", "included"] and table.loc["b", "included"]
    summary = metrics.skill_summary(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    assert summary["excluded_groups"] == ["small"]
    assert summary["included_groups"] == ["a", "b"]
    assert "small" in summary["group_scores"][sv.GROUP].tolist()
    assert summary["test_rows"] == 100
    check_small_groups_left_out(macro_over_included)


def test_group_at_exactly_min_rows_is_included():
    frame = sv.frame_with_deltas({"a": -0.1, "edge": -0.1}, rows={"edge": 30})
    assert scores(frame).set_index(sv.GROUP).loc["edge", "included"]


def test_macro_including_small_groups_is_caught():
    with pytest.raises(AssertionError):
        check_small_groups_left_out(macro_over_all)


def test_median_group_skill_uses_included_groups():
    frame = sv.frame_with_deltas({"a": -0.1, "b": -0.2, "c": -0.3, "small": 2.0}, rows={"small": 5})
    summary = metrics.skill_summary(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    assert summary["median_group_skill"] == pytest.approx(1.0 - math.exp(-0.2))


def test_worst_group_is_never_dropped_and_flagged_when_small():
    summary = metrics.skill_summary(
        small_group_frame(), sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS
    )
    worst = summary["worst_group"]
    assert worst["group"] == "small"
    assert worst["skill"] == pytest.approx(1.0 - math.e)
    assert not worst["included"]
    assert worst["flag_below_min_rows"]


def test_worst_group_among_included_groups_is_reported():
    frame = sv.frame_with_deltas({"a": -0.2, "b": 0.4, "c": -0.1})
    worst = metrics.skill_summary(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)["worst_group"]
    assert worst["group"] == "b"
    assert worst["included"]
    assert not worst["flag_below_min_rows"]


def test_wins_hand_computed_with_included_denominator():
    frame = sv.frame_with_deltas(
        {"a": -0.1, "b": 0.2, "c": -0.3, "small": -0.5}, rows={"small": 20}
    )
    result = metrics.wins(scores(frame), AMENDMENTS)
    assert result == {"wins": 2, "wins_denominator": 3, "wins_denominator_basis": "included_groups"}


def test_skill_against_r_and_against_s():
    frame = sv.frame_with_deltas({"a": 0.0, "b": 0.0})
    frame[sv.FULL] = 0.5
    both = metrics.skill_versus_references(frame, sv.FULL, SETTINGS, AMENDMENTS)
    assert list(both) == ["R", "S"]
    assert both["R"]["macro_skill"] == pytest.approx(0.75)
    assert both["S"]["macro_skill"] == pytest.approx(1.0 - 0.25 / 4.0)


def test_unpaired_rows_stop_the_run():
    frame = sv.frame_with_deltas({"a": 0.0})
    frame.loc[3, sv.FULL] = np.nan
    with pytest.raises(metrics.PairingError):
        scores(frame)


def test_log10_hand_computed():
    assert metrics.to_model_scale([1.0, 10.0, 100.0], "turbidity", SETTINGS).tolist() == [
        0.0,
        1.0,
        2.0,
    ]


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_log10_guard_stops_on_value_at_or_below_zero(bad):
    with pytest.raises(metrics.NonPositiveTargetError):
        metrics.to_model_scale([5.0, bad, 7.0], "turbidity", SETTINGS)


def test_raw_scale_targets_are_not_transformed():
    values = [0.0, -0.5, 8.0]
    assert metrics.to_model_scale(values, "dissolved_oxygen", SETTINGS).tolist() == values


def test_raw_scale_turbidity_metrics_hand_computed():
    result = metrics.raw_scale_metrics([1.0, 10.0, 100.0], [0.0, 1.0, 1.0], SETTINGS)
    assert result["rmse"] == pytest.approx(math.sqrt(8100.0 / 3.0))
    assert result["mae"] == pytest.approx(30.0)
    assert result["bias"] == pytest.approx(-30.0)
    assert result["nse"] == pytest.approx(1.0 - 8100.0 / 5994.0)
    assert list(result)[:4] == SETTINGS["metrics"]["raw_scale"]["metrics"]


def test_raw_scale_output_states_mean_biased_low_without_correction():
    result = metrics.raw_scale_metrics([0.1, 10.0], [0.0, 0.0], SETTINGS)
    assert result["mean_biased_low"] is True
    assert result["correction_applied"] is False
    assert result["back_transform"] == "ten_to_the_power_of_prediction"
    assert result["bias_definition"] == "mean(predicted - observed)"
    assert result["bias"] == pytest.approx(1.0 - 5.05)


def test_raw_scale_metrics_apply_the_log10_guard_to_observed_values():
    with pytest.raises(metrics.NonPositiveTargetError):
        metrics.raw_scale_metrics([0.0, 10.0], [0.0, 1.0], SETTINGS)


def test_decile_edges_from_pooled_observed_rows():
    edges = metrics.decile_edges(np.arange(0.0, 101.0), SETTINGS)
    assert len(edges) == SETTINGS["metrics"]["regimes"]["quantile_bins"] + 1
    assert edges.tolist() == pytest.approx([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])


def test_bins_assign_edges_upward_and_keep_extremes_inside():
    edges = metrics.decile_edges(np.arange(0.0, 101.0), SETTINGS)
    assert metrics.assign_bins([0.0, 9.99, 10.0, 95.0, 100.0], edges).tolist() == [0, 0, 1, 9, 9]
    assert set(metrics.assign_bins(np.arange(0.0, 101.0), edges)) == set(range(10))


def test_bias_is_negative_when_prediction_is_below_observation():
    result = metrics.raw_scale_metrics([10.0, 100.0], [0.0, 1.0], SETTINGS, AMENDMENTS)
    assert result["bias"] == pytest.approx(((1.0 - 10.0) + (10.0 - 100.0)) / 2.0)
    assert result["bias"] < 0
    assert result["bias_negative_means"] == "under_prediction"


def test_bias_definition_comes_from_the_amendments_and_is_stated_for_the_caption():
    result = metrics.raw_scale_metrics([1.0, 10.0], [0.0, 1.0], SETTINGS, AMENDMENTS)
    assert result["bias_definition"] == AMENDMENTS["raw_scale_bias"]["definition"]
    assert result["caption_states_bias_definition"] is True
    assert not any("pbias" in key.lower() for key in result)


def test_a_metric_called_pbias_stops_the_run():
    changed = copy.deepcopy(SETTINGS)
    changed["metrics"]["raw_scale"]["metrics"] = ["rmse", "pbias"]
    with pytest.raises(metrics.am.UnsupportedSettingError):
        metrics.raw_scale_metrics([1.0, 10.0], [0.0, 1.0], changed, AMENDMENTS)


def test_changed_bias_definition_stops_the_run():
    changed = copy.deepcopy(AMENDMENTS)
    changed["raw_scale_bias"]["definition"] = "mean(observed - predicted)"
    with pytest.raises(metrics.am.UnsupportedSettingError):
        metrics.raw_scale_metrics([1.0, 10.0], [0.0, 1.0], SETTINGS, changed)
