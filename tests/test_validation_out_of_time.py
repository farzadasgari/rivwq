import copy
import itertools
import math

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import inference, label, metrics
from rivwq.validation import out_of_time as oot
from tests import support_validation as sv

SETTINGS = sv.settings()
AMENDMENTS = sv.amendment_settings()
SCENARIOS = SETTINGS["out_of_time_scenarios"]
MONTHS = [(2025, 1), (2025, 2), (2026, 1)]
FCHL_GROUP = "kansas"
CONFIRMED = AMENDMENTS["agreement_tag"]["confirmed"]
NOT_CONFIRMED = AMENDMENTS["agreement_tag"]["not_confirmed"]
NOT_APPLICABLE = AMENDMENTS["agreement_tag"]["not_applicable"]


def squared(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(
        year=frame[sv.DATE].dt.year,
        month=frame[sv.DATE].dt.month,
        model=frame[sv.FULL] ** 2,
        reference=frame[sv.REFERENCE] ** 2,
    )


def achievable_deltas(frame: pd.DataFrame, keys: list) -> np.ndarray:
    blocks = squared(frame).groupby(keys)[["model", "reference"]].sum().to_numpy()
    values = []
    for draw in itertools.combinations_with_replacement(range(len(blocks)), len(blocks)):
        total = blocks[list(draw)].sum(axis=0)
        values.append(math.log(total[0]) - math.log(total[1]))
    return np.array(values)


def assert_values_within(replicates: np.ndarray, allowed: np.ndarray) -> None:
    distances = np.abs(replicates[:, None] - allowed[None, :]).min(axis=1)
    assert len(np.unique(np.round(replicates, 12))) > 1
    assert distances.max() < 1e-9


def replicates_by_keys(frame: pd.DataFrame, keys: list) -> np.ndarray:
    table = (
        squared(frame)
        .groupby(keys)
        .agg(rows=("model", "size"), sse_model=("model", "sum"), sse_reference=("reference", "sum"))
        .reset_index()
    )
    return inference.block_bootstrap_replicates(table, SETTINGS)


def fchl_frame(seed: int = 0) -> pd.DataFrame:
    return sv.block_frame(FCHL_GROUP, MONTHS, seed, stations=("s1", "s2", "s3", "s4"), rows=3)


def fchl_production(frame: pd.DataFrame) -> np.ndarray:
    return oot.fchl_replicates(frame, SETTINGS, AMENDMENTS)


def fchl_per_station_blocks(frame: pd.DataFrame) -> np.ndarray:
    return replicates_by_keys(frame, [sv.SITE, "year", "month"])


def fchl_row_blocks(frame: pd.DataFrame) -> np.ndarray:
    return replicates_by_keys(frame.reset_index(), ["index"])


def check_fchl_blocks(implementation) -> None:
    frame = fchl_frame()
    assert_values_within(implementation(frame), achievable_deltas(frame, ["year", "month"]))


def two_group_frame() -> pd.DataFrame:
    return pd.concat(
        [
            sv.block_frame("a", MONTHS, 1),
            sv.block_frame("b", MONTHS[:2], 2, rows=8),
            sv.frame_with_deltas({"small": -2.0}, rows={"small": 12}),
        ],
        ignore_index=True,
    )


def two_level_production(frame: pd.DataFrame) -> np.ndarray:
    _, group_deltas = oot.two_level_replicates(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    return group_deltas.mean(axis=1)


def pooled_resampling(frame: pd.DataFrame) -> np.ndarray:
    kept = frame[frame[sv.GROUP] != "small"]
    return replicates_by_keys(kept, [sv.GROUP, "year", "month"])


def pooled_resampling_with_small_groups(frame: pd.DataFrame) -> np.ndarray:
    return replicates_by_keys(frame, [sv.GROUP, "year", "month"])


def group_level_resampling(frame: pd.DataFrame) -> np.ndarray:
    scores = metrics.group_scores(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    return inference.group_bootstrap_replicates(metrics.included(scores)["delta"], SETTINGS)


def check_two_level(implementation) -> None:
    frame = two_group_frame()
    keys = [sv.GROUP, "year", "month"]
    first = achievable_deltas(frame[frame[sv.GROUP] == "a"], keys)
    second = achievable_deltas(frame[frame[sv.GROUP] == "b"], keys)
    allowed = ((first[:, None] + second[None, :]) / 2.0).ravel()
    assert_values_within(implementation(frame), allowed)


def oot_numbers(lower: float, upper: float, gain: float) -> dict:
    return {
        "mean_delta": math.log(1.0 - gain),
        "gain": gain,
        "interval_lower": lower,
        "interval_upper": upper,
        "confidence_level": 0.95,
    }


def tag(label_value: str | None, numbers: dict) -> str | None:
    result = oot.agreement_tag(label_value, numbers, SETTINGS, AMENDMENTS)
    return None if result is None else result["tag"]


def scenario_frames(frame: pd.DataFrame) -> dict:
    return {scenario: frame for scenario in SCENARIOS}


def test_registrations_match_config_and_amendments():
    oot.check_fchl_registration(SETTINGS, AMENDMENTS)
    oot.check_out_of_time_registration(SETTINGS, AMENDMENTS)
    oot.check_tag_registration(AMENDMENTS)


def test_fchl_bootstrap_keeps_year_month_blocks_and_stations_together():
    check_fchl_blocks(fchl_production)
    assert oot.fchl_pooled_bootstrap(fchl_frame(), SETTINGS, AMENDMENTS)["blocks"] == 3


@pytest.mark.parametrize("wrong", [fchl_per_station_blocks, fchl_row_blocks])
def test_wrong_fchl_blocking_is_caught(wrong):
    with pytest.raises(AssertionError):
        check_fchl_blocks(wrong)


def test_fchl_pooled_delta_and_per_station_point_estimates_hand_computed():
    frame = sv.frame_with_deltas({"st1": -0.2, "st2": 0.4})
    frame[sv.SITE] = frame[sv.GROUP]
    frame[sv.GROUP] = FCHL_GROUP
    result = oot.fchl_pooled_bootstrap(frame, SETTINGS, AMENDMENTS)
    expected = math.log((math.exp(-0.2) + math.exp(0.4)) / 2.0)
    assert result["mean_delta"] == pytest.approx(expected)
    assert result["gain"] == pytest.approx(1.0 - math.exp(expected))
    assert result["interval_lower"] == pytest.approx(expected)
    assert result["interval_upper"] == pytest.approx(expected)
    stations = result["per_station"].set_index(sv.SITE)
    assert stations["delta"].to_dict() == pytest.approx({"st1": -0.2, "st2": 0.4})
    assert not any("interval" in column for column in result["per_station"].columns)


def test_fchl_result_has_no_label_and_is_within_river_exploratory():
    for scheme in AMENDMENTS["fchl_block_bootstrap"]["schemes"]:
        result = oot.fchl_scheme_result(fchl_frame(), scheme, SETTINGS, AMENDMENTS)
        assert result["scheme"] == scheme
        assert result["label"] is None
        assert result["reported_as"] == "within_river_exploratory"
        assert result["statistic"] == "pooled_delta_over_all_held_out_rows"
        assert result["included"]


def test_fchl_unknown_scheme_stops():
    with pytest.raises(oot.am.UnsupportedSettingError):
        oot.fchl_scheme_result(fchl_frame(), "random_5_fold", SETTINGS, AMENDMENTS)


def test_fchl_rows_from_two_groups_stop():
    frame = pd.concat([fchl_frame(), sv.block_frame("other", MONTHS, 5)], ignore_index=True)
    with pytest.raises(oot.FchlGroupError):
        oot.fchl_pooled_bootstrap(frame, SETTINGS, AMENDMENTS)


def test_fchl_group_under_min_rows_is_flagged_and_gets_no_interval():
    frame = sv.block_frame(FCHL_GROUP, [(2025, 1)], 0, stations=("s1", "s2"), rows=10)
    result = oot.fchl_pooled_bootstrap(frame, SETTINGS, AMENDMENTS)
    assert result["test_rows"] == 20
    assert result["min_rows"] == 30
    assert not result["included"]
    assert result["flag_below_min_rows"]
    assert np.isnan(result["mean_delta"])
    assert np.isnan(result["interval_lower"])
    assert len(result["per_station"]) == 2


def test_fchl_bootstrap_equals_two_level_bootstrap_with_one_group():
    frame = fchl_frame(seed=7)
    pooled = oot.fchl_pooled_bootstrap(frame, SETTINGS, AMENDMENTS)
    two_level = oot.out_of_time_result(frame, SETTINGS, AMENDMENTS)
    assert np.array_equal(fchl_production(frame), two_level_production(frame))
    for key in ["mean_delta", "gain", "interval_lower", "interval_upper"]:
        assert pooled[key] == pytest.approx(two_level[key], rel=1e-12, abs=1e-15)


def test_two_level_bootstrap_resamples_blocks_inside_each_group_then_averages():
    check_two_level(two_level_production)


@pytest.mark.parametrize(
    "wrong", [pooled_resampling, pooled_resampling_with_small_groups, group_level_resampling]
)
def test_pooled_or_group_level_resampling_is_caught(wrong):
    with pytest.raises(AssertionError):
        check_two_level(wrong)


def test_two_level_bootstrap_is_deterministic_with_the_seed():
    frame = two_group_frame()
    first = oot.two_level_replicates(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)[1]
    second = oot.two_level_replicates(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)[1]
    other = oot.two_level_replicates(
        frame, sv.FULL, sv.REFERENCE, sv.with_seed(SETTINGS, 1), AMENDMENTS
    )[1]
    assert first.shape == (2000, 2)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_fchl_bootstrap_is_deterministic_with_the_seed():
    frame = fchl_frame()
    first = oot.fchl_replicates(frame, SETTINGS, AMENDMENTS)
    other = oot.fchl_replicates(frame, sv.with_seed(SETTINGS, 1), AMENDMENTS)
    assert np.array_equal(first, oot.fchl_replicates(frame, SETTINGS, AMENDMENTS))
    assert not np.array_equal(first, other)


def test_out_of_time_result_hand_computed_with_small_group_excluded_and_flagged():
    frame = sv.frame_with_deltas({"a": -0.2, "b": 0.4, "small": -3.0}, rows={"small": 20})
    result = oot.out_of_time_result(frame, SETTINGS, AMENDMENTS)
    assert result["mean_delta"] == pytest.approx(0.1)
    assert result["gain"] == pytest.approx(1.0 - math.exp(0.1))
    assert result["interval_lower"] == pytest.approx(0.1)
    assert result["interval_upper"] == pytest.approx(0.1)
    assert result["included_groups"] == ["a", "b"]
    assert result["excluded_groups"] == ["small"]
    flags = result["group_scores"].set_index(sv.GROUP)["flag_below_min_rows"]
    assert flags.to_dict() == {"a": False, "b": False, "small": True}
    pooled = math.log((40 * math.exp(-0.2) + 40 * math.exp(0.4) + 20 * math.exp(-3.0)) / 100)
    assert result["pooled_delta_secondary"] == pytest.approx(pooled)
    assert "pooled_delta_interval" not in result


def test_out_of_time_interval_is_the_percentile_of_averaged_group_replicates():
    frame = two_group_frame()
    result = oot.out_of_time_result(frame, SETTINGS, AMENDMENTS)
    lower, upper = inference.percentile_interval(two_level_production(frame), 0.95)
    assert (result["interval_lower"], result["interval_upper"]) == (lower, upper)


def test_out_of_time_without_included_groups_gives_no_numbers():
    frame = sv.frame_with_deltas({"a": -0.2}, rows={"a": 10})
    result = oot.out_of_time_result(frame, SETTINGS, AMENDMENTS)
    assert result["included_groups"] == []
    assert result["excluded_groups"] == ["a"]
    assert np.isnan(result["mean_delta"])
    assert np.isnan(result["interval_upper"])
    assert result["pooled_delta_secondary"] == pytest.approx(-0.2)


def test_results_are_reported_per_scenario_in_config_order():
    frame = sv.frame_with_deltas({"a": -0.2, "b": 0.4})
    results = oot.out_of_time_by_scenario(scenario_frames(frame), "turbidity", SETTINGS, AMENDMENTS)
    assert list(results) == SCENARIOS
    assert all(
        result["statistic"] == "mean_of_included_group_deltas" for result in results.values()
    )


def test_missing_scenario_stops():
    frames = scenario_frames(sv.frame_with_deltas({"a": -0.2}))
    del frames[SCENARIOS[-1]]
    with pytest.raises(oot.ScenarioError):
        oot.out_of_time_by_scenario(frames, "turbidity", SETTINGS, AMENDMENTS)


def test_fchl_out_of_time_uses_the_pooled_block_bootstrap_per_scenario():
    results = oot.out_of_time_by_scenario(
        scenario_frames(fchl_frame()), label.FCHL, SETTINGS, AMENDMENTS
    )
    assert list(results) == SCENARIOS
    for result in results.values():
        assert result["statistic"] == "pooled_delta_over_all_held_out_rows"
        assert result["label"] is None
        assert result["included"]


@pytest.mark.parametrize(
    ("label_value", "numbers", "expected"),
    [
        (label.CLEAR_GAIN, oot_numbers(-0.3, -0.1, 0.2), CONFIRMED),
        (label.CLEAR_GAIN, oot_numbers(-0.3, -0.1, 0.05), CONFIRMED),
        (label.CLEAR_GAIN, oot_numbers(-0.3, -0.01, 0.04), NOT_CONFIRMED),
        (label.CLEAR_GAIN, oot_numbers(-0.3, 0.1, 0.1), NOT_CONFIRMED),
        (label.CLEAR_GAIN, oot_numbers(-0.3, 0.0, 0.1), NOT_CONFIRMED),
        (label.CLEAR_GAIN, oot_numbers(0.1, 0.3, -0.2), NOT_CONFIRMED),
        (label.NO_GAIN, oot_numbers(-0.1, 0.1, 0.0), CONFIRMED),
        (label.NO_GAIN, oot_numbers(-0.1, 0.0, 0.05), CONFIRMED),
        (label.NO_GAIN, oot_numbers(0.1, 0.3, -0.2), CONFIRMED),
        (label.NO_GAIN, oot_numbers(-0.3, -0.1, 0.2), NOT_CONFIRMED),
        (label.UNCLEAR, oot_numbers(-0.3, -0.1, 0.2), NOT_APPLICABLE),
        (label.UNCLEAR, oot_numbers(-0.1, 0.1, 0.0), NOT_APPLICABLE),
        (label.UNCLEAR, oot_numbers(0.1, 0.3, -0.2), NOT_APPLICABLE),
    ],
)
def test_agreement_tag_for_every_label_and_interval_case(label_value, numbers, expected):
    assert tag(label_value, numbers) == expected


def test_agreement_tag_shows_the_numbers_and_keeps_f9():
    numbers = oot_numbers(-0.3, -0.1, 0.2)
    result = oot.agreement_tag(label.CLEAR_GAIN, numbers, SETTINGS, AMENDMENTS)
    assert result["numbers"] == numbers
    assert result["label"] == label.CLEAR_GAIN
    assert result["disagreements"] == "reported_not_resolved"


def test_no_tag_without_a_label():
    assert oot.agreement_tag(None, oot_numbers(-0.3, -0.1, 0.2), SETTINGS, AMENDMENTS) is None


def test_tag_without_out_of_time_numbers_stops_unless_unclear():
    missing = oot_numbers(np.nan, np.nan, np.nan)
    with pytest.raises(oot.MissingOutOfTimeEvidenceError):
        tag(label.CLEAR_GAIN, missing)
    with pytest.raises(oot.MissingOutOfTimeEvidenceError):
        tag(label.NO_GAIN, missing)
    assert tag(label.UNCLEAR, missing) == NOT_APPLICABLE


def test_tag_never_changes_the_label():
    primary = sv.frame_with_deltas(sv.named_deltas([-0.3, -0.2, -0.25, -0.15, -0.2, -0.22]))
    output = label.gate_b_label("turbidity", primary, primary, SETTINGS, AMENDMENTS)
    before = copy.deepcopy(output)
    contradicting = sv.frame_with_deltas({"a": 0.3, "b": 0.4})
    results = oot.out_of_time_by_scenario(
        scenario_frames(contradicting), "turbidity", SETTINGS, AMENDMENTS
    )
    tagged = oot.label_with_out_of_time_tags(output, results, SETTINGS, AMENDMENTS)
    assert output["label"] == before["label"] == tagged["label"] == label.CLEAR_GAIN
    assert output["out_of_time_confirmation"] == before["out_of_time_confirmation"]
    scenarios = tagged["out_of_time_confirmation"]["scenarios"]
    assert list(scenarios) == SCENARIOS
    assert all(entry["agreement"]["tag"] == NOT_CONFIRMED for entry in scenarios.values())
    assert tagged["out_of_time_confirmation"]["disagreements"] == "reported_not_resolved"
    assert tagged["sensitivity"] == output["sensitivity"]
    assert tagged["learner_dependent_flag"] == output["learner_dependent_flag"]


def test_fchl_label_output_gets_null_tags_with_numbers():
    frame = fchl_frame()
    output = label.gate_b_label(label.FCHL, frame, frame, SETTINGS, AMENDMENTS)
    results = oot.out_of_time_by_scenario(scenario_frames(frame), label.FCHL, SETTINGS, AMENDMENTS)
    tagged = oot.label_with_out_of_time_tags(output, results, SETTINGS, AMENDMENTS)
    assert tagged["label"] is None
    for entry in tagged["out_of_time_confirmation"]["scenarios"].values():
        assert entry["agreement"] is None
        assert not np.isnan(entry["result"]["mean_delta"])
