import numpy as np
import pytest

from rivwq.validation import inference, label
from tests import support_validation as sv

SETTINGS = sv.settings()
AMENDMENTS = sv.amendment_settings()
THRESHOLD = SETTINGS["label"]["gain_threshold"]
CLEAR_DELTAS = [-0.3, -0.2, -0.25, -0.15, -0.2, -0.22]
NO_GAIN_DELTAS = [0.05, -0.05, 0.02, -0.03, 0.01, 0.0]
WORSE_DELTAS = [0.2, 0.15, 0.25, 0.1, 0.3, 0.2]
UNCLEAR_DELTAS = [-0.6, 0.3, -0.5, 0.2, -0.4, 0.1]
BETWEEN_THRESHOLDS_DELTAS = [-0.06, -0.08, -0.07, -0.07, -0.065, -0.075]


def frame(values: list[float]):
    return sv.frame_with_deltas(sv.named_deltas(values))


def summary(values: list[float]) -> dict:
    return inference.primary_comparison(frame(values), SETTINGS, AMENDMENTS)


def gate_b(primary: list[float], robustness: list[float] | None = None, **options) -> dict:
    return label.gate_b_label(
        options.pop("target", "turbidity"),
        frame(primary),
        frame(robustness or primary),
        SETTINGS,
        AMENDMENTS,
        **options,
    )


def passing_summary() -> dict:
    return {
        "mean_delta": -0.2,
        "gain": 0.2,
        "interval_lower": -0.3,
        "interval_upper": -0.1,
        "wins": 5,
        "wins_denominator": 6,
        "jackknife_max": -0.15,
    }


def registered_rule(summary_values: dict) -> str:
    return label.assign_label(summary_values, THRESHOLD, SETTINGS, AMENDMENTS)


def rule_with_wins_at_least_half(summary_values: dict) -> str:
    relaxed = dict(summary_values, wins=summary_values["wins"] + 1)
    return label.assign_label(relaxed, THRESHOLD, SETTINGS, AMENDMENTS)


def check_label_rule(implementation) -> None:
    assert implementation(passing_summary()) == label.CLEAR_GAIN
    assert implementation(dict(passing_summary(), wins=3)) == label.UNCLEAR
    assert implementation(dict(passing_summary(), interval_upper=0.0)) == label.UNCLEAR
    assert implementation(dict(passing_summary(), gain=THRESHOLD)) == label.CLEAR_GAIN
    assert implementation(dict(passing_summary(), jackknife_max=0.0)) == label.UNCLEAR


def test_label_registration_matches_the_config():
    label.check_label_registration(SETTINGS, AMENDMENTS)


def test_clear_gain_case():
    result = gate_b(CLEAR_DELTAS)
    assert result["label"] == label.CLEAR_GAIN
    assert result["evidence"]["interval_upper"] < 0
    assert result["evidence"]["gain"] >= THRESHOLD
    assert result["claim_wording"] == SETTINGS["reporting"]["claim_wording"]
    assert result["claim_wording"] == "beyond in-situ hydraulics, seasonality and water temperature"
    assert result["learner"] == "random_forest"
    assert result["learner_dependent_flag"] is None


def test_no_gain_case_interval_includes_zero_and_small_gain():
    result = gate_b(NO_GAIN_DELTAS)
    assert result["evidence"]["interval_lower"] <= 0 <= result["evidence"]["interval_upper"]
    assert result["evidence"]["gain"] < THRESHOLD
    assert result["label"] == label.NO_GAIN


def test_no_gain_case_full_worse():
    result = gate_b(WORSE_DELTAS)
    assert result["evidence"]["full_worse"]
    assert result["evidence"]["interval_lower"] > 0
    assert result["label"] == label.NO_GAIN


def test_unclear_case_interval_includes_zero_but_gain_large():
    result = gate_b(UNCLEAR_DELTAS)
    assert result["evidence"]["interval_lower"] <= 0 <= result["evidence"]["interval_upper"]
    assert result["evidence"]["gain"] >= THRESHOLD
    assert result["label"] == label.UNCLEAR


@pytest.mark.parametrize(
    "change",
    [
        {"interval_upper": 0.0},
        {"gain": 0.049},
        {"wins": 3},
        {"jackknife_max": 0.0},
        {"jackknife_max": 0.01},
    ],
)
def test_each_failed_clear_gain_condition_gives_unclear(change):
    assert registered_rule(dict(passing_summary(), **change)) == label.UNCLEAR


def test_gain_exactly_at_threshold_is_clear_gain():
    assert registered_rule(dict(passing_summary(), gain=THRESHOLD)) == label.CLEAR_GAIN


def test_label_rule_boundaries():
    check_label_rule(registered_rule)


def test_wins_at_half_counted_as_more_than_half_is_caught():
    with pytest.raises(AssertionError):
        check_label_rule(rule_with_wins_at_least_half)


def test_full_worse_reading_matches_interval_reading_in_every_synthetic_case():
    rng = np.random.default_rng(0)
    cases = [CLEAR_DELTAS, NO_GAIN_DELTAS, WORSE_DELTAS, UNCLEAR_DELTAS, BETWEEN_THRESHOLDS_DELTAS]
    cases += [list(rng.normal(rng.uniform(-0.3, 0.3), 0.2, 8)) for _ in range(150)]
    labels_seen = set()
    for values in cases:
        result = summary(values)
        by_mean = label.rule_label(result, THRESHOLD, SETTINGS, result["mean_delta"] > 0)
        by_interval = label.rule_label(result, THRESHOLD, SETTINGS, result["interval_lower"] > 0)
        assert by_mean == by_interval == registered_rule(result)
        labels_seen.add(by_mean)
    assert labels_seen == {label.CLEAR_GAIN, label.NO_GAIN, label.UNCLEAR}


def test_learner_dependent_flag_when_robustness_learner_differs():
    result = gate_b(CLEAR_DELTAS, robustness=WORSE_DELTAS)
    assert result["label"] == label.CLEAR_GAIN
    assert result["robustness"]["learner"] == "hist_gradient_boosting"
    assert result["robustness"]["label"] == label.NO_GAIN
    assert result["learner_dependent_flag"] == "learner-dependent"


def test_robustness_learner_never_changes_the_label():
    alone = gate_b(NO_GAIN_DELTAS)
    with_clear_robustness = gate_b(NO_GAIN_DELTAS, robustness=CLEAR_DELTAS)
    assert alone["label"] == with_clear_robustness["label"] == label.NO_GAIN
    assert with_clear_robustness["learner_dependent_flag"] == "learner-dependent"


def test_fchl_gets_no_label_and_is_reported_within_river_exploratory():
    result = gate_b(CLEAR_DELTAS, target="fchl")
    assert result["label"] is None
    assert result["reported_as"] == "within_river_exploratory"
    assert "robustness" not in result
    assert "sensitivity" not in result


def test_sensitivity_threshold_is_separate_and_never_changes_the_label():
    result = gate_b(BETWEEN_THRESHOLDS_DELTAS)
    assert THRESHOLD <= result["evidence"]["gain"] < 0.10
    assert result["label"] == label.CLEAR_GAIN
    assert result["sensitivity"]["gain_threshold"] == 0.10
    assert result["sensitivity"]["label"] == label.UNCLEAR


def test_out_of_time_result_is_reported_beside_and_never_changes_the_label():
    without = gate_b(CLEAR_DELTAS)
    contradicting = {"mean_delta": 0.4, "label": label.NO_GAIN}
    beside = gate_b(CLEAR_DELTAS, out_of_time=contradicting)
    assert beside["label"] == without["label"] == label.CLEAR_GAIN
    assert beside["out_of_time_confirmation"]["result"] == contradicting
    assert beside["out_of_time_confirmation"]["reported_beside_label"] is True
    assert beside["out_of_time_confirmation"]["disagreements"] == "reported_not_resolved"
    assert without["out_of_time_confirmation"]["result"] is None


def test_label_output_states_groups_excluded_from_inference():
    deltas = dict(sv.named_deltas(CLEAR_DELTAS), small=3.0)
    data = sv.frame_with_deltas(deltas, rows={"small": 25})
    result = label.gate_b_label("turbidity", data, data, SETTINGS, AMENDMENTS)
    assert result["groups_excluded_from_inference"] == ["small"]
    assert result["min_rows"] == 30
    assert result["evidence"]["wins_denominator"] == len(CLEAR_DELTAS)
    assert result["evidence"]["worst_group"]["group"] == "small"
    assert result["evidence"]["worst_group"]["flag_below_min_rows"]
    assert result["label"] == label.CLEAR_GAIN


def test_headline_without_exclusions_states_an_empty_list():
    assert gate_b(CLEAR_DELTAS)["groups_excluded_from_inference"] == []
