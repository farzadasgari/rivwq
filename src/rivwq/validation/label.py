from __future__ import annotations

import pandas as pd

from rivwq.validation import amendments as am
from rivwq.validation import inference

CLEAR_GAIN = "clear_gain"
NO_GAIN = "no_gain"
UNCLEAR = "unclear"
FCHL = "fchl"
EVERYTHING_ELSE = "everything_else"
SAME_RULE = "same_rule"
REPORTED_NOT_RESOLVED = "reported_not_resolved"


def check_label_registration(settings: dict, amendments: dict) -> None:
    label = settings["label"]
    learners = settings["learners"]
    confirmation = label["out_of_time_confirmation"]
    am.require(label[UNCLEAR], EVERYTHING_ELSE, "label.unclear")
    am.require(label["clear_gain"]["gain_at_least_threshold"], True, "gain_at_least_threshold")
    am.require(label["no_gain"]["gain_below_threshold"], True, "label.no_gain.gain_below")
    am.require(label["no_gain"]["or_full_worse"], True, "label.no_gain.or_full_worse")
    am.require(label["robustness_rule"], SAME_RULE, "label.robustness_rule")
    am.require(settings["inference"]["learner"], learners["primary"], "inference.learner")
    am.require(label["robustness_learner"], learners["second"], "label.robustness_learner")
    am.require(
        settings["inference"]["macro_skill_used_for_label"], False, "macro_skill_used_for_label"
    )
    am.require(confirmation["reported_beside_label"], True, "reported_beside_label")
    am.require(confirmation["disagreements"], REPORTED_NOT_RESOLVED, "disagreements")
    am.require(
        amendments["min_rows_rule"]["label_states_excluded_groups"],
        True,
        "min_rows_rule.label_states_excluded_groups",
    )


def is_clear_gain(summary: dict, threshold: float, settings: dict) -> bool:
    rule = settings["label"]["clear_gain"]
    return bool(
        summary["interval_upper"] < rule["upper_bound_below"]
        and summary["gain"] >= threshold
        and summary["wins"] > rule["wins_more_than_share_of_groups"] * summary["wins_denominator"]
        and summary["jackknife_max"] < rule["mean_delta_below_after_dropping_any_one_group"]
    )


def is_no_gain(summary: dict, threshold: float, settings: dict, full_worse: bool) -> bool:
    point = settings["label"]["no_gain"]["interval_includes"]
    includes_point = summary["interval_lower"] <= point <= summary["interval_upper"]
    return bool((includes_point and summary["gain"] < threshold) or full_worse)


def rule_label(summary: dict, threshold: float, settings: dict, full_worse: bool) -> str:
    if is_clear_gain(summary, threshold, settings):
        return CLEAR_GAIN
    if is_no_gain(summary, threshold, settings, full_worse):
        return NO_GAIN
    return UNCLEAR


def assign_label(summary: dict, threshold: float, settings: dict, amendments: dict) -> str:
    full_worse = inference.full_is_worse(summary["mean_delta"], amendments)
    return rule_label(summary, threshold, settings, full_worse)


def evidence(summary: dict) -> dict:
    keys = [
        "comparison",
        "mean_delta",
        "gain",
        "interval_lower",
        "interval_upper",
        "confidence_level",
        "wins",
        "wins_denominator",
        "wins_denominator_basis",
        "jackknife_max",
        "sign_flip_p_value",
        "full_worse",
        "worst_group",
        "test_rows",
        "min_rows",
        "included_groups",
        "excluded_groups",
    ]
    return {key: summary[key] for key in keys}


def gate_b_label(
    target: str,
    primary_frame: pd.DataFrame,
    robustness_frame: pd.DataFrame,
    settings: dict,
    amendments: dict,
    out_of_time: object = None,
    group: str = inference.GROUP,
) -> dict:
    check_label_registration(settings, amendments)
    label = settings["label"]
    learners = settings["learners"]
    primary = inference.primary_comparison(primary_frame, settings, amendments, group)
    result = {
        "target": target,
        "claim_wording": settings["reporting"]["claim_wording"],
        "learner": learners["primary"],
        "evidence": evidence(primary),
        "groups_excluded_from_inference": primary["excluded_groups"],
        "min_rows": primary["min_rows"],
        "out_of_time_confirmation": {
            "reported_beside_label": label["out_of_time_confirmation"]["reported_beside_label"],
            "disagreements": label["out_of_time_confirmation"]["disagreements"],
            "result": out_of_time,
        },
    }
    if target == FCHL:
        am.require(label["fchl_label_assigned"], False, "label.fchl_label_assigned")
        return {**result, "label": None, "reported_as": label["fchl_reported_as"]}
    threshold = label["gain_threshold"]
    headline_label = assign_label(primary, threshold, settings, amendments)
    robustness = inference.primary_comparison(robustness_frame, settings, amendments, group)
    robustness_label = assign_label(robustness, threshold, settings, amendments)
    sensitivity_threshold = label["sensitivity_gain_threshold"]
    return {
        **result,
        "label": headline_label,
        "robustness": {
            "learner": label["robustness_learner"],
            "label": robustness_label,
            "evidence": evidence(robustness),
        },
        "learner_dependent_flag": (
            label["label_if_robustness_differs"] if robustness_label != headline_label else None
        ),
        "sensitivity": {
            "gain_threshold": sensitivity_threshold,
            "label": assign_label(primary, sensitivity_threshold, settings, amendments),
        },
    }
