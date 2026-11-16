from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import amendments as am
from rivwq.validation import inference, label, metrics

GROUP = metrics.GROUP
OBSERVED = metrics.OBSERVED
SITE = inference.SITE
BOOTSTRAP_SECTION = "bootstrap"
FCHL_USE = "fchl"
OUT_OF_TIME_USE = "out_of_time"
POOLED_STATISTIC = "pooled_delta_over_all_held_out_rows"
FCHL_BLOCK_UNIT = ["year", "month"]
PER_STATION_RULE = "point_estimates_without_intervals"
SAME_AS_D13 = "same_as_d13"
MACRO_STATISTIC = "mean_of_included_group_deltas"
TWO_LEVEL = "two_level_month_block"
FCHL_STATISTIC = "fchl_block_bootstrap"
SECONDARY = "secondary"
EVERY_ROW = "every_held_out_row_of_scenario"
CLEAR_GAIN_RULE = "upper_below_zero_and_gain_at_least_threshold"
NO_GAIN_CONFIRMED_RULE = "interval_includes_zero_or_lies_above_zero"
NO_GAIN_NOT_CONFIRMED_RULE = "upper_below_zero"
NO_TAG = "no_tag"
NUMBER_KEYS = ["mean_delta", "gain", "interval_lower", "interval_upper", "confidence_level"]


class FchlGroupError(ValueError):
    pass


class ScenarioError(ValueError):
    pass


class MissingOutOfTimeEvidenceError(ValueError):
    pass


def primary_sets(settings: dict) -> tuple[str, str]:
    return inference.comparison_sets(settings["inference"]["comparisons"]["primary"])


def check_fchl_registration(settings: dict, amendments: dict) -> dict:
    rule = amendments["fchl_block_bootstrap"]
    am.require(rule["schemes"], settings["splits"]["fchl"]["schemes"], "fchl.schemes")
    am.require(rule["statistic"], POOLED_STATISTIC, "fchl.statistic")
    am.require(rule["block_unit"], FCHL_BLOCK_UNIT, "fchl.block_unit")
    am.require(rule["stations_of_group_together"], True, "fchl.stations_of_group_together")
    am.require(rule["settings_section"], BOOTSTRAP_SECTION, "fchl.settings_section")
    am.require(rule["per_station_deltas"], PER_STATION_RULE, "fchl.per_station_deltas")
    am.require(rule["label_assigned"], False, "fchl.label_assigned")
    am.require(settings["label"]["fchl_label_assigned"], False, "label.fchl_label_assigned")
    am.require(rule["min_rows_rule"], SAME_AS_D13, "fchl.min_rows_rule")
    am.require(rule["equals_two_level_bootstrap_with_one_group"], True, "fchl.equals_two_level")
    am.require(rule["reported_as"], settings["label"]["fchl_reported_as"], "fchl.reported_as")
    am.require(FCHL_USE in settings["bootstrap"]["blocks"]["used_for"], True, "used_for")
    return rule


def check_out_of_time_registration(settings: dict, amendments: dict) -> dict:
    rule = amendments["out_of_time"]
    pooled = rule["pooled_delta"]
    am.require(rule["statistic"], MACRO_STATISTIC, "out_of_time.statistic")
    am.require(rule["bootstrap"], TWO_LEVEL, "out_of_time.bootstrap")
    am.require(rule["block_unit"], settings["bootstrap"]["blocks"]["unit"], "block_unit")
    am.require(rule["blocks_resampled_within_each_included_group"], True, "within_group")
    am.require(rule["groups_resampled"], False, "out_of_time.groups_resampled")
    am.require(rule["settings_section"], BOOTSTRAP_SECTION, "out_of_time.settings_section")
    am.require(rule["gain"], settings["inference"]["gain"], "out_of_time.gain")
    am.require(rule["reported_per_scenario"], True, "out_of_time.reported_per_scenario")
    am.require(rule["fchl_statistic"], FCHL_STATISTIC, "out_of_time.fchl_statistic")
    am.require(pooled["role"], SECONDARY, "pooled_delta.role")
    am.require(pooled["rows"], EVERY_ROW, "pooled_delta.rows")
    am.require(pooled["includes_groups_below_min_rows"], True, "pooled_delta.small_groups")
    am.require(pooled["interval"], False, "pooled_delta.interval")
    am.require(pooled["used_for_tag_or_label"], False, "pooled_delta.used_for_tag_or_label")
    am.require(OUT_OF_TIME_USE in settings["bootstrap"]["blocks"]["used_for"], True, "used_for")
    return rule


def check_tag_registration(amendments: dict) -> dict:
    rule = amendments["agreement_tag"]
    am.require(rule["reporting_only"], True, "agreement_tag.reporting_only")
    am.require(rule["changes_label"], False, "agreement_tag.changes_label")
    am.require(rule["replaces_disagreements_rule"], False, "agreement_tag.replaces_rule")
    am.require(rule["numbers_shown_with_tag"], True, "agreement_tag.numbers_shown")
    am.require(rule["clear_gain_confirmed_when"], CLEAR_GAIN_RULE, "clear_gain_confirmed_when")
    am.require(rule["no_gain_confirmed_when"], NO_GAIN_CONFIRMED_RULE, "no_gain_confirmed_when")
    am.require(
        rule["no_gain_not_confirmed_when"], NO_GAIN_NOT_CONFIRMED_RULE, "no_gain_not_confirmed"
    )
    am.require(rule["unclear"], rule["not_applicable"], "agreement_tag.unclear")
    am.require(rule["without_label"], NO_TAG, "agreement_tag.without_label")
    return rule


def pooled_delta(frame: pd.DataFrame, model: str, reference: str) -> float:
    return float(
        metrics.log_mse_difference(
            metrics.mse(frame[OBSERVED], frame[model]),
            metrics.mse(frame[OBSERVED], frame[reference]),
        )
    )


def per_station_deltas(
    frame: pd.DataFrame, model: str, reference: str, settings: dict, amendments: dict
) -> pd.DataFrame:
    scores = metrics.group_scores(frame, model, reference, settings, amendments, SITE)
    return scores[[SITE, "test_rows", "mse_model", "mse_reference", "delta"]]


def month_blocks(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    settings: dict,
    amendments: dict,
    group: str,
) -> pd.DataFrame:
    month_lists = inference.block_month_lists(settings, amendments, sensitivity=False)
    return inference.block_table(frame, model, reference, month_lists, group)


def fchl_group(frame: pd.DataFrame, group: str) -> str:
    groups = frame[group].unique()
    if len(groups) != 1:
        raise FchlGroupError(f"fChl rows must form one group; found {sorted(groups)}")
    return groups[0]


def fchl_replicates(
    frame: pd.DataFrame, settings: dict, amendments: dict, group: str = GROUP
) -> np.ndarray:
    check_fchl_registration(settings, amendments)
    fchl_group(frame, group)
    model, reference = primary_sets(settings)
    blocks = month_blocks(frame, model, reference, settings, amendments, group)
    return inference.block_bootstrap_replicates(blocks, settings)


def fchl_pooled_bootstrap(
    frame: pd.DataFrame, settings: dict, amendments: dict, group: str = GROUP
) -> dict:
    rule = check_fchl_registration(settings, amendments)
    name = fchl_group(frame, group)
    model, reference = primary_sets(settings)
    scores = metrics.group_scores(frame, model, reference, settings, amendments, group)
    is_included = bool(scores["included"].iloc[0])
    level = inference.bootstrap_settings(settings)["confidence_level"]
    interval = (np.nan, np.nan)
    delta = np.nan
    if is_included:
        replicates = fchl_replicates(frame, settings, amendments, group)
        interval = inference.percentile_interval(replicates, level)
        delta = pooled_delta(frame, model, reference)
    blocks = month_blocks(frame, model, reference, settings, amendments, group)
    return {
        "statistic": rule["statistic"],
        "comparison": f"{model}{inference.COMPARISON_SEPARATOR}{reference}",
        "group": name,
        "mean_delta": delta,
        "gain": inference.gain(delta),
        "interval_lower": interval[0],
        "interval_upper": interval[1],
        "confidence_level": level,
        "blocks": len(blocks),
        "test_rows": len(frame),
        "min_rows": metrics.min_rows(settings, amendments),
        "included": is_included,
        "flag_below_min_rows": not is_included,
        "group_scores": scores,
        "per_station": per_station_deltas(frame, model, reference, settings, amendments),
        "label": None,
        "reported_as": rule["reported_as"],
    }


def fchl_scheme_result(
    frame: pd.DataFrame, scheme: str, settings: dict, amendments: dict, group: str = GROUP
) -> dict:
    schemes = check_fchl_registration(settings, amendments)["schemes"]
    if scheme not in schemes:
        raise am.UnsupportedSettingError(f"fChl scheme {scheme!r} is not one of {schemes}")
    return {"scheme": scheme, **fchl_pooled_bootstrap(frame, settings, amendments, group)}


def two_level_replicates(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    settings: dict,
    amendments: dict,
    group: str = GROUP,
) -> tuple[pd.DataFrame, np.ndarray]:
    check_out_of_time_registration(settings, amendments)
    scores = metrics.group_scores(frame, model, reference, settings, amendments, group)
    blocks = month_blocks(frame, model, reference, settings, amendments, group)
    boot = inference.bootstrap_settings(settings)
    rng = np.random.default_rng(boot["seed"])
    columns = [
        inference.block_bootstrap_replicates(blocks[blocks[group] == name], settings, rng)
        for name in metrics.included(scores)[group]
    ]
    group_deltas = np.column_stack(columns) if columns else np.empty((boot["resamples"], 0))
    return scores, group_deltas


def out_of_time_result(
    frame: pd.DataFrame, settings: dict, amendments: dict, group: str = GROUP
) -> dict:
    model, reference = primary_sets(settings)
    scores, group_deltas = two_level_replicates(
        frame, model, reference, settings, amendments, group
    )
    counted = metrics.included(scores)
    level = inference.bootstrap_settings(settings)["confidence_level"]
    mean_delta = np.nan
    interval = (np.nan, np.nan)
    if not counted.empty:
        mean_delta = float(counted["delta"].mean())
        interval = inference.percentile_interval(group_deltas.mean(axis=1), level)
    return {
        "statistic": amendments["out_of_time"]["statistic"],
        "comparison": f"{model}{inference.COMPARISON_SEPARATOR}{reference}",
        "mean_delta": mean_delta,
        "gain": inference.gain(mean_delta),
        "interval_lower": interval[0],
        "interval_upper": interval[1],
        "confidence_level": level,
        "group_scores": scores,
        "test_rows": int(scores["test_rows"].sum()),
        "min_rows": metrics.min_rows(settings, amendments),
        "included_groups": counted[group].tolist(),
        "excluded_groups": scores.loc[~scores["included"], group].tolist(),
        "pooled_delta_secondary": pooled_delta(frame, model, reference),
    }


def out_of_time_by_scenario(
    frames: dict, target: str, settings: dict, amendments: dict, group: str = GROUP
) -> dict:
    check_out_of_time_registration(settings, amendments)
    scenarios = settings["out_of_time_scenarios"]
    if set(frames) != set(scenarios):
        raise ScenarioError(f"scenarios {sorted(frames)} differ from the config {scenarios}")
    results = {}
    for scenario in scenarios:
        if target == label.FCHL:
            result = fchl_pooled_bootstrap(frames[scenario], settings, amendments, group)
        else:
            result = out_of_time_result(frames[scenario], settings, amendments, group)
        results[scenario] = {"scenario": scenario, "target": target, **result}
    return results


def agreement_tag(
    label_value: str | None, result: dict, settings: dict, amendments: dict
) -> dict | None:
    rule = check_tag_registration(amendments)
    if label_value is None:
        return None
    numbers = {key: result[key] for key in NUMBER_KEYS}
    if label_value == label.UNCLEAR:
        tag = rule["unclear"]
    elif label_value in (label.CLEAR_GAIN, label.NO_GAIN):
        evidence = [numbers["gain"], numbers["interval_lower"], numbers["interval_upper"]]
        if np.isnan(evidence).any():
            raise MissingOutOfTimeEvidenceError(
                "no out-of-time interval (no included group); a tag needs the numbers"
            )
        tag = (
            clear_gain_tag(numbers, settings, rule)
            if label_value == label.CLEAR_GAIN
            else no_gain_tag(numbers, settings, rule)
        )
    else:
        raise am.UnsupportedSettingError(f"unknown label {label_value!r}")
    return {
        "tag": tag,
        "label": label_value,
        "numbers": numbers,
        "disagreements": settings["label"]["out_of_time_confirmation"]["disagreements"],
    }


def clear_gain_tag(numbers: dict, settings: dict, rule: dict) -> str:
    upper_below = settings["label"]["clear_gain"]["upper_bound_below"]
    threshold = am.resolve(settings, rule["clear_gain_threshold"])
    confirmed = numbers["interval_upper"] < upper_below and numbers["gain"] >= threshold
    return rule["confirmed"] if confirmed else rule["not_confirmed"]


def no_gain_tag(numbers: dict, settings: dict, rule: dict) -> str:
    point = settings["label"]["no_gain"]["interval_includes"]
    includes_point = numbers["interval_lower"] <= point <= numbers["interval_upper"]
    above_point = numbers["interval_lower"] > point
    if includes_point or above_point:
        return rule["confirmed"]
    return rule["not_confirmed"]


def label_with_out_of_time_tags(
    label_output: dict, results_by_scenario: dict, settings: dict, amendments: dict
) -> dict:
    scenarios = {
        scenario: {
            "result": result,
            "agreement": agreement_tag(label_output["label"], result, settings, amendments),
        }
        for scenario, result in results_by_scenario.items()
    }
    confirmation = {**label_output["out_of_time_confirmation"], "scenarios": scenarios}
    return {**label_output, "out_of_time_confirmation": confirmation}
