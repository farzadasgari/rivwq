from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import amendments as am
from rivwq.validation import splits

GROUP = splits.CV_GROUP
OBSERVED = "observed"
LOG10 = "log10"
TURBIDITY = "turbidity"
SKILL_FORMULA = "1 - MSE_model / MSE_R"
MACRO_HEADLINE = "macro_average_over_groups"
POOLED_ROLE = "secondary"
ROW_COUNT_RULE = "held_out_test_rows_per_comparison"
BACK_TRANSFORM = "ten_to_the_power_of_prediction"
EDGES_SOURCE = "pooled_observed_held_out_rows"
BIAS_DEFINITION = "mean(predicted - observed)"
BIAS_NEGATIVE_MEANS = "under_prediction"


class NonPositiveTargetError(ValueError):
    pass


class PairingError(ValueError):
    pass


def check_skill_registration(settings: dict) -> None:
    skill = settings["metrics"]["skill"]
    am.require(skill["formula"], SKILL_FORMULA, "metrics.skill.formula")
    am.require(skill["headline"], MACRO_HEADLINE, "metrics.skill.headline")
    am.require(skill["worst_group_dropped"], False, "metrics.skill.worst_group_dropped")
    am.require(skill["pooled_score"], POOLED_ROLE, "metrics.skill.pooled_score")


def log10_with_guard(values: object, target_settings: dict) -> np.ndarray:
    am.require(target_settings["floor_rule_active"], False, "floor_rule_active")
    limit = target_settings["stop_if_value_at_or_below"]
    array = np.asarray(values, dtype=float)
    at_or_below = int(np.sum(array <= limit))
    if at_or_below:
        raise NonPositiveTargetError(
            f"{at_or_below} values at or below {limit}; no floor is applied, the run stops"
        )
    return np.log10(array)


def to_model_scale(values: object, target: str, settings: dict) -> np.ndarray:
    target_settings = settings["targets"][target]
    if target_settings["scale"] == LOG10:
        return log10_with_guard(values, target_settings)
    return np.asarray(values, dtype=float)


def min_rows(settings: dict, amendments: dict) -> int:
    rule = amendments["min_rows_rule"]
    am.require(rule["row_count"], ROW_COUNT_RULE, "min_rows_rule.row_count")
    am.require(
        settings["metrics"]["below_min_rows_in_macro_average"],
        False,
        "metrics.below_min_rows_in_macro_average",
    )
    am.require(
        settings["metrics"]["below_min_rows_shown_and_flagged"],
        True,
        "metrics.below_min_rows_shown_and_flagged",
    )
    am.require(rule["excluded_groups_shown_and_flagged"], True, "excluded_groups_shown_and_flagged")
    section, key = rule["included_when_rows_at_least"].split(".")
    return settings[section][key]


def check_paired(frame: pd.DataFrame, model: str, reference: str, group: str) -> None:
    columns = [group, OBSERVED, model, reference]
    absent = [column for column in columns if column not in frame.columns]
    if absent:
        raise PairingError(f"columns missing: {absent}")
    missing = frame[columns].isna().sum()
    if missing.any():
        counts = missing[missing > 0].to_dict()
        raise PairingError(f"model and reference must use the same rows; missing values {counts}")


def mse(observed: object, predicted: object) -> float:
    error = np.asarray(predicted, dtype=float) - np.asarray(observed, dtype=float)
    return float(np.mean(error**2))


def skill(mse_model: object, mse_reference: object) -> object:
    return 1.0 - np.asarray(mse_model) / np.asarray(mse_reference)


def log_mse_difference(mse_model: object, mse_reference: object) -> object:
    with np.errstate(divide="ignore"):
        return np.log(mse_model) - np.log(mse_reference)


def group_scores(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    settings: dict,
    amendments: dict,
    group: str = GROUP,
) -> pd.DataFrame:
    check_paired(frame, model, reference, group)
    errors = pd.DataFrame(
        {
            group: frame[group].to_numpy(),
            "model": (frame[model] - frame[OBSERVED]).to_numpy() ** 2,
            "reference": (frame[reference] - frame[OBSERVED]).to_numpy() ** 2,
        }
    )
    grouped = errors.groupby(group, sort=True)
    table = pd.DataFrame(
        {
            "test_rows": grouped.size(),
            "mse_model": grouped["model"].mean(),
            "mse_reference": grouped["reference"].mean(),
        }
    )
    table["skill"] = skill(table["mse_model"], table["mse_reference"])
    table["delta"] = log_mse_difference(table["mse_model"], table["mse_reference"])
    table["included"] = table["test_rows"] >= min_rows(settings, amendments)
    table["flag_below_min_rows"] = ~table["included"]
    table = table.rename_axis(group).reset_index()
    return table.assign(model=model, reference=reference)


def included(scores: pd.DataFrame) -> pd.DataFrame:
    return scores[scores["included"]]


def macro_skill(scores: pd.DataFrame) -> float:
    return float(included(scores)["skill"].mean())


def median_group_skill(scores: pd.DataFrame) -> float:
    return float(included(scores)["skill"].median())


def pooled_skill(frame: pd.DataFrame, model: str, reference: str) -> float:
    return float(skill(mse(frame[OBSERVED], frame[model]), mse(frame[OBSERVED], frame[reference])))


def wins(scores: pd.DataFrame, amendments: dict) -> dict:
    counted = included(scores)
    return {
        "wins": int((counted["mse_model"] < counted["mse_reference"]).sum()),
        "wins_denominator": len(counted),
        "wins_denominator_basis": amendments["min_rows_rule"]["wins_denominator"],
    }


def worst_group(scores: pd.DataFrame, amendments: dict, group: str = GROUP) -> dict:
    rule = amendments["min_rows_rule"]
    am.require(rule["worst_group_over"], "all_groups", "min_rows_rule.worst_group_over")
    am.require(rule["worst_group_dropped"], False, "min_rows_rule.worst_group_dropped")
    am.require(
        rule["worst_group_flagged_if_below_min_rows"], True, "worst_group_flagged_if_below_min_rows"
    )
    row = scores.loc[scores["skill"].idxmin()]
    return {
        "group": row[group],
        "skill": float(row["skill"]),
        "delta": float(row["delta"]),
        "test_rows": int(row["test_rows"]),
        "included": bool(row["included"]),
        "flag_below_min_rows": bool(row["flag_below_min_rows"]),
    }


def skill_summary(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    settings: dict,
    amendments: dict,
    group: str = GROUP,
) -> dict:
    check_skill_registration(settings)
    scores = group_scores(frame, model, reference, settings, amendments, group)
    return {
        "model": model,
        "reference": reference,
        "macro_skill": macro_skill(scores),
        "median_group_skill": median_group_skill(scores),
        **wins(scores, amendments),
        "worst_group": worst_group(scores, amendments, group),
        "group_scores": scores,
        "test_rows": int(scores["test_rows"].sum()),
        "min_rows": min_rows(settings, amendments),
        "included_groups": included(scores)[group].tolist(),
        "excluded_groups": scores.loc[~scores["included"], group].tolist(),
        "pooled_skill_secondary": pooled_skill(frame, model, reference),
    }


def skill_versus_references(
    frame: pd.DataFrame, model: str, settings: dict, amendments: dict, group: str = GROUP
) -> dict:
    skill_settings = settings["metrics"]["skill"]
    references = [skill_settings["reference_set"], skill_settings["reference_set_absolute"]]
    return {
        reference: skill_summary(frame, model, reference, settings, amendments, group)
        for reference in references
    }


def check_bias_registration(raw: dict, amendments: dict) -> dict:
    bias = amendments["raw_scale_bias"]
    am.require(bias["definition"], BIAS_DEFINITION, "raw_scale_bias.definition")
    am.require(bias["negative_means"], BIAS_NEGATIVE_MEANS, "raw_scale_bias.negative_means")
    am.require(bias["caption_states_definition"], True, "raw_scale_bias.caption_states")
    forbidden = bias["never_called"].lower()
    if any(forbidden in name.lower() for name in raw["metrics"]):
        raise am.UnsupportedSettingError(f"no metric may be called {bias['never_called']}")
    return bias


def raw_scale_metrics(
    observed_raw: object,
    predicted_log10: object,
    settings: dict,
    amendments: dict | None = None,
) -> dict:
    metrics = settings["metrics"]
    raw = metrics["raw_scale"]
    bias = check_bias_registration(raw, amendments or am.load_amendments())
    am.require(metrics["turbidity_scale"], LOG10, "metrics.turbidity_scale")
    am.require(raw["back_transform"], BACK_TRANSFORM, "metrics.raw_scale.back_transform")
    am.require(raw["correction_applied"], False, "metrics.raw_scale.correction_applied")
    observed = np.asarray(observed_raw, dtype=float)
    log10_with_guard(observed, settings["targets"][TURBIDITY])
    predicted = 10.0 ** np.asarray(predicted_log10, dtype=float)
    error = predicted - observed
    values = {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "nse": float(1.0 - np.sum(error**2) / np.sum((observed - observed.mean()) ** 2)),
    }
    return {
        **{name: values[name] for name in raw["metrics"]},
        "bias_definition": bias["definition"],
        "bias_negative_means": bias["negative_means"],
        "caption_states_bias_definition": bias["caption_states_definition"],
        "back_transform": raw["back_transform"],
        "correction_applied": raw["correction_applied"],
        "mean_biased_low": raw["table_states_mean_biased_low"],
    }


def decile_edges(pooled_observed_held_out: object, settings: dict) -> np.ndarray:
    regimes = settings["metrics"]["regimes"]
    am.require(regimes["quantile_edges_from"], EDGES_SOURCE, "metrics.regimes.quantile_edges_from")
    bins = regimes["quantile_bins"]
    values = np.asarray(pooled_observed_held_out, dtype=float)
    return np.quantile(values, np.linspace(0.0, 1.0, bins + 1))


def assign_bins(values: object, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges[1:-1], np.asarray(values, dtype=float), side="right")
