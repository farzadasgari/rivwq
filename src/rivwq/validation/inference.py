from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import yaml

from rivwq.matching import gate_a
from rivwq.validation import amendments as am
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import metrics, splits

GROUP = metrics.GROUP
OBSERVED = metrics.OBSERVED
SITE = splits.SITE
DATE = splits.DATE
COMPARISON_SEPARATOR = "_vs_"
DELTA_FORMULA = "ln_MSE_Full - ln_MSE_R"
GAIN_FORMULA = "1 - exp(mean_delta)"
BOOTSTRAP_UNIT = "cv_group"
BOOTSTRAP_STATISTIC = "mean_delta"
PERCENTILE = "percentile"
BLOCK_UNIT = ["group", "year", "month"]
CALENDAR_MONTHS = range(1, 13)
QUARTER_BLOCKS = "calendar_quarters"
TWO_SIDED = "two_sided"
EXACT_OVER_INCLUDED = "exact_over_included_groups"
FULL_WORSE_RULE = "mean_delta_above_zero"
N_EFF_VERSIONS = ["raw_target_station_sum", "out_of_group_residuals_of_R"]
N_EFF_AGGREGATION = "sum_of_station_ar1_values"
GATE_A_SECTION = "gate_a"
MATCHING_PATH = audit.MATCHING_PATH


class NoIncludedGroupsError(ValueError):
    pass


class StationGroupError(ValueError):
    pass


def check_inference_registration(settings: dict) -> None:
    inference = settings["inference"]
    main = settings["bootstrap"]["main"]
    am.require(inference["delta"], DELTA_FORMULA, "inference.delta")
    am.require(inference["gain"], GAIN_FORMULA, "inference.gain")
    am.require(inference["paired_same_rows"], True, "inference.paired_same_rows")
    am.require(main["unit"], BOOTSTRAP_UNIT, "bootstrap.main.unit")
    am.require(main["statistic"], BOOTSTRAP_STATISTIC, "bootstrap.main.statistic")


def bootstrap_settings(settings: dict) -> dict:
    boot = settings["bootstrap"]
    am.require(boot["interval"], PERCENTILE, "bootstrap.interval")
    am.require(
        boot["resamples_scores_without_retraining"],
        True,
        "bootstrap.resamples_scores_without_retraining",
    )
    return {
        "resamples": boot["resamples"],
        "confidence_level": boot["confidence_level"],
        "seed": boot["seed"],
    }


def regime_bootstrap_settings(settings: dict) -> dict:
    am.require(
        settings["metrics"]["regimes"]["interval"],
        "group_level_bootstrap",
        "metrics.regimes.interval",
    )
    return bootstrap_settings(settings)


def ladder_seeds(settings: dict) -> list[int]:
    return list(settings["splits"]["leakage_ladder"]["seeds"])


def comparison_sets(name: str) -> tuple[str, str]:
    model, reference = name.split(COMPARISON_SEPARATOR)
    return model, reference


def gain(mean_delta: float) -> float:
    return float(1.0 - np.exp(mean_delta))


def percentile_interval(replicates: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    return float(np.quantile(replicates, tail)), float(np.quantile(replicates, 1.0 - tail))


def group_bootstrap_replicates(deltas: np.ndarray, settings: dict) -> np.ndarray:
    boot = bootstrap_settings(settings)
    rng = np.random.default_rng(boot["seed"])
    values = np.asarray(deltas, dtype=float)
    draws = rng.integers(0, len(values), size=(boot["resamples"], len(values)))
    return values[draws].mean(axis=1)


def group_bootstrap_interval(scores: pd.DataFrame, settings: dict) -> tuple[float, float]:
    deltas = metrics.included(scores)["delta"].to_numpy()
    replicates = group_bootstrap_replicates(deltas, settings)
    return percentile_interval(replicates, bootstrap_settings(settings)["confidence_level"])


def block_month_lists(settings: dict, amendments: dict, sensitivity: bool) -> list[list[int]]:
    blocks = settings["bootstrap"]["blocks"]
    am.require(blocks["unit"], BLOCK_UNIT, "bootstrap.blocks.unit")
    am.require(
        blocks["stations_of_group_together"], True, "bootstrap.blocks.stations_of_group_together"
    )
    if not sensitivity:
        return [[month] for month in CALENDAR_MONTHS]
    rule = amendments["block_bootstrap"]
    am.require(rule["sensitivity_blocks"], QUARTER_BLOCKS, "block_bootstrap.sensitivity_blocks")
    am.require(rule["stations_of_group_together"], True, "block_bootstrap.stations_together")
    month_lists = rule["sensitivity_block_month_lists"]
    if any(len(months) != blocks["sensitivity_block_months"] for months in month_lists):
        raise am.UnsupportedSettingError("block month lists differ from sensitivity_block_months")
    return month_lists


def block_numbers(dates: pd.Series, month_lists: list[list[int]]) -> np.ndarray:
    block_of_month = {
        month: number for number, months in enumerate(month_lists) for month in months
    }
    return pd.to_datetime(dates).dt.month.map(block_of_month).to_numpy()


def block_table(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    month_lists: list[list[int]],
    group: str = GROUP,
) -> pd.DataFrame:
    metrics.check_paired(frame, model, reference, group)
    errors = pd.DataFrame(
        {
            group: frame[group].to_numpy(),
            "year": pd.to_datetime(frame[DATE]).dt.year.to_numpy(),
            "block": block_numbers(frame[DATE], month_lists),
            "squared_error_model": (frame[model] - frame[OBSERVED]).to_numpy() ** 2,
            "squared_error_reference": (frame[reference] - frame[OBSERVED]).to_numpy() ** 2,
        }
    )
    grouped = errors.groupby([group, "year", "block"], sort=True)
    return pd.DataFrame(
        {
            "rows": grouped.size(),
            "sse_model": grouped["squared_error_model"].sum(),
            "sse_reference": grouped["squared_error_reference"].sum(),
        }
    ).reset_index()


def block_delta(rows: np.ndarray, sse_model: np.ndarray, sse_reference: np.ndarray) -> np.ndarray:
    return metrics.log_mse_difference(sse_model / rows, sse_reference / rows)


def block_bootstrap_replicates(blocks: pd.DataFrame, settings: dict) -> np.ndarray:
    boot = bootstrap_settings(settings)
    rng = np.random.default_rng(boot["seed"])
    draws = rng.integers(0, len(blocks), size=(boot["resamples"], len(blocks)))
    rows = blocks["rows"].to_numpy()[draws].sum(axis=1)
    sse_model = blocks["sse_model"].to_numpy()[draws].sum(axis=1)
    sse_reference = blocks["sse_reference"].to_numpy()[draws].sum(axis=1)
    return block_delta(rows, sse_model, sse_reference)


def month_block_replicates(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    settings: dict,
    amendments: dict,
    sensitivity: bool = False,
    group: str = GROUP,
) -> dict:
    scores = metrics.group_scores(frame, model, reference, settings, amendments, group)
    table = block_table(
        frame, model, reference, block_month_lists(settings, amendments, sensitivity), group
    )
    return {
        name: block_bootstrap_replicates(table[table[group] == name], settings)
        for name in metrics.included(scores)[group]
    }


def month_block_intervals(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    settings: dict,
    amendments: dict,
    sensitivity: bool = False,
    group: str = GROUP,
) -> pd.DataFrame:
    scores = metrics.group_scores(frame, model, reference, settings, amendments, group)
    table = block_table(
        frame, model, reference, block_month_lists(settings, amendments, sensitivity), group
    )
    replicates = month_block_replicates(
        frame, model, reference, settings, amendments, sensitivity, group
    )
    level = bootstrap_settings(settings)["confidence_level"]
    rows = []
    for _, score in scores.iterrows():
        name = score[group]
        interval = (
            percentile_interval(replicates[name], level) if name in replicates else (np.nan, np.nan)
        )
        rows.append(
            {
                group: name,
                "test_rows": int(score["test_rows"]),
                "blocks": int((table[group] == name).sum()),
                "delta": float(score["delta"]),
                "interval_lower": interval[0],
                "interval_upper": interval[1],
                "included": bool(score["included"]),
                "flag_below_min_rows": bool(score["flag_below_min_rows"]),
            }
        )
    return pd.DataFrame(rows)


def sign_flip_p_value(deltas: np.ndarray, settings: dict, amendments: dict) -> float:
    test = settings["inference"]["sign_flip_permutation"]
    rule = amendments["sign_flip"]
    am.require(test["exact"], True, "inference.sign_flip_permutation.exact")
    am.require(test["part_of_rule"], False, "inference.sign_flip_permutation.part_of_rule")
    am.require(rule["alternative"], TWO_SIDED, "sign_flip.alternative")
    am.require(rule["ties_count_as_extreme"], True, "sign_flip.ties_count_as_extreme")
    am.require(rule["enumeration"], EXACT_OVER_INCLUDED, "sign_flip.enumeration")
    values = np.asarray(deltas, dtype=float)
    patterns = np.array(list(itertools.product([1.0, -1.0], repeat=len(values))))
    absolute_means = np.abs(patterns @ values / len(values))
    observed = abs(values.mean())
    extreme = (absolute_means >= observed) | np.isclose(absolute_means, observed)
    return float(extreme.mean())


def jackknife_means(scores: pd.DataFrame, amendments: dict, group: str = GROUP) -> pd.Series:
    am.require(
        amendments["min_rows_rule"]["jackknife_drops"],
        "one_included_group_at_a_time",
        "min_rows_rule.jackknife_drops",
    )
    counted = metrics.included(scores)
    means = {
        name: float(counted.loc[counted[group] != name, "delta"].mean()) for name in counted[group]
    }
    return pd.Series(means, name="mean_delta_without_group", dtype=float)


def full_is_worse(mean_delta: float, amendments: dict) -> bool:
    am.require(amendments["no_gain"]["full_worse_when"], FULL_WORSE_RULE, "full_worse_when")
    return bool(mean_delta > 0)


def compare(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    settings: dict,
    amendments: dict,
    group: str = GROUP,
) -> dict:
    check_inference_registration(settings)
    scores = metrics.group_scores(frame, model, reference, settings, amendments, group)
    counted = metrics.included(scores)
    if counted.empty:
        raise NoIncludedGroupsError(f"{model} vs {reference}: no group has enough test rows")
    deltas = counted["delta"].to_numpy()
    mean_delta = float(deltas.mean())
    lower, upper = group_bootstrap_interval(scores, settings)
    jackknife = jackknife_means(scores, amendments, group)
    return {
        "comparison": f"{model}{COMPARISON_SEPARATOR}{reference}",
        "model": model,
        "reference": reference,
        "mean_delta": mean_delta,
        "gain": gain(mean_delta),
        "interval_lower": lower,
        "interval_upper": upper,
        "confidence_level": bootstrap_settings(settings)["confidence_level"],
        **metrics.wins(scores, amendments),
        "jackknife": jackknife,
        "jackknife_max": float(jackknife.max()),
        "sign_flip_p_value": sign_flip_p_value(deltas, settings, amendments),
        "full_worse": full_is_worse(mean_delta, amendments),
        "worst_group": metrics.worst_group(scores, amendments, group),
        "group_scores": scores,
        "test_rows": int(scores["test_rows"].sum()),
        "min_rows": metrics.min_rows(settings, amendments),
        "included_groups": counted[group].tolist(),
        "excluded_groups": scores.loc[~scores["included"], group].tolist(),
    }


def primary_comparison(
    frame: pd.DataFrame, settings: dict, amendments: dict, group: str = GROUP
) -> dict:
    model, reference = comparison_sets(settings["inference"]["comparisons"]["primary"])
    return compare(frame, model, reference, settings, amendments, group)


def secondary_comparisons(
    frame: pd.DataFrame, settings: dict, amendments: dict, group: str = GROUP
) -> dict:
    names = settings["inference"]["comparisons"]["secondary_no_label"]
    return {
        name: compare(frame, *comparison_sets(name), settings, amendments, group) for name in names
    }


def gate_a_settings(path=MATCHING_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)[GATE_A_SECTION]


def station_n_eff(
    frame: pd.DataFrame, values: pd.Series, gate_settings: dict, group: str = GROUP
) -> pd.DataFrame:
    rows = []
    for site_no, part in frame.groupby(SITE, sort=True):
        groups = part[group].unique()
        if len(groups) != 1:
            raise StationGroupError(f"station {site_no} is in groups {list(groups)}")
        result = gate_a.effective_n(part[DATE], values.loc[part.index], gate_settings)
        rows.append(
            {
                SITE: site_no,
                group: groups[0],
                "rows": len(part),
                "dates": result["dates"],
                "close_pairs": result["pairs"],
                "lag1_correlation": result["autocorrelation"],
                "n_eff": result["n_eff"],
            }
        )
    return pd.DataFrame(rows)


def group_n_eff(stations: pd.DataFrame, settings: dict, group: str = GROUP) -> pd.DataFrame:
    minimum = settings["metrics"]["n_eff_flag_below"]
    am.require(settings["metrics"]["low_n_eff"], "flagged_not_dropped", "metrics.low_n_eff")
    rows = []
    for name, part in stations.groupby(group, sort=True):
        defined = part[part["n_eff"].notna()]
        total = float(defined["n_eff"].sum()) if len(defined) else np.nan
        status = audit.n_eff_status(total, len(defined), minimum)
        rows.append(
            {
                group: name,
                "stations": len(part),
                "stations_with_n_eff": len(defined),
                "n_eff": total,
                "n_eff_status": status,
                "flag_low_n_eff": status != audit.AT_OR_ABOVE,
            }
        )
    return pd.DataFrame(rows)


def n_eff_versions(
    frame: pd.DataFrame,
    raw_target_column: str,
    settings: dict,
    gate_settings: dict,
    group: str = GROUP,
) -> dict:
    inference = settings["inference"]
    am.require(inference["n_eff_versions"], N_EFF_VERSIONS, "inference.n_eff_versions")
    am.require(inference["n_eff_aggregation"], N_EFF_AGGREGATION, "inference.n_eff_aggregation")
    reference = settings["metrics"]["skill"]["reference_set"]
    raw_version, residual_version = N_EFF_VERSIONS
    values = {
        raw_version: frame[raw_target_column],
        residual_version: frame[OBSERVED] - frame[reference],
    }
    result = {}
    for version, series in values.items():
        stations = station_n_eff(frame, series, gate_settings, group)
        result[version] = {
            "stations": stations,
            "groups": group_n_eff(stations, settings, group),
            "upper_bound_if_stations_dependent": inference[
                "n_eff_is_upper_bound_if_stations_dependent"
            ],
        }
    return result
