from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rivwq.validation import amendments as am
from rivwq.validation import inference, metrics, scoring
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp

CONFIG_NAME = "config/ladder_scoring.yaml"
CONFIG_PATH = rp.REPO_ROOT / CONFIG_NAME
GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
OBSERVED_RAW = scoring.OBSERVED_RAW
YEAR = "held_out_year"
FOLD = "fold"
MEAN = "mean"
MIN = "min"
MAX = "max"
SPLIT_SEED_SUMMARY = "split_seed_summary"
SINGLE_SPLIT = "single_split"
MACRO_LEVEL = "macro_over_included_years"
YEAR_LEVEL = "year"
SKILL_INFLATION = "skill_inflation"
GAIN_INFLATION = "gain_inflation"
MEAN_DELTA_INFLATION = "mean_delta_inflation"
SAME_SET_RATIO = "same_set_log_mse_ratio"
LINEAR_STATISTICS = (SKILL_INFLATION, MEAN_DELTA_INFLATION, SAME_SET_RATIO)
COMPONENTS = ("tuning", "split", "total")
SPREAD_STATISTICS = ["macro_skill", "pooled_skill_secondary", "mean_delta", "gain"]
GROUP_SCORES = "group_scores"
SKILL_SUMMARY = "skill_summary"
SPLIT_SEED_SPREAD = "split_seed_spread"
INFLATION = "inflation"
YEAR_SUPPLEMENT = "year_supplement"
N_EFF = "n_eff"
MAIN = "main"
SUPPLEMENT = "supplement"


class LadderConfigError(ValueError):
    pass


class LadderAlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class SchemePredictions:
    scheme: str
    split_seed: int | None
    models: dict[tuple[str, str], pd.DataFrame]
    folds: pd.Series


@dataclass(frozen=True)
class LadderTarget:
    target: str
    rows: pd.DataFrame
    schemes: dict[tuple[str, int | None], SchemePredictions]


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def scheme_keys(config: dict, scheme: str) -> list[tuple[str, int | None]]:
    seeds = config["schemes"][scheme]["split_seeds"]
    if seeds is None:
        return [(scheme, None)]
    return [(scheme, int(seed)) for seed in seeds]


def all_scheme_keys(config: dict) -> list[tuple[str, int | None]]:
    return [key for scheme in config["schemes"] for key in scheme_keys(config, scheme)]


def scenario_name(config: dict, scheme: str, split_seed: int | None) -> str:
    pattern = config["schemes"][scheme]["scenario"]
    if split_seed is None:
        return pattern
    return pattern.format(split_seed=split_seed)


def scenario_map(config: dict) -> dict[str, tuple[str, int | None]]:
    return {
        scenario_name(config, scheme, seed): (scheme, seed)
        for scheme, seed in all_scheme_keys(config)
    }


def all_sets(config: dict) -> list[str]:
    return list(config["feature_sets"]["supplement"])


def main_sets(config: dict) -> list[str]:
    return list(config["feature_sets"]["main"])


def set_role(config: dict, name: str) -> str:
    return MAIN if name in main_sets(config) else SUPPLEMENT


def reference_names(config: dict) -> list[str]:
    references = config["references"]
    return [references["relative"], references["absolute"]]


def model_reference_pairs(config: dict) -> list[tuple[str, str]]:
    return [
        (model, reference)
        for model in all_sets(config)
        for reference in reference_names(config)
        if model != reference
    ]


def registration_problems(config: dict, settings: dict, amendments: dict) -> list[str]:
    ladder = settings["splits"]["leakage_ladder"]
    boot = inference.bootstrap_settings(settings)
    interval = config["interval"]
    checks = {
        "learners": (config["learners"], scoring.learners(settings)),
        "learner_seeds": (config["learner_seeds"], scoring.seeds(settings)),
        "feature_sets": (sorted(all_sets(config)), sorted(scoring.feature_sets(settings))),
        "main sets inside all sets": (set(main_sets(config)) <= set(all_sets(config)), True),
        "references": (reference_names(config), scoring.references(settings)),
        "ladder_schemes": (config["ladder_schemes"], list(ladder["schemes"])),
        "ladder diagnostic_only": (ladder["diagnostic_only"], True),
        "random split seeds": (
            config["schemes"]["random_5_fold"]["split_seeds"],
            inference.ladder_seeds(settings),
        ),
        "targets": (sorted(config["targets"]), sorted(sp.headline_targets(settings))),
        "bootstrap resamples": (interval["resamples"], boot["resamples"]),
        "bootstrap confidence_level": (interval["confidence_level"], boot["confidence_level"]),
        "bootstrap seed": (interval["seed"], boot["seed"]),
        "bootstrap unit": (interval["unit"], settings["bootstrap"]["main"]["unit"]),
        "bootstrap kind": (interval["kind"], settings["bootstrap"]["interval"]),
        "clear_gain_label": (interval["clear_gain_label"], False),
        "floors": (config["floors"], "none"),
        "n_eff versions": (config["n_eff"]["versions"], inference.N_EFF_VERSIONS[:1]),
    }
    problems = [
        f"{name}: config {found!r}, registered {expected!r}"
        for name, (found, expected) in checks.items()
        if found != expected
    ]
    metrics.min_rows(settings, amendments)
    primary = settings["inference"]["comparisons"]["primary"]
    for name in (GAIN_INFLATION, MEAN_DELTA_INFLATION):
        comparison = config["inflation"]["statistics"][name]["comparison"]
        if comparison != primary:
            problems.append(f"{name} comparison {comparison} is not the registered {primary}")
    if primary.split(inference.COMPARISON_SEPARATOR)[1] != config["references"]["relative"]:
        problems.append(f"the primary comparison {primary} is not against the relative reference")
    if config["aggregation"]["min_rows_rule"] != "same_as_headline":
        problems.append("aggregation.min_rows_rule must be same_as_headline")
    return problems


def check_registration(config: dict, settings: dict, amendments: dict) -> None:
    problems = registration_problems(config, settings, amendments)
    if problems:
        raise LadderConfigError("; ".join(problems))


def check_target(data: LadderTarget, config: dict, settings: dict) -> None:
    index = data.rows.index
    if not index.is_unique:
        raise LadderAlignmentError(f"{data.target}: held-out rows are not unique")
    expected_keys = set(all_scheme_keys(config))
    if set(data.schemes) != expected_keys:
        raise LadderAlignmentError(f"{data.target}: schemes {sorted(data.schemes)} differ")
    expected_models = {
        (learner, name) for learner in config["learners"] for name in all_sets(config)
    }
    for key, scheme in data.schemes.items():
        if set(scheme.models) != expected_models:
            raise LadderAlignmentError(f"{data.target} {key}: learner and set pairs differ")
        if not scheme.folds.index.equals(index) or scheme.folds.isna().any():
            raise LadderAlignmentError(f"{data.target} {key}: fold labels do not line up")
        for name, by_seed in scheme.models.items():
            if not by_seed.index.equals(index) or list(by_seed.columns) != scoring.seeds(settings):
                raise LadderAlignmentError(f"{data.target} {key} {name}: rows or seeds differ")
            if not np.isfinite(by_seed.to_numpy(dtype=float)).all():
                raise LadderAlignmentError(f"{data.target} {key} {name}: non-finite predictions")


def error_frame(data: LadderTarget, key: tuple, learner: str, config: dict) -> pd.DataFrame:
    scheme = data.schemes[key]
    frame = data.rows[[sp.SITE, sp.DATE, GROUP, OBSERVED]].copy()
    frame[YEAR] = scheme.folds.astype(str)
    observed = data.rows[OBSERVED]
    for name in all_sets(config):
        errors = scoring.squared_errors(observed, scheme.models[(learner, name)])
        frame[name] = scoring.equiv_pred_for_squared_error(observed, errors)
    return frame


def row_labels(target: str, learner: str, key: tuple) -> dict:
    scheme, split_seed = key
    return {"target": target, "learner": learner, "scheme": scheme, "split_seed": split_seed}


def mean_included_delta(scores: pd.DataFrame) -> float:
    counted = metrics.included(scores)
    if counted.empty:
        return float("nan")
    return float(counted["delta"].mean())


def scheme_scores(
    data: LadderTarget, key: tuple, learner: str, config: dict, settings: dict, amendments: dict
) -> tuple[list[pd.DataFrame], list[dict]]:
    frame = error_frame(data, key, learner, config)
    parts, summaries = [], []
    for model, reference in model_reference_pairs(config):
        summary = metrics.skill_summary(frame, model, reference, settings, amendments)
        scores = summary["group_scores"]
        parts.append(
            scores.assign(**row_labels(data.target, learner, key), role=set_role(config, model))
        )
        mean_delta = mean_included_delta(scores)
        summaries.append(
            {
                **row_labels(data.target, learner, key),
                "role": set_role(config, model),
                **scoring.flat(summary),
                "mean_delta": mean_delta,
                "gain": inference.gain(mean_delta),
            }
        )
    return parts, summaries


def n_eff_groups(data: LadderTarget, settings: dict, gate_settings: dict) -> pd.DataFrame:
    frame = data.rows[[sp.SITE, sp.DATE, GROUP]]
    stations = inference.station_n_eff(frame, data.rows[OBSERVED_RAW], gate_settings)
    groups = inference.group_n_eff(stations, settings)
    version = inference.N_EFF_VERSIONS[0]
    return groups.assign(target=data.target, version=version)


def with_n_eff(scores: pd.DataFrame, n_eff: pd.DataFrame) -> pd.DataFrame:
    shown = n_eff[["target", GROUP, "n_eff", "flag_low_n_eff"]]
    return scores.merge(shown, on=["target", GROUP], how="left", validate="many_to_one")


def spread_rows(summaries: pd.DataFrame, config: dict) -> pd.DataFrame:
    keys = ["target", "learner", "scheme", "model", "reference", "role"]
    seeded = summaries[summaries["split_seed"].notna()]
    rows = []
    for values, part in seeded.groupby(keys, sort=True):
        for statistic in SPREAD_STATISTICS:
            series = part.set_index("split_seed")[statistic].astype(float)
            entry = dict(zip(keys, values, strict=True)) | {"statistic": statistic}
            for seed, value in series.items():
                rows.append(
                    {**entry, SPLIT_SEED_SUMMARY: f"split_seed_{int(seed)}", "value": value}
                )
            for name, value in ((MEAN, series.mean()), (MIN, series.min()), (MAX, series.max())):
                rows.append({**entry, SPLIT_SEED_SUMMARY: name, "value": float(value)})
    return pd.DataFrame(rows)


def year_rows(
    data: LadderTarget, learner: str, config: dict, settings: dict, amendments: dict
) -> list[dict]:
    supplement = config["year_supplement"]
    key = (supplement["scheme"], None)
    frame = error_frame(data, key, learner, config)
    rows = []
    for model in all_sets(config):
        for reference in supplement["references"]:
            if model == reference:
                continue
            summary = metrics.skill_summary(frame, model, reference, settings, amendments, YEAR)
            common = {
                **row_labels(data.target, learner, key),
                "role": set_role(config, model),
                "model": model,
                "reference": reference,
            }
            for record in summary["group_scores"].to_dict("records"):
                rows.append({**common, "level": YEAR_LEVEL, **record})
            rows.append(
                {
                    **common,
                    "level": MACRO_LEVEL,
                    YEAR: MACRO_LEVEL,
                    "test_rows": summary["test_rows"],
                    "skill": summary["macro_skill"],
                    "included_years": scoring.joined(summary["included_groups"]),
                    "excluded_years": scoring.joined(summary["excluded_groups"]),
                }
            )
    return rows


@dataclass(frozen=True)
class GroupValues:
    skill: dict[str, pd.DataFrame]
    log_mse: dict[str, pd.DataFrame]
    delta: pd.DataFrame
    included: set[str]


def group_values(
    data: LadderTarget,
    scheme: str,
    learner: str,
    config: dict,
    settings: dict,
    amendments: dict,
) -> GroupValues:
    reference = config["references"]["relative"]
    absolute = config["references"]["absolute"]
    skill: dict[str, dict] = {}
    log_mse: dict[str, dict] = {}
    delta: dict = {}
    included = None
    for key in scheme_keys(config, scheme):
        frame = error_frame(data, key, learner, config)
        for name in all_sets(config):
            other = absolute if name == reference else reference
            scores = metrics.group_scores(frame, name, other, settings, amendments).set_index(GROUP)
            log_mse.setdefault(name, {})[key[1]] = np.log(scores["mse_model"])
            if name == reference:
                continue
            skill.setdefault(name, {})[key[1]] = scores["skill"]
            if name == scoring.primary_sets(settings)[0]:
                delta[key[1]] = scores["delta"]
            names = set(scores.index[scores["included"]].astype(str))
            included = names if included is None else included & names
    return GroupValues(
        {name: pd.DataFrame(values) for name, values in skill.items()},
        {name: pd.DataFrame(values) for name, values in log_mse.items()},
        pd.DataFrame(delta),
        included or set(),
    )


def bootstrap_draws(groups: int, settings: dict) -> np.ndarray:
    boot = inference.bootstrap_settings(settings)
    rng = np.random.default_rng(boot["seed"])
    return rng.integers(0, groups, size=(boot["resamples"], groups))


def interval(replicates: np.ndarray, settings: dict) -> tuple[float, float]:
    level = inference.bootstrap_settings(settings)["confidence_level"]
    return inference.percentile_interval(replicates, level)


def linear_values(
    leaky: pd.DataFrame, less: pd.DataFrame, groups: list[str], sign: float
) -> np.ndarray:
    less_values = less.loc[groups].iloc[:, 0].to_numpy()
    return sign * (leaky.loc[groups].to_numpy() - less_values[:, None])


def gain_of_means(deltas: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(deltas.mean(axis=-2))


@dataclass(frozen=True)
class PairResult:
    statistic: str
    model: str
    per_seed: np.ndarray
    replicates: np.ndarray


def linear_result(statistic: str, model: str, per_group_seed: np.ndarray, settings) -> PairResult:
    if not len(per_group_seed):
        empty = np.full(per_group_seed.shape[1], np.nan)
        return PairResult(statistic, model, empty, np.array([]))
    averaged = per_group_seed.mean(axis=1)
    replicates = inference.group_bootstrap_replicates(averaged, settings)
    return PairResult(statistic, model, per_group_seed.mean(axis=0), replicates)


def gain_result(
    leaky: pd.DataFrame, less: pd.DataFrame, groups: list[str], settings: dict
) -> PairResult:
    model = scoring.primary_sets(settings)[0]
    if not groups:
        return PairResult(GAIN_INFLATION, model, np.full(leaky.shape[1], np.nan), np.array([]))
    draws = bootstrap_draws(len(groups), settings)
    leaky_values = leaky.loc[groups].to_numpy()
    less_values = less.loc[groups].iloc[:, 0].to_numpy()
    per_seed = gain_of_means(leaky_values) - gain_of_means(less_values[:, None])
    resampled_leaky = leaky_values[draws]
    resampled_less = less_values[draws][:, :, None]
    replicates = (gain_of_means(resampled_leaky) - gain_of_means(resampled_less)).mean(axis=1)
    return PairResult(GAIN_INFLATION, model, per_seed, replicates)


def pair_results(
    leaky: GroupValues, less: GroupValues, groups: list[str], settings: dict, config: dict
) -> list[PairResult]:
    results = []
    for name in leaky.skill:
        values = linear_values(leaky.skill[name], less.skill[name], groups, 1.0)
        results.append(linear_result(SKILL_INFLATION, name, values, settings))
    values = linear_values(leaky.delta, less.delta, groups, -1.0)
    model = scoring.primary_sets(settings)[0]
    results.append(linear_result(MEAN_DELTA_INFLATION, model, values, settings))
    results.append(gain_result(leaky.delta, less.delta, groups, settings))
    for name in all_sets(config):
        values = linear_values(leaky.log_mse[name], less.log_mse[name], groups, -1.0)
        results.append(linear_result(SAME_SET_RATIO, name, values, settings))
    return results


def statistic_reference(statistic: str, config: dict) -> str:
    if statistic == SAME_SET_RATIO:
        return "same_set"
    return config["references"]["relative"]


def statistic_role(statistic: str, model: str, config: dict) -> str:
    registered = config["inflation"]["statistics"][statistic]["role"]
    if registered == SUPPLEMENT:
        return SUPPLEMENT
    return set_role(config, model)


def result_rows(result: PairResult, seeds: list, common: dict, config: dict, settings) -> list:
    entry = {
        **common,
        "statistic": result.statistic,
        "model": result.model,
        "reference": statistic_reference(result.statistic, config),
        "role": statistic_role(result.statistic, result.model, config),
        "additivity_claimed": config["inflation"]["statistics"][result.statistic][
            "additivity_claimed"
        ],
    }
    lower, upper = (np.nan, np.nan)
    if len(result.replicates):
        lower, upper = interval(result.replicates, settings)
    rows = []
    bounds = {"interval_lower": lower, "interval_upper": upper}
    if seeds == [None]:
        value = float(result.per_seed[0])
        return [{**entry, SPLIT_SEED_SUMMARY: SINGLE_SPLIT, "value": value, **bounds}]
    for seed, value in zip(seeds, result.per_seed, strict=True):
        rows.append({**entry, SPLIT_SEED_SUMMARY: f"split_seed_{seed}", "value": float(value)})
    summaries = ((MEAN, np.mean), (MIN, np.min), (MAX, np.max))
    for name, function in summaries:
        row = {**entry, SPLIT_SEED_SUMMARY: name, "value": float(function(result.per_seed))}
        if name == MEAN:
            row.update(bounds)
        rows.append(row)
    return rows


def decomposition_rows(
    data: LadderTarget,
    learner: str,
    ladder: str,
    values: dict[str, GroupValues],
    config: dict,
    settings: dict,
) -> tuple[list[dict], dict]:
    inflation = config["inflation"]
    components = inflation["decompositions"][ladder]
    schemes = sorted(
        {
            inflation["pairs"][pair][side]
            for pair in components.values()
            for side in ("leaky", "less_leaky")
        }
    )
    groups = sorted(set.intersection(*(values[scheme].included for scheme in schemes)))
    counts = {
        "target": data.target,
        "learner": learner,
        "decomposition": ladder,
        **{f"groups_included_{scheme}": len(values[scheme].included) for scheme in schemes},
        "groups_intersection": len(groups),
    }
    rows = []
    for component in COMPONENTS:
        pair = components[component]
        sides = inflation["pairs"][pair]
        leaky, less = sides["leaky"], sides["less_leaky"]
        seeds = [seed for _, seed in scheme_keys(config, leaky)]
        common = {
            "target": data.target,
            "learner": learner,
            "decomposition": ladder,
            "component": component,
            "pair": pair,
            "leaky": leaky,
            "less_leaky": less,
            "groups_intersection": len(groups),
            "included_groups": scoring.joined(groups),
        }
        for result in pair_results(values[leaky], values[less], groups, settings, config):
            rows += result_rows(result, seeds, common, config, settings)
    return with_additivity(rows), counts


def with_additivity(rows: list[dict]) -> list[dict]:
    values = {
        (row["component"], row["statistic"], row["model"], row[SPLIT_SEED_SUMMARY]): row["value"]
        for row in rows
    }
    for row in rows:
        if row["component"] != "total":
            continue
        tuning = values.get(("tuning", row["statistic"], row["model"], SINGLE_SPLIT))
        split = values.get(("split", row["statistic"], row["model"], row[SPLIT_SEED_SUMMARY]))
        residual = np.nan
        if tuning is not None and split is not None:
            residual = row["value"] - tuning - split
        row["additivity_residual"] = residual
    return rows


def tuning_split_rows(
    data: LadderTarget, learner: str, config: dict, settings: dict, amendments: dict
) -> tuple[list[dict], list[dict]]:
    schemes = list(config["schemes"])
    values = {
        scheme: group_values(data, scheme, learner, config, settings, amendments)
        for scheme in schemes
    }
    rows, counts = [], []
    for ladder in config["ladder_schemes"]:
        found, count = decomposition_rows(data, learner, ladder, values, config, settings)
        rows += found
        counts.append(count)
    return rows, counts


def score_target(
    data: LadderTarget,
    config: dict,
    settings: dict,
    amendments: dict,
    gate_settings: dict,
    progress: scoring.Progress | None = None,
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    check_target(data, config, settings)
    group_parts, summaries, years, inflation, counts = [], [], [], [], []
    for learner in config["learners"]:
        for key in all_scheme_keys(config):
            parts, found = scheme_scores(data, key, learner, config, settings, amendments)
            group_parts += parts
            summaries += found
        years += year_rows(data, learner, config, settings, amendments)
        rows, found_counts = tuning_split_rows(data, learner, config, settings, amendments)
        inflation += rows
        counts += found_counts
        if progress is not None:
            progress.step()
    n_eff = n_eff_groups(data, settings, gate_settings)
    summary_frame = pd.DataFrame(summaries)
    tables = {
        GROUP_SCORES: with_n_eff(pd.concat(group_parts, ignore_index=True), n_eff),
        SKILL_SUMMARY: summary_frame,
        SPLIT_SEED_SPREAD: spread_rows(summary_frame, config),
        INFLATION: pd.DataFrame(inflation),
        YEAR_SUPPLEMENT: pd.DataFrame(years),
        N_EFF: n_eff,
    }
    return tables, counts


def labelled(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    result = table.assign(status=config["status_label"])
    if "split_seed" in result.columns:
        result["split_seed"] = result["split_seed"].astype("Int64")
    return result


def score_targets(
    datas: list[LadderTarget], config: dict, settings: dict, amendments: dict, gate_settings: dict
) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    check_registration(config, settings, amendments)
    am.require(config["aggregation"]["floors_scored"], False, "aggregation.floors_scored")
    steps = len(datas) * len(config["learners"])
    per_target, counts = [], []
    with scoring.Progress("ladder scoring", steps) as progress:
        for data in datas:
            tables, found = score_target(
                data, config, settings, amendments, gate_settings, progress
            )
            per_target.append(tables)
            counts += found
    names = [GROUP_SCORES, SKILL_SUMMARY, SPLIT_SEED_SPREAD, INFLATION, YEAR_SUPPLEMENT, N_EFF]
    tables = {
        name: labelled(pd.concat([part[name] for part in per_target], ignore_index=True), config)
        for name in names
    }
    return tables, counts


def count_lines(counts: list[dict]) -> list[str]:
    lines = []
    for entry in counts:
        included = ", ".join(
            f"{name.removeprefix('groups_included_')} {value}"
            for name, value in entry.items()
            if name.startswith("groups_included_")
        )
        lines.append(
            f"decomposition {entry['target']} {entry['learner']} {entry['decomposition']}: "
            f"groups included {included}; intersection {entry['groups_intersection']}"
        )
    return lines
