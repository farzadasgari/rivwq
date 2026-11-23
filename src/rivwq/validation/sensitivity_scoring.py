from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rivwq.validation import inference, label, metrics, scoring
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp

CONFIG_NAME = "config/sensitivity_scoring.yaml"
CONFIG_PATH = rp.REPO_ROOT / CONFIG_NAME
GATE_A_NAME = "config/gate_a.yaml"
GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
OBSERVED_RAW = scoring.OBSERVED_RAW
FOLD = "fold"
GROUP_LABEL = "group"
GROUP_COLUMN = "group_column"
SPLIT = "split"
R0 = "r0"
VARIANT = "variant"
CV_GROUP_NAME = "cv_group_name"
STATION_SET = "identical_held_out_station_set"
HEADLINE_HYPERPARAMETERS = "headline"
FROZEN_HYPERPARAMETERS = "frozen"
PRIMARY_ROLE = "primary"
SECONDARY_ROLE = "secondary"
VERSUS_FULL = "versus_full"
VERSUS_R = "versus_r"
HEADLINE_DIFFERENT_ROWS = "headline_different_rows"
SAME_ROWS = "same rows"
GROUP_SCORES = "group_scores"
SKILL_SUMMARY = "skill_summary"
COMPARISONS = "comparisons"
JACKKNIFE = "jackknife"
RULE_OUTCOMES = "rule_outcomes"
HEADLINE_COMPARISON = "headline_comparison"
N_EFF = "n_eff"
QUARTER_BLOCK_INTERVALS = "quarter_block_intervals"
SCENARIO_TABLES = [
    GROUP_SCORES,
    SKILL_SUMMARY,
    COMPARISONS,
    JACKKNIFE,
    RULE_OUTCOMES,
    HEADLINE_COMPARISON,
    N_EFF,
]
RENAMED_LABEL_KEYS = {
    "label": "rule_outcome",
    "robustness_label": "robustness_rule_outcome",
    "sensitivity_label": "threshold_sensitivity_rule_outcome",
}
LABELS_FILE = "labels.csv"


class SensitivityConfigError(ValueError):
    pass


class SensitivityAlignmentError(ValueError):
    pass


@dataclass(frozen=True)
class ScenarioData:
    scenario: str
    target: str
    rows: pd.DataFrame
    group: str
    models: dict[tuple[str, str], pd.DataFrame]
    floors: dict[str, pd.Series]
    frozen_groups: tuple[str, ...] = ()


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_gate_a(repo_root: Path = rp.REPO_ROOT) -> dict:
    with open(repo_root / GATE_A_NAME, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def scenario_settings(config: dict, scenario: str) -> dict:
    return config["scenarios"][scenario]


def scenario_names(config: dict, kind: str | None = None) -> list[str]:
    return [
        name for name, item in config["scenarios"].items() if kind is None or item["kind"] == kind
    ]


def plan_scenarios(config: dict) -> dict[str, str]:
    return {item["plan_scenario"]: name for name, item in config["scenarios"].items()}


def fchl_plan_scenarios(config: dict) -> dict[str, str]:
    return {item["plan_scenario"]: name for name, item in config["fchl"]["schemes"].items()}


def reference_names(config: dict) -> list[str]:
    references = config["references"]
    return [references["relative"], references["absolute"]]


def primary_pair(config: dict) -> tuple[str, str]:
    return inference.comparison_sets(config["comparisons"]["primary"])


def expected_split_scenarios(settings: dict) -> dict[str, str]:
    rules = settings["splits"]["sensitivities"]
    names = {
        "same_date_exclusion": sp.CV_GROUP,
        "training_weights": sp.CV_GROUP,
    }
    for group in rules["without_cv_groups"]:
        names[f"without_cv_groups_{group}"] = sp.CV_GROUP
    for station in rules["with_stations"]:
        names[f"with_stations_{station}"] = sp.CV_GROUP
    for station in rules["without_stations"]:
        names[f"without_stations_{station}"] = sp.CV_GROUP
    for grouping in rules["groupings"]:
        names[f"grouping_{grouping}"] = sp.GROUPING_FIELDS[grouping]
    return names


def scenario_problems(config: dict, inputs: dict) -> list[str]:
    settings, registry = inputs["settings"], inputs["registry"]
    problems = []
    split = {
        item["plan_scenario"]: item["group_column"]
        for item in config["scenarios"].values()
        if item["kind"] == SPLIT
    }
    if split != expected_split_scenarios(settings):
        problems.append(f"split scenarios {split} differ from validation.yaml")
    for name, item in config["scenarios"].items():
        for set_name in item["sets"]:
            if set_name not in registry:
                problems.append(f"{name}: set {set_name} is not in the feature registry")
            elif registry[set_name].rows_rule != item["rows_rule"]:
                problems.append(f"{name}: set {set_name} uses rows {registry[set_name].rows_rule}")
        if item["kind"] == SPLIT and item["sets"] != config["feature_sets"]:
            problems.append(f"{name}: sets differ from feature_sets")
        if item["kind"] == R0 and sorted(item["label_names"].values()) != sorted(
            primary_pair(config)
        ):
            problems.append(f"{name}: label names must map to the primary comparison sets")
        if item["kind"] == VARIANT and item["compared_with"] != list(primary_pair(config)):
            problems.append(f"{name}: compared_with must be the primary comparison sets")
    return problems


def regime_problems(config: dict, settings: dict, gate_a_settings: dict) -> list[str]:
    regimes = config["regimes"]
    frozen = settings["metrics"]["regimes"]
    gate = gate_a_settings["regime"]
    checks = {
        "regime target": (regimes["target"], metrics.TURBIDITY),
        "regime sets": (
            regimes["sets"],
            list(inference.comparison_sets(settings["inference"]["comparisons"]["primary"])),
        ),
        "regime threshold": (float(regimes["threshold_fnu"]), float(frozen["threshold_fnu"])),
        "regime threshold gate_a": (
            float(regimes["threshold_fnu"]),
            float(gate["turbidity_threshold_fnu"]),
        ),
        "regime rows per side": (regimes["min_rows_per_side"], gate["min_pooled_rows"]),
        "regime sides": (regimes["sides"], frozen["sides"]),
        "regime interval": ("group_level_bootstrap", frozen["interval"]),
        "regime bootstrap unit": (regimes["bootstrap"]["unit"], frozen_unit(settings)),
        "regime deciles": (regimes["deciles"]["bins"], frozen["quantile_bins"]),
        "regime decile edges": (regimes["deciles"]["edges_from"], frozen["quantile_edges_from"]),
        "regime r2": (regimes["r2_reported"], frozen["r2_reported"]),
        "regime at threshold": (regimes["at_threshold"], regimes["sides"][-1]),
    }
    return [
        f"{name}: config {found!r}, frozen settings {expected!r}"
        for name, (found, expected) in checks.items()
        if found != expected
    ]


def frozen_unit(settings: dict) -> str:
    return settings["bootstrap"]["main"]["unit"]


def settings_problems(config: dict, inputs: dict, gate_a_settings: dict) -> list[str]:
    settings, amendments = inputs["settings"], inputs["amendments"]
    boot = inference.bootstrap_settings(settings)
    interval = config["bootstrap"]
    checks = {
        "targets": (sorted(config["targets"]), sorted(sp.headline_targets(settings))),
        "learners": (config["learners"], scoring.learners(settings)),
        "learner_seeds": (config["learner_seeds"], scoring.seeds(settings)),
        "feature_sets": (sorted(config["feature_sets"]), sorted(scoring.feature_sets(settings))),
        "references": (reference_names(config), scoring.references(settings)),
        "primary comparison": (
            config["comparisons"]["primary"],
            settings["inference"]["comparisons"]["primary"],
        ),
        "secondary comparisons": (
            config["comparisons"]["secondary"],
            settings["inference"]["comparisons"]["secondary_no_label"],
        ),
        "min rows": (config["min_rows"]["rows"], metrics.min_rows(settings, amendments)),
        "bootstrap resamples": (interval["resamples"], boot["resamples"]),
        "bootstrap confidence_level": (interval["confidence_level"], boot["confidence_level"]),
        "bootstrap seed": (interval["seed"], boot["seed"]),
        "bootstrap unit": (interval["unit"], frozen_unit(settings)),
        "bootstrap kind": (interval["kind"], settings["bootstrap"]["interval"]),
        "n_eff versions": (config["n_eff"]["versions"], inference.N_EFF_VERSIONS[:1]),
        "quarter blocks": (
            config["quarter_blocks"]["block_months"],
            amendments["block_bootstrap"]["sensitivity_block_month_lists"],
        ),
        "quarter block comparison": (
            config["quarter_blocks"]["comparison"],
            settings["inference"]["comparisons"]["primary"],
        ),
        "fchl schemes": (
            sorted(config["fchl"]["schemes"]),
            sorted(settings["splits"]["fchl"]["schemes"]),
        ),
        "fchl label": (config["fchl"]["label"], "none"),
        "fchl label assigned": (settings["label"]["fchl_label_assigned"], False),
        "rule outcome changes the headline label": (
            config["rule_outcome"]["changes_headline_label"],
            False,
        ),
        "rule outcome writes labels.csv": (
            config["rule_outcome"]["file_named_labels_csv_written"],
            False,
        ),
        "labels.csv among the outputs": (LABELS_FILE in config["outputs"].values(), False),
        "dn flag rule may equal the headline": (
            inputs["models"]["refit_only"]["rules"]["dn_flag_exclusion"]["may_equal_headline"],
            True,
        ),
        "dn flag refusal threshold": (
            config["dn_flag_exclusion"]["refuse_when_flagged_full_rows_above"],
            0,
        ),
    }
    problems = [
        f"{name}: config {found!r}, frozen settings {expected!r}"
        for name, (found, expected) in checks.items()
        if found != expected
    ]
    return (
        problems
        + scenario_problems(config, inputs)
        + regime_problems(config, settings, gate_a_settings)
    )


def check_settings(config: dict, inputs: dict, gate_a_settings: dict) -> None:
    problems = settings_problems(config, inputs, gate_a_settings)
    if problems:
        raise SensitivityConfigError("; ".join(problems))


def check_data(data: ScenarioData, names: list[str], learners: list[str], seeds: list) -> None:
    index = data.rows.index
    if not index.is_unique:
        raise SensitivityAlignmentError(f"{data.scenario} {data.target}: rows are not unique")
    if data.group not in data.rows.columns or data.rows[data.group].isna().any():
        raise SensitivityAlignmentError(f"{data.scenario} {data.target}: no {data.group} labels")
    expected = {(learner, name) for learner in learners for name in names}
    if set(data.models) != expected:
        raise SensitivityAlignmentError(
            f"{data.scenario} {data.target}: models {sorted(data.models)} differ from the config"
        )
    for key, by_seed in data.models.items():
        if not by_seed.index.equals(index) or list(by_seed.columns) != list(seeds):
            raise SensitivityAlignmentError(f"{data.scenario} {data.target} {key}: rows or seeds")
        if not np.isfinite(by_seed.to_numpy(dtype=float)).all():
            raise SensitivityAlignmentError(f"{data.scenario} {data.target} {key}: non-finite")
    for name, prediction in data.floors.items():
        if not prediction.index.equals(index):
            raise SensitivityAlignmentError(f"{data.scenario} {data.target} {name}: floor rows")
        if not np.isfinite(prediction.to_numpy(dtype=float)).all():
            raise SensitivityAlignmentError(f"{data.scenario} {data.target} {name}: non-finite")


def frame_columns(data: ScenarioData) -> list[str]:
    return list(dict.fromkeys([sp.SITE, sp.DATE, GROUP, data.group, OBSERVED]))


def error_frame(data: ScenarioData, learner: str, names: list[str]) -> pd.DataFrame:
    frame = data.rows[frame_columns(data)].copy()
    observed = data.rows[OBSERVED]
    for name in names:
        errors = scoring.squared_errors(observed, data.models[(learner, name)])
        frame[name] = scoring.equiv_pred_for_squared_error(observed, errors)
    for name, prediction in data.floors.items():
        errors = (prediction - observed) ** 2
        frame[name] = scoring.equiv_pred_for_squared_error(observed, errors)
    return frame


def row_labels(data: ScenarioData, learner: str | None) -> dict:
    return {
        "scenario": data.scenario,
        "target": data.target,
        "learner": learner,
        GROUP_COLUMN: data.group,
    }


def hyperparameter_flags(groups: pd.Series, data: ScenarioData) -> np.ndarray:
    return np.where(
        groups.astype(str).isin(data.frozen_groups),
        FROZEN_HYPERPARAMETERS,
        HEADLINE_HYPERPARAMETERS,
    )


def normalised(table: pd.DataFrame, data: ScenarioData, learner: str | None) -> pd.DataFrame:
    result = table.rename(columns={data.group: GROUP_LABEL})
    if data.group != GROUP and GROUP in result.columns:
        result = result.drop(columns=GROUP)
    result = result.assign(**row_labels(data, learner))
    result["hyperparameters"] = hyperparameter_flags(result[GROUP_LABEL], data)
    return result


def summary_record(data: ScenarioData, learner: str, summary: dict) -> dict:
    return {**row_labels(data, learner), **scoring.flat(summary)}


def comparison_record(data: ScenarioData, learner: str, role: str, result: dict, config) -> dict:
    return {
        **row_labels(data, learner),
        "role": role,
        "delta_definition": config["delta_definition"],
        "groups_with_frozen_hyperparameters": scoring.joined(sorted(data.frozen_groups)),
        **scoring.flat(result),
    }


def jackknife_rows(data: ScenarioData, learner: str, role: str, result: dict) -> pd.DataFrame:
    jackknife = result["jackknife"]
    return pd.DataFrame(
        {
            **row_labels(data, learner),
            "role": role,
            "comparison": result["comparison"],
            GROUP_LABEL: jackknife.index.astype(str).to_numpy(),
            jackknife.name: jackknife.to_numpy(),
        }
    )


@dataclass
class Collected:
    group_scores: list
    skill_summary: list
    comparisons: list
    jackknife: list
    rule_outcomes: list
    headline_comparison: list
    n_eff: list

    @classmethod
    def empty(cls) -> Collected:
        return cls([], [], [], [], [], [], [])


def add_skill(
    collected: Collected,
    data: ScenarioData,
    frame: pd.DataFrame,
    learner: str,
    pairs: list[tuple[str, str]],
    context: dict,
) -> None:
    settings, amendments = context["settings"], context["amendments"]
    for model, reference in pairs:
        summary = metrics.skill_summary(frame, model, reference, settings, amendments, data.group)
        collected.group_scores.append(normalised(summary["group_scores"], data, learner))
        collected.skill_summary.append(summary_record(data, learner, summary))


def add_comparison(
    collected: Collected, data: ScenarioData, learner: str, role: str, result: dict, config
) -> None:
    collected.comparisons.append(comparison_record(data, learner, role, result, config))
    collected.jackknife.append(jackknife_rows(data, learner, role, result))


def model_reference_pairs(names: list[str], config: dict) -> list[tuple[str, str]]:
    return [
        (model, reference)
        for model in names
        for reference in reference_names(config)
        if model != reference
    ]


def split_scenario(collected: Collected, data: ScenarioData, context: dict) -> None:
    config, settings, amendments = context["config"], context["settings"], context["amendments"]
    names = scenario_settings(config, data.scenario)["sets"]
    for learner in config["learners"]:
        frame = error_frame(data, learner, names)
        add_skill(collected, data, frame, learner, model_reference_pairs(names, config), context)
        primary = inference.primary_comparison(frame, settings, amendments, data.group)
        add_comparison(collected, data, learner, PRIMARY_ROLE, primary, config)
        secondary = inference.secondary_comparisons(frame, settings, amendments, data.group)
        for result in secondary.values():
            add_comparison(collected, data, learner, SECONDARY_ROLE, result, config)


def r0_sets(config: dict, scenario: str) -> tuple[str, str]:
    names = scenario_settings(config, scenario)["label_names"]
    renamed = {value: key for key, value in names.items()}
    model, reference = primary_pair(config)
    return renamed[model], renamed[reference]


def r0_scenario(collected: Collected, data: ScenarioData, context: dict) -> None:
    config, settings, amendments = context["config"], context["settings"], context["amendments"]
    model, reference = r0_sets(config, data.scenario)
    for learner in config["learners"]:
        frame = error_frame(data, learner, [model, reference])
        add_skill(collected, data, frame, learner, [(model, reference)], context)
        result = inference.compare(frame, model, reference, settings, amendments, data.group)
        add_comparison(collected, data, learner, PRIMARY_ROLE, result, config)
        headline = context["headlines"][data.target]
        head_model, head_reference = primary_pair(config)
        head_frame = error_frame(headline, learner, [head_model, head_reference])
        flagged = inference.compare(head_frame, head_model, head_reference, settings, amendments)
        record = comparison_record(headline, learner, HEADLINE_DIFFERENT_ROWS, flagged, config)
        record["scenario"] = data.scenario
        record["headline_flag"] = scenario_settings(config, data.scenario)["headline_flag"]
        collected.comparisons.append(record)


def variant_scenario(collected: Collected, data: ScenarioData, context: dict) -> None:
    config, settings, amendments = context["config"], context["settings"], context["amendments"]
    item = scenario_settings(config, data.scenario)
    full, relative = item["compared_with"]
    for learner in config["learners"]:
        frame = error_frame(data, learner, [*item["sets"], full, relative])
        pairs = [(name, relative) for name in item["sets"]]
        add_skill(collected, data, frame, learner, pairs, context)
        for name in item["sets"]:
            for role, reference in ((VERSUS_FULL, full), (VERSUS_R, relative)):
                result = inference.compare(frame, name, reference, settings, amendments, data.group)
                add_comparison(collected, data, learner, role, result, config)


def label_frames(data: ScenarioData, config: dict) -> dict[str, pd.DataFrame]:
    item = scenario_settings(config, data.scenario)
    if item["kind"] == R0:
        renames = dict(item["label_names"])
        names = list(renames)
    else:
        renames = {}
        names = list(primary_pair(config))
    return {
        learner: error_frame(data, learner, names).rename(columns=renames)
        for learner in config["learners"]
    }


def compared_sets(data: ScenarioData, config: dict) -> str:
    if scenario_settings(config, data.scenario)["kind"] == R0:
        model, reference = r0_sets(config, data.scenario)
        return f"{model}{inference.COMPARISON_SEPARATOR}{reference}"
    return config["comparisons"]["primary"]


def rule_outcome(data: ScenarioData, context: dict) -> dict:
    config = context["config"]
    primary, second = config["learners"]
    frames = label_frames(data, config)
    result = label.gate_b_label(
        data.target,
        frames[primary],
        frames[second],
        context["settings"],
        context["amendments"],
        group=data.group,
    )
    flat = scoring.flat(result)
    record = {RENAMED_LABEL_KEYS.get(key, key): value for key, value in flat.items()}
    return {
        "scenario": data.scenario,
        GROUP_COLUMN: data.group,
        "rule_outcome_name": config["rule_outcome"]["name"],
        "compared_sets": compared_sets(data, config),
        "changes_headline_label": config["rule_outcome"]["changes_headline_label"],
        "groups_with_frozen_hyperparameters": scoring.joined(sorted(data.frozen_groups)),
        **record,
    }


def station_sets(rows: pd.DataFrame, group: str) -> dict[str, frozenset]:
    return {
        str(name): frozenset(part[sp.SITE].astype(str))
        for name, part in rows.groupby(group, sort=True)
    }


def matched_groups(data: ScenarioData, headline: ScenarioData, config: dict) -> dict[str, str]:
    rule = scenario_settings(config, data.scenario)["headline_match"]
    mine = station_sets(data.rows, data.group)
    theirs = station_sets(headline.rows, headline.group)
    if rule == CV_GROUP_NAME:
        return {name: name for name in mine if name in theirs}
    if rule == STATION_SET:
        by_stations = {stations: name for name, stations in theirs.items()}
        return {
            name: by_stations[stations]
            for name, stations in mine.items()
            if stations in by_stations
        }
    raise SensitivityConfigError(f"{data.scenario}: unknown headline match {rule!r}")


def comparison_pairs(data: ScenarioData, config: dict) -> list[tuple[tuple, tuple]]:
    item = scenario_settings(config, data.scenario)
    if item["kind"] == R0:
        return [(r0_sets(config, data.scenario), primary_pair(config))]
    pairs = model_reference_pairs(item["sets"], config)
    return [(pair, pair) for pair in pairs]


def indexed_scores(frame, model, reference, group, context) -> pd.DataFrame:
    scores = metrics.group_scores(
        frame, model, reference, context["settings"], context["amendments"], group
    )
    return scores.set_index(scores[group].astype(str))


def headline_comparison_rows(
    data: ScenarioData, headline: ScenarioData, learner: str, context: dict
) -> list[dict]:
    config = context["config"]
    item = scenario_settings(config, data.scenario)
    mapping = matched_groups(data, headline, config)
    pairs = comparison_pairs(data, config)
    mine_frame = error_frame(data, learner, sorted({name for pair, _ in pairs for name in pair}))
    head_names = sorted({name for _, pair in pairs for name in pair})
    theirs_frame = error_frame(headline, learner, head_names)
    rows_flag = item.get("headline_flag", SAME_ROWS)
    rows = []
    for (model, reference), (head_model, head_reference) in pairs:
        mine = indexed_scores(mine_frame, model, reference, data.group, context)
        theirs = indexed_scores(theirs_frame, head_model, head_reference, GROUP, context)
        common = sorted(
            name
            for name, other in mapping.items()
            if bool(mine.loc[name, "included"]) and bool(theirs.loc[other, "included"])
        )
        others = [mapping[name] for name in common]
        values = {
            "macro_skill": (
                float(mine.loc[common, "skill"].mean()),
                float(theirs.loc[others, "skill"].mean()),
            )
        }
        if (head_model, head_reference) == primary_pair(config):
            mine_delta = float(mine.loc[common, "delta"].mean())
            theirs_delta = float(theirs.loc[others, "delta"].mean())
            values["mean_delta"] = (mine_delta, theirs_delta)
            values["gain"] = (inference.gain(mine_delta), inference.gain(theirs_delta))
        for statistic, (found, headline_value) in values.items():
            rows.append(
                {
                    **row_labels(data, learner),
                    "model": model,
                    "reference": reference,
                    "headline_model": head_model,
                    "headline_reference": head_reference,
                    "statistic": statistic,
                    "sensitivity": found,
                    "headline": headline_value,
                    "difference": found - headline_value,
                    "common_groups": len(common),
                    "common_group_names": scoring.joined(common),
                    "headline_group_names": scoring.joined(others),
                    "match_rule": item["headline_match"],
                    "headline_rows": rows_flag,
                    "interval": config["headline_comparison"]["interval"],
                }
            )
    return rows


def n_eff_table(data: ScenarioData, context: dict) -> pd.DataFrame:
    frame = data.rows[[sp.SITE, sp.DATE, data.group]]
    stations = inference.station_n_eff(
        frame, data.rows[OBSERVED_RAW], context["gate_settings"], data.group
    )
    groups = inference.group_n_eff(stations, context["settings"], data.group)
    table = normalised(groups, data, None)
    return table.assign(version=inference.N_EFF_VERSIONS[0])


def score_scenario(collected: Collected, data: ScenarioData, context: dict) -> None:
    config = context["config"]
    item = scenario_settings(config, data.scenario)
    names = list(item["sets"])
    if item["kind"] == VARIANT:
        names += item["compared_with"]
    check_data(data, names, config["learners"], config["learner_seeds"])
    kind = item["kind"]
    if kind == SPLIT:
        split_scenario(collected, data, context)
    elif kind == R0:
        r0_scenario(collected, data, context)
    elif kind == VARIANT:
        variant_scenario(collected, data, context)
    else:
        raise SensitivityConfigError(f"{data.scenario}: unknown kind {kind!r}")
    if kind in config["rule_outcome"]["kinds"]:
        collected.rule_outcomes.append(rule_outcome(data, context))
    if kind in (SPLIT, R0):
        headline = context["headlines"][data.target]
        for learner in config["learners"]:
            collected.headline_comparison += headline_comparison_rows(
                data, headline, learner, context
            )
    collected.n_eff.append(n_eff_table(data, context))


def with_n_eff(scores: pd.DataFrame, n_eff: pd.DataFrame) -> pd.DataFrame:
    keys = ["scenario", "target", GROUP_LABEL]
    shown = n_eff[[*keys, "n_eff", "flag_low_n_eff"]].copy()
    shown[GROUP_LABEL] = shown[GROUP_LABEL].astype(str)
    merged = scores.assign(**{GROUP_LABEL: scores[GROUP_LABEL].astype(str)})
    return merged.merge(shown, on=keys, how="left", validate="many_to_one")


def frame_of(parts: list) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame()
    if isinstance(parts[0], pd.DataFrame):
        return pd.concat(parts, ignore_index=True)
    return pd.DataFrame(parts)


def quarter_block_table(headlines: dict[str, ScenarioData], context: dict) -> pd.DataFrame:
    config, settings, amendments = context["config"], context["settings"], context["amendments"]
    model, reference = inference.comparison_sets(config["quarter_blocks"]["comparison"])
    parts = []
    for target in config["targets"]:
        headline = headlines[target]
        for learner in config["learners"]:
            frame = error_frame(headline, learner, [model, reference])
            intervals = inference.month_block_intervals(
                frame, model, reference, settings, amendments, sensitivity=True
            )
            parts.append(
                intervals.rename(columns={GROUP: GROUP_LABEL}).assign(
                    target=target,
                    learner=learner,
                    model=model,
                    reference=reference,
                    block_rule=amendments["block_bootstrap"]["sensitivity_blocks"],
                )
            )
    return pd.concat(parts, ignore_index=True)


def score_scenarios(
    datas: list[ScenarioData],
    headlines: dict[str, ScenarioData],
    context: dict,
    progress: scoring.Progress | None = None,
) -> dict[str, pd.DataFrame]:
    context = {**context, "headlines": headlines}
    collected = Collected.empty()
    for data in datas:
        score_scenario(collected, data, context)
        if progress is not None:
            progress.step()
    n_eff = frame_of(collected.n_eff)
    return {
        GROUP_SCORES: with_n_eff(frame_of(collected.group_scores), n_eff),
        SKILL_SUMMARY: frame_of(collected.skill_summary),
        COMPARISONS: frame_of(collected.comparisons),
        JACKKNIFE: frame_of(collected.jackknife),
        RULE_OUTCOMES: frame_of(collected.rule_outcomes),
        HEADLINE_COMPARISON: frame_of(collected.headline_comparison),
        N_EFF: n_eff,
        QUARTER_BLOCK_INTERVALS: quarter_block_table(headlines, context),
    }


def labelled(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    return table.assign(status=config["status_label"])
