from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_unit import REFIT_ONLY, Unit

CONFIG_PATH = rp.REPO_ROOT / "config" / "ladder_rung.yaml"
CONFIG_NAME = "config/ladder_rung.yaml"


class RungConfigError(RuntimeError):
    pass


def load_rung_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def frozen_bo_id(rung: dict, target: str, learner: str, feature_set: str) -> str:
    pattern = rung["hyperparameter_source"]["unit_pattern"]
    return pattern.format(target=target, learner=learner, feature_set=feature_set)


def headline_refit_id(rung: dict, target: str, learner: str, feature_set: str, fold: str) -> str:
    pattern = rung["headline_rows_source"]["unit_pattern"]
    return pattern.format(target=target, learner=learner, feature_set=feature_set, fold=fold)


def split_file_name(rung: dict, target: str) -> str:
    source = rung["fold_source"]
    return source["split_file_pattern"].format(scheme=source["scheme"], target=target)


def target_problems(rung: dict, inputs: dict) -> list[str]:
    problems = []
    frozen = inputs["models"]["bo_runs"][rp.FROZEN]["targets"]
    ladder_rule = inputs["models"]["refit_only"]["rules"][rp.LADDER_RULE]
    ladder_targets = rp.rule_targets(inputs, ladder_rule)
    for target in rung["targets"]:
        if target not in frozen:
            problems.append(f"{target} has no frozen BO in config/models.yaml")
        if target not in ladder_targets:
            problems.append(f"{target} is not a registered ladder target")
        if target not in rung["fold_source"]["folds"]:
            problems.append(f"{target} has no fold count in the config")
    return problems


def registered_problems(rung: dict, inputs: dict) -> list[str]:
    problems = target_problems(rung, inputs)
    if problems:
        return problems
    if rung["learners"] != rp.learners(inputs):
        problems.append(f"learners {rung['learners']} differ from {rp.learners(inputs)}")
    if rung["feature_sets"] != rp.bo_sets(inputs):
        problems.append(f"feature sets {rung['feature_sets']} differ from {rp.bo_sets(inputs)}")
    if rung["seeds"] != rp.seeds(inputs):
        problems.append(f"seeds {rung['seeds']} differ from {rp.seeds(inputs)}")
    headline_scheme = inputs["settings"]["splits"]["headline"]["scheme"]
    if rung["fold_source"]["scheme"] != headline_scheme:
        problems.append(f"fold scheme {rung['fold_source']['scheme']} is not {headline_scheme}")
    if rung["fold_source"]["scenario"] != rp.HEADLINE:
        problems.append(f"fold source {rung['fold_source']['scenario']} is not {rp.HEADLINE}")
    for target in rung["targets"]:
        folds = len(rp.headline_folds(inputs, target))
        configured = rung["fold_source"]["folds"][target]
        if configured != folds:
            problems.append(f"{target}: {folds} headline folds, config says {configured}")
        expected = rp.frozen_bo_id(inputs, target, rung["learners"][0], rung["feature_sets"][0])
        if frozen_bo_id(rung, target, rung["learners"][0], rung["feature_sets"][0]) != expected:
            problems.append(f"hyperparameter source pattern does not give {expected}")
    if rung["scenario"].startswith(f"{rp.LADDER_RULE}_") or rung["scenario"] == rp.HEADLINE:
        problems.append(f"scenario {rung['scenario']} collides with a runner scenario")
    if rung["kind"] != REFIT_ONLY:
        problems.append(f"kind {rung['kind']} is not {REFIT_ONLY}")
    if rung["headline_unit"] or rung["floor_units"]:
        problems.append("the rung has no headline unit and no floor unit")
    if rung["run_id"] == rung["hyperparameter_source"]["run_id"]:
        problems.append("the rung run id equals the source run id")
    return problems


def check_rung_config(rung: dict, inputs: dict) -> None:
    problems = registered_problems(rung, inputs)
    if problems:
        raise RungConfigError("; ".join(problems))


def rung_unit(rung: dict, inputs: dict, target: str, learner: str, feature_set: str, fold: str):
    return rp.model_unit(
        inputs,
        REFIT_ONLY,
        rung["phase"],
        target,
        learner,
        feature_set,
        rung["scenario"],
        fold,
        rung["scenario"],
        rp.FROZEN,
        None,
        0,
        rung["size_role"],
    )


def rung_units(rung: dict, inputs: dict) -> list[Unit]:
    units = []
    for learner in rung["learners"]:
        for target in rung["targets"]:
            for feature_set in rung["feature_sets"]:
                for fold in rp.headline_folds(inputs, target):
                    units.append(rung_unit(rung, inputs, target, learner, feature_set, fold))
    return units


def hyperparameter_sources(rung: dict, units: list[Unit]) -> dict[str, str]:
    return {
        unit.unit_id: frozen_bo_id(rung, unit.target, unit.learner, unit.feature_set)
        for unit in units
    }


def needed_bo_ids(rung: dict, units: list[Unit]) -> list[str]:
    return sorted(set(hyperparameter_sources(rung, units).values()))


def count_problems(rung: dict, units: list[Unit]) -> list[str]:
    problems = []
    if len({unit.unit_id for unit in units}) != len(units):
        problems.append("unit ids are not unique")
    if len(units) != rung["expected_units"]:
        problems.append(f"{len(units)} units, config expects {rung['expected_units']}")
    for target, expected in rung["expected_units_per_target"].items():
        found = sum(1 for unit in units if unit.target == target)
        if found != expected:
            problems.append(f"{target}: {found} units, config expects {expected}")
    return problems


def rung_records(rung: dict, units: list[Unit]) -> dict:
    return {
        "rung": rung["rung"],
        "decision": rung["decision"],
        "scenario": rung["scenario"],
        "headline_unit": rung["headline_unit"],
        "floor_units": rung["floor_units"],
        "tuning": rung["tuning"],
        "fold_source": rung["fold_source"],
        "hyperparameter_source_run": rung["hyperparameter_source"]["run_id"],
        "hyperparameter_sources": hyperparameter_sources(rung, units),
        "frozen_bo_units": needed_bo_ids(rung, units),
        "expected_test_rows": rung["expected_test_rows"],
        "run_id": rung["run_id"],
    }


def build_rung_plan(rung: dict, inputs: dict) -> rp.Plan:
    check_rung_config(rung, inputs)
    units = rung_units(rung, inputs)
    problems = count_problems(rung, units)
    if problems:
        raise RungConfigError("; ".join(problems))
    plan = rp.Plan(
        units,
        rung_records(rung, units),
        list(rung["learners"]),
        list(rung["seeds"]),
        [rung["phase"]],
        list(rung["targets"]),
    )
    ordered = rp.ordered(units, plan)
    return rp.Plan(ordered, plan.records, plan.learners, plan.seeds, plan.phases, plan.targets)


def count_table(units: list[Unit]) -> pd.DataFrame:
    frame = rp.plan_frame(units)
    grouped = frame.groupby(["target", "learner", "feature_set"], sort=False).agg(
        units=("unit_id", "size"), folds=("fold", "nunique"), fits=("fits", "sum")
    )
    return grouped.reset_index()


def plan_text(plan: rp.Plan) -> str:
    units = plan.units
    by_target = pd.Series([unit.target for unit in units]).value_counts(sort=False)
    lines = [
        f"{len(units)} rung units ({plan.records['scenario']}), plan hash "
        f"{rp.plan_hash(units)[:12]}",
        "units per target: " + ", ".join(f"{name} {count}" for name, count in by_target.items()),
        f"model fits: {sum(unit.fits for unit in units)} (learner seeds {plan.seeds})",
        f"hyperparameters: frozen BO of run {plan.records['hyperparameter_source_run']}, "
        f"{len(plan.records['frozen_bo_units'])} units, no tuning",
        "headline unit: no; floor units: no",
        "",
        count_table(units).to_string(index=False),
    ]
    return "\n".join(lines)


def write_plan(plan: rp.Plan, out_dir: Path, files: dict) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "plan": out_dir / files["plan"],
        "plan_counts": out_dir / files["plan_counts"],
        "plan_records": out_dir / files["plan_records"],
    }
    rp.plan_frame(plan.units).to_csv(paths["plan"], index=False)
    count_table(plan.units).to_csv(paths["plan_counts"], index=False)
    records = {**plan.records, "plan_hash": rp.plan_hash(plan.units), "units": len(plan.units)}
    paths["plan_records"].write_text(json.dumps(records, indent=2), encoding="utf-8")
    return paths
