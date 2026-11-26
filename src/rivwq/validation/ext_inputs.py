from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import ext_config as ec
from rivwq.validation import ext_guards as eg
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_scoring_inputs as lsi
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, REFIT, REFIT_ONLY, Unit

GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
OBSERVED_RAW = scoring.OBSERVED_RAW
KEY = scoring.KEY
ROW_INDEX = sp.ROW_INDEX


class ExtensionInputError(eg.guards.GuardError):
    pass


@dataclass(frozen=True)
class Context:
    paths: ec.ExtensionPaths
    sources: rd.Sources
    inputs: dict
    config: dict
    values: dict
    plan_units: tuple

    def settings(self) -> dict:
        return self.inputs["settings"]

    def runner(self) -> dict:
        return self.inputs["runner"]

    def seeds(self) -> list[int]:
        return ec.learner_seeds(self.values)

    def learners(self) -> list[str]:
        return list(self.config["common"]["learners"])


def headline_unit(ctx: Context, kind: str, target: str, learner: str, name: str, fold: str):
    scenario = rp.HEADLINE
    found = [
        unit
        for unit in ctx.plan_units
        if unit.kind == kind
        and unit.scenario == scenario
        and unit.target == target
        and unit.learner == learner
        and unit.feature_set == name
        and unit.fold == fold
    ]
    if len(found) != 1:
        raise ExtensionInputError(f"{len(found)} {kind} units for {target} {learner} {name} {fold}")
    return found[0]


def scheme_unit(ctx: Context, scenario: str, target: str, learner: str, name: str, fold: str):
    found = [
        unit
        for unit in ctx.plan_units
        if unit.kind == REFIT_ONLY
        and unit.scenario == scenario
        and unit.target == target
        and unit.learner == learner
        and unit.feature_set == name
        and unit.fold == fold
    ]
    if len(found) != 1:
        raise ExtensionInputError(f"{len(found)} units for {scenario} {target} {learner} {name}")
    return found[0]


def headline_folds(ctx: Context, target: str) -> list[str]:
    return rp.headline_folds(ctx.inputs, target)


def scheme_folds(ctx: Context, scenario: str, target: str) -> list[str]:
    folds = {
        unit.fold
        for unit in ctx.plan_units
        if unit.kind == REFIT_ONLY and unit.scenario == scenario and unit.target == target
    }
    return sorted(folds)


def fold_unit(ctx: Context, scenario: str, target: str, fold: str) -> Unit:
    first = ctx.learners()[0]
    if scenario == rp.HEADLINE:
        return headline_unit(ctx, REFIT, target, first, "Full", fold)
    return scheme_unit(ctx, scenario, target, first, "Full", fold)


def comparator_unit(ctx: Context, scenario: str, target: str, learner: str, name: str, fold: str):
    if scenario == rp.HEADLINE:
        return headline_unit(ctx, REFIT, target, learner, name, fold)
    return scheme_unit(ctx, scenario, target, learner, name, fold)


def load_fold(ctx: Context, unit: Unit) -> md.UnitData:
    rules = ctx.runner()["forbidden_inputs"]
    with eg.ExtensionReadGuard(ctx.config, rules, ctx.paths.repo_root):
        return md.load_unit_data(unit, ctx.sources, ctx.inputs)


def held_out_frame(
    data: md.UnitData, rows: np.ndarray, raw: pd.Series | None = None
) -> pd.DataFrame:
    frame = data.ids.loc[rows].copy()
    frame[OBSERVED] = data.values.loc[rows].to_numpy(dtype=float)
    if raw is not None:
        frame[OBSERVED_RAW] = raw.loc[rows].to_numpy(dtype=float)
    frame.index.name = ROW_INDEX
    return frame.reset_index()


def raw_values(ctx: Context) -> pd.Series:
    rules = ctx.runner()["forbidden_inputs"]
    with eg.ExtensionReadGuard(ctx.config, rules, ctx.paths.repo_root):
        return sinp.target_values(ctx.sources, ctx.inputs)


def verified_summary(run_dir: Path, unit: Unit, runner: dict) -> dict:
    summary = engine.verify_unit(engine.unit_directory(run_dir, runner, unit.unit_id), runner)
    if summary is None:
        raise ExtensionInputError(f"{unit.unit_id}: a file differs from its done-marker hash")
    return summary


def unit_predictions(
    ctx: Context, run_dir: Path, unit: Unit, rows: pd.DataFrame, group_is_fold: bool
) -> pd.DataFrame:
    runner = ctx.runner()
    summary = verified_summary(run_dir, unit, runner)
    path = sinp.predictions_path(run_dir, unit, runner)
    with eg.ExtensionReadGuard(ctx.config, runner["forbidden_inputs"], ctx.paths.repo_root):
        predictions = lsi.read_predictions(run_dir, unit, ctx.inputs)
    context = {
        "seeds": ctx.seeds(),
        "scale": ctx.settings()["targets"][unit.target]["scale"],
        "group_is_fold": group_is_fold,
    }
    problems = lsi.unit_problems(unit, predictions, rows, summary, context)
    if problems:
        raise ExtensionInputError(f"{path.parent.name}: {problems}")
    return lsi.by_seed(predictions, rows, ctx.seeds())


def seed_rule_prediction(observed: pd.Series, by_seed: pd.DataFrame) -> pd.Series:
    return scoring.equiv_pred_for_squared_error(observed, scoring.squared_errors(observed, by_seed))


def bo_entry(ctx: Context, unit: Unit) -> dict:
    runner = ctx.runner()
    if unit.kind != BO:
        raise ExtensionInputError(f"{unit.unit_id} is not a BO unit")
    unit_dir = engine.unit_directory(ctx.paths.models_run_dir, runner, unit.unit_id)
    marker, _ = lg.marked_summary(unit_dir, unit.unit_id, runner)
    verified_summary(ctx.paths.models_run_dir, unit, runner)
    name = runner["files"]["bo_best_hyperparameters"]
    if name not in marker["files"]:
        raise ExtensionInputError(f"{unit.unit_id}: the marker lists no {name}")
    return {"path": str(unit_dir / name), "sha256": marker["files"][name], "bo_unit": unit.unit_id}


def status(config: dict, out_of_time: bool = False) -> dict:
    return ec.status_columns(config, out_of_time)


def with_status(frame: pd.DataFrame, config: dict, out_of_time: bool = False) -> pd.DataFrame:
    return frame.assign(**status(config, out_of_time))
