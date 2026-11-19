from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_stop as rs
from rivwq.validation.runner_unit import BO, FLOOR, REFIT, REFIT_ONLY
from tests import support_runner as support
from tests import support_runner_jobs

FEW_TRIALS = 2
RF = "random_forest"
HGB = "hist_gradient_boosting"
FCHL_STATION = "fchl_leave_one_station_out"
ALL_WORKERS = {
    RF: 3,
    HGB: 3,
    "training_mean": 3,
    "linear_harmonic_regression_on_S": 3,
}


def write_sources(root: Path) -> rd.Sources:
    return support.write_synthetic_sources(root, support.synthetic_tables())


def overrides(**values) -> rm.SyntheticOverrides:
    return rm.SyntheticOverrides(**{"trials": FEW_TRIALS, **values})


def make_job(sources: rd.Sources, **values) -> rm.ModelsJob:
    return rm.models_job(support.settings(), sources, overrides=overrides(**values))


def find(kind: str, learner: str, target: str, scenario: str, feature_set: str, fold=None):
    for unit in support.plan().units:
        if (unit.kind, unit.learner, unit.target, unit.scenario, unit.feature_set) != (
            kind,
            learner,
            target,
            scenario,
            feature_set,
        ):
            continue
        if fold is None or unit.fold == fold:
            return unit
    raise LookupError(f"no {kind} {learner} {target} {scenario} {feature_set} {fold}")


def fchl_folds(count: int) -> list[str]:
    folds = sorted(
        {
            unit.fold
            for unit in support.plan().units
            if unit.kind == BO and unit.scenario == FCHL_STATION
        }
    )
    return folds[:count]


def fchl_plan(learners=(RF, HGB), folds: int = 2, feature_set: str = "S") -> list:
    units = []
    for learner in learners:
        for fold in fchl_folds(folds):
            units.append(find(BO, learner, "fchl", FCHL_STATION, feature_set, fold))
            units.append(find(REFIT, learner, "fchl", FCHL_STATION, feature_set, fold))
    for fold in fchl_folds(folds):
        units.append(find(FLOOR, "training_mean", "fchl", FCHL_STATION, "none", fold))
    return units


def every_kind_plan(learner: str = HGB) -> list:
    target, fold = "dissolved_oxygen", "broad"
    headline_bo = find(BO, learner, target, "headline", "S", fold)
    frozen_bo = find(BO, learner, target, "frozen", "S")
    picked = [
        headline_bo,
        find(REFIT, learner, target, "headline", "S", fold),
        find(REFIT_ONLY, learner, target, "same_date_exclusion", "S", fold),
        find(REFIT_ONLY, learner, target, "training_weights", "S", fold),
        frozen_bo,
        find(REFIT_ONLY, learner, target, "with_stations_09180500", "S", "colorado"),
        find(REFIT_ONLY, learner, target, "leakage_ladder_leave_year_out", "S", "2018"),
        find(FLOOR, "training_mean", target, "headline", "none", fold),
        find(FLOOR, "linear_harmonic_regression_on_S", target, "headline", "S", fold),
    ]
    return picked


def run(units, run_dir: Path, job, workers: int = 3, stop_after=None, stop_rule=None):
    caps = {name: workers for name in ALL_WORKERS}
    return engine.run_units(
        units,
        job,
        run_dir,
        support.settings(),
        caps,
        support.plan().seeds,
        support.run_state(run_dir.name),
        stop_after,
        False,
        stop_rule,
    )


def unit_dir(run_dir: Path, unit_id: str) -> Path:
    return engine.unit_directory(run_dir, support.settings(), unit_id)


def trial_lines(run_dir: Path, unit_id: str) -> list[dict]:
    path = unit_dir(run_dir, unit_id) / support.settings()["files"]["bo_trial_log"]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def trial_keys(run_dir: Path, unit_id: str) -> list[tuple]:
    return [
        (line["number"], line["params"], line["objective"], line["state"])
        for line in trial_lines(run_dir, unit_id)
    ]


def best_saved(run_dir: Path, unit_id: str) -> dict:
    path = unit_dir(run_dir, unit_id) / support.settings()["files"]["bo_best_hyperparameters"]
    return json.loads(path.read_text(encoding="utf-8"))


def summary(run_dir: Path, unit_id: str) -> dict:
    path = unit_dir(run_dir, unit_id) / support.settings()["files"]["summary"]
    return json.loads(path.read_text(encoding="utf-8"))


def predictions_name() -> str:
    return support.settings()["models_job"]["predictions_file"]


def prediction_hash(run_dir: Path, unit_id: str) -> str:
    data = (unit_dir(run_dir, unit_id) / predictions_name()).read_bytes()
    return hashlib.sha256(data).hexdigest()


def predictions(run_dir: Path, unit_id: str) -> pd.DataFrame:
    return pd.read_parquet(unit_dir(run_dir, unit_id) / predictions_name())


def predictions_from_bytes(data: bytes) -> pd.DataFrame:
    return pq.read_table(io.BytesIO(data)).to_pandas()


def comparable(run_dir: Path, units) -> dict:
    result = {}
    for unit in units:
        if unit.kind == BO:
            best = best_saved(run_dir, unit.unit_id)
            result[unit.unit_id] = (trial_keys(run_dir, unit.unit_id), best["best_params"])
        else:
            result[unit.unit_id] = prediction_hash(run_dir, unit.unit_id)
    return result


def clean_repo(path: Path) -> Path:
    repo = support.tagged_repo(path)
    for name in engine.CONFIG_FILES:
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(support.REPO_ROOT / name, target)
    support.git(repo, "add", "config")
    support.git(repo, "commit", "--quiet", "-m", "add runner configs")
    return repo


def stop_rule(
    reference: dict[str, float],
    factor: float = 1.5,
    workers: int = 1,
    units=None,
) -> rs.StopRule:
    chosen = units or support.plan().units
    cost = rs.bo_cost_by_learner(chosen)
    origin = {learner: "test reference" for learner in cost}
    return rs.StopRule(
        factor,
        20,
        10,
        {learner: workers for learner in cost},
        cost,
        {learner: reference[learner] for learner in cost},
        origin,
    )


def learner_sleep_job(seconds: dict[str, float]) -> support_runner_jobs.LearnerSleepJob:
    files = support.settings()["files"]
    return support_runner_jobs.LearnerSleepJob(
        files["bo_best_hyperparameters"],
        files["bo_trial_log"],
        support.settings()["bo_best_key"],
        seconds,
    )


def bo_units(learner: str, count: int) -> list:
    chosen = [
        unit
        for unit in support.plan().units
        if unit.kind == BO and unit.learner == learner and unit.target == "fchl"
    ]
    return chosen[:count]


def copied_sources(model_sources, root, modelling_frame=None, folder="matched"):
    matched = root / folder
    matched.mkdir(parents=True)
    modelling = matched / model_sources.modelling_table.name
    covariates = matched / model_sources.covariates_table.name
    if modelling_frame is None:
        shutil.copyfile(model_sources.modelling_table, modelling)
    else:
        modelling_frame.to_parquet(modelling, index=False)
    shutil.copyfile(model_sources.covariates_table, covariates)
    return dataclasses.replace(
        model_sources, modelling_table=modelling, covariates_table=covariates
    )


ADDED_STATION = "09180500"


def sources_with_missing_temperature(root: Path, missing: int | None) -> rd.Sources:
    tables = support.synthetic_tables()
    covariates = tables["covariates"]
    added = covariates.index[
        (covariates["site_no"] == ADDED_STATION) & (covariates["target"] == "dissolved_oxygen")
    ]
    chosen = added if missing is None else added[:missing]
    covariates.loc[chosen, "temp_c"] = float("nan")
    return support.write_synthetic_sources(root, tables)
