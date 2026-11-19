from __future__ import annotations

import io
import json
import math
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rivwq.validation import runner_data as rd
from rivwq.validation import runner_learners as rl
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_jobs import JobRequest, JobResult, StopRunError, json_bytes
from rivwq.validation.runner_unit import BO, FLOOR, REFIT, REFIT_ONLY, Unit

MODELS = "models"
COMPLETE = "COMPLETE"
FAIL = "FAIL"
SEED = "seed"
PREDICTION = "prediction"
FOLD = "fold"
TARGET_SCALE = "target_scale"
PREDICTION_COLUMNS = [md.sp.ROW_INDEX, *md.ID_COLUMNS, FOLD, SEED, PREDICTION, TARGET_SCALE]
KIB_PER_MIB = 1024.0
PLANNED_FAILURE = "planned synthetic failure"


class TooManyFailedTrialsError(StopRunError):
    pass


class NoFinishedTrialError(StopRunError):
    pass


@dataclass(frozen=True)
class SyntheticOverrides:
    trials: int | None = None
    raise_trials: dict[str, frozenset[int]] = field(default_factory=dict)
    nan_trials: dict[str, frozenset[int]] = field(default_factory=dict)
    sleep_seconds: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelsJob:
    sources: rd.Sources
    best_name: str
    trial_name: str
    best_key: str
    predictions_name: str
    repo_root: Path = rp.REPO_ROOT
    overrides: SyntheticOverrides | None = None
    name: str = MODELS
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY, FLOOR})
    requires_clean_repo: bool = True
    reads_real_data: bool = True
    preload_modules: tuple[str, ...] = ()

    def __post_init__(self):
        if self.overrides is not None:
            md.assert_not_real_tables(self.sources, self.repo_root)

    def output_names(self, unit: Unit) -> tuple[str, ...]:
        if unit.kind == BO:
            return (self.best_name, self.trial_name)
        return (self.predictions_name,)

    def run(self, request: JobRequest) -> JobResult:
        started = time.monotonic()
        if self.overrides is not None:
            md.assert_not_real_tables(self.sources, self.repo_root)
            time.sleep(self.overrides.sleep_seconds.get(request.unit.unit_id, 0.0))
        inputs = rp.load_inputs(self.repo_root)
        data = md.load_unit_data(request.unit, self.sources, inputs)
        runner = RUNNERS[request.unit.kind]
        files, summary = runner(self, request, data, inputs)
        summary.update(
            {
                "unit_id": request.unit.unit_id,
                "kind": request.unit.kind,
                "target_scale": data.scale,
                "split_files": data.split_files,
                "duration_seconds": round(time.monotonic() - started, 3),
                "peak_resident_memory_mib": peak_memory_mib(),
                "synthetic_overrides": self.overrides is not None,
            }
        )
        return JobResult(files, summary)

    def trials(self, inputs: dict) -> int:
        if self.overrides is not None and self.overrides.trials is not None:
            return int(self.overrides.trials)
        return rp.trials(inputs)


def peak_memory_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / KIB_PER_MIB, 1)


def optimisation(inputs: dict) -> dict:
    return inputs["models"]["optimization"]


def fixed_parameters(inputs: dict, learner: str) -> dict:
    return dict(inputs["models"]["fixed_parameters"][learner])


def search_space(inputs: dict, learner: str) -> dict:
    space = inputs["models"]["search_spaces"][learner]
    if space is None:
        raise rl.LearnerError(f"{learner} has no registered search space")
    return space


def make_study(inputs: dict) -> optuna.Study:
    settings = optimisation(inputs)
    sampler = optuna.samplers.TPESampler(
        n_startup_trials=int(settings["startup_trials"]),
        seed=int(settings["seed"]),
        multivariate=bool(settings["sampler_settings"]["multivariate"]),
    )
    return optuna.create_study(
        direction=settings["direction"], sampler=sampler, pruner=optuna.pruners.NopPruner()
    )


def inner_scores(unit: Unit, data: md.UnitData, inputs: dict, params: dict) -> list[float]:
    seed = int(optimisation(inputs)["tuning_learner_seed"])
    fixed = fixed_parameters(inputs, unit.learner)
    scores = []
    for fold in data.folds:
        predicted = rl.fit_predict(
            unit.learner,
            fixed,
            params,
            seed,
            data.features.loc[fold.train],
            data.values.loc[fold.train].to_numpy(),
            data.features.loc[fold.test],
        )
        scores.append(rl.fold_mse(data.values.loc[fold.test].to_numpy(), predicted))
    return scores


def trial_record(trial: optuna.trial.FrozenTrial) -> dict:
    duration = None if trial.duration is None else round(trial.duration.total_seconds(), 6)
    objective = trial.value if trial.state == optuna.trial.TrialState.COMPLETE else None
    return {
        "number": trial.number,
        "params": trial.params,
        "objective": objective,
        "duration_seconds": duration,
        "state": trial.state.name,
        "error": trial.user_attrs.get("error"),
    }


def objective_function(job: ModelsJob, unit: Unit, data: md.UnitData, inputs: dict):
    space = search_space(inputs, unit.learner)
    overrides = job.overrides or SyntheticOverrides()

    def objective(trial: optuna.trial.Trial) -> float:
        params = rl.suggest_parameters(trial, space)
        try:
            if trial.number in overrides.raise_trials.get(unit.unit_id, frozenset()):
                raise RuntimeError(PLANNED_FAILURE)
            value = rl.equal_weight_objective(inner_scores(unit, data, inputs, params))
            if trial.number in overrides.nan_trials.get(unit.unit_id, frozenset()):
                value = float("nan")
        except Exception as error:
            trial.set_user_attr("error", repr(error))
            raise
        if not math.isfinite(value):
            trial.set_user_attr("error", f"non-finite objective {value}")
            return float("nan")
        return value

    return objective


def failure_limit_callback(limit: int):
    def stop_when_over(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        failed = sum(1 for item in study.trials if item.state == optuna.trial.TrialState.FAIL)
        if failed > limit:
            study.stop()

    return stop_when_over


def run_bo(job: ModelsJob, request: JobRequest, data: md.UnitData, inputs: dict):
    unit = request.unit
    limit = int(inputs["runner"]["models_job"]["max_failed_trials"])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = make_study(inputs)
    study.optimize(
        objective_function(job, unit, data, inputs),
        n_trials=job.trials(inputs),
        catch=(Exception,),
        callbacks=[failure_limit_callback(limit)],
    )
    records = [trial_record(trial) for trial in study.trials]
    failed = [record for record in records if record["state"] == FAIL]
    if len(failed) > limit:
        first = failed[0]["error"]
        raise TooManyFailedTrialsError(
            f"{unit.unit_id}: {len(failed)} of {len(records)} trials failed, more than {limit}; "
            f"first error: {first}"
        )
    best = rl.best_trial(records)
    if best is None:
        raise NoFinishedTrialError(f"{unit.unit_id}: no trial finished with a finite objective")
    best_payload = {
        job.best_key: best["params"],
        "best_trial_number": best["number"],
        "best_objective": best["objective"],
        "tie_rule": optimisation(inputs)["refit"]["ties"],
        "unit_id": unit.unit_id,
        "learner": unit.learner,
        "target_scale": data.scale,
        "trials": len(records),
    }
    lines = [json.dumps(record, sort_keys=True) for record in records]
    files = {
        job.best_name: json_bytes(best_payload),
        job.trial_name: ("\n".join(lines) + "\n").encode("utf-8"),
    }
    summary = {
        "rows_used": int(len(data.rows)),
        "inner_folds": len(data.folds),
        "inner_fold_rows": [fold_counts(fold) for fold in data.folds],
        "trials": len(records),
        "failed_trials": len(failed),
        "best_trial_number": best["number"],
        "trial_seconds_total": round(
            sum(record["duration_seconds"] or 0.0 for record in records), 3
        ),
    }
    return files, summary


def training_weights(unit: Unit, data: md.UnitData, train: np.ndarray, inputs: dict):
    rule = inputs["runner"]["models_job"]["training_weights"]
    if unit.rule != rule["rule"]:
        return None
    registered = inputs["settings"]["splits"]["sensitivities"]["training_weights"]
    if registered != rule["registered_as"] or registered != rl.INVERSE_GROUP_SIZE:
        raise rl.LearnerError(
            f"training weights registered as {registered}; the runner implements "
            f"{rl.INVERSE_GROUP_SIZE}"
        )
    groups = data.ids.loc[train, md.sp.CV_GROUP].reset_index(drop=True)
    return rl.inverse_group_weights(groups, float(rule["rescaled_to_mean"]))


def fold_counts(fold: md.FoldRows) -> dict:
    return {"fold": fold.name, "train_rows": int(len(fold.train)), "test_rows": int(len(fold.test))}


def prediction_frame(
    unit: Unit, data: md.UnitData, test: np.ndarray, seed: int | None, predicted: np.ndarray
) -> pd.DataFrame:
    frame = data.ids.loc[test].reset_index(drop=True)
    frame.insert(0, md.sp.ROW_INDEX, test)
    frame[FOLD] = unit.fold
    frame[SEED] = pd.array([seed] * len(test), dtype="Int64")
    frame[PREDICTION] = np.asarray(predicted, dtype=float)
    frame[TARGET_SCALE] = data.scale
    return frame[PREDICTION_COLUMNS]


def parquet_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), buffer)
    return buffer.getvalue()


def run_refit(job: ModelsJob, request: JobRequest, data: md.UnitData, inputs: dict):
    unit = request.unit
    if request.dependency is None or job.best_key not in request.dependency:
        raise rl.LearnerError(f"{unit.unit_id}: no saved hyperparameters from {unit.depends_on}")
    params = request.dependency[job.best_key]
    (fold,) = data.folds
    weights = training_weights(unit, data, fold.train, inputs)
    fixed = fixed_parameters(inputs, unit.learner)
    parts = []
    for seed in request.seeds:
        predicted = rl.fit_predict(
            unit.learner,
            fixed,
            params,
            int(seed),
            data.features.loc[fold.train],
            data.values.loc[fold.train].to_numpy(),
            data.features.loc[fold.test],
            sample_weight=weights,
        )
        parts.append(prediction_frame(unit, data, fold.test, int(seed), predicted))
    frame = pd.concat(parts, ignore_index=True)
    summary = {
        "train_rows": int(len(fold.train)),
        "test_rows": int(len(fold.test)),
        "seeds": [int(seed) for seed in request.seeds],
        "hyperparameters_from": unit.depends_on,
        "hyperparameters_run": unit.hyperparameters_run,
        "hyperparameters": params,
        "training_weights": None if weights is None else "inverse_cv_group_rows_mean_one",
        "prediction_columns": PREDICTION_COLUMNS,
    }
    return {job.predictions_name: parquet_bytes(frame)}, summary


def run_floor(job: ModelsJob, request: JobRequest, data: md.UnitData, inputs: dict):
    unit = request.unit
    (fold,) = data.folds
    predicted = rl.floor_prediction(
        unit.learner,
        data.features.loc[fold.train],
        data.values.loc[fold.train].to_numpy(),
        data.features.loc[fold.test],
    )
    frame = prediction_frame(unit, data, fold.test, None, predicted)
    summary = {
        "train_rows": int(len(fold.train)),
        "test_rows": int(len(fold.test)),
        "reference": unit.learner,
        "features": list(data.features.columns),
        "harmonic_fit": inputs["runner"]["floors"]["harmonic_fit"],
        "prediction_columns": PREDICTION_COLUMNS,
    }
    return {job.predictions_name: parquet_bytes(frame)}, summary


RUNNERS = {BO: run_bo, REFIT: run_refit, REFIT_ONLY: run_refit, FLOOR: run_floor}


def models_job(
    settings: dict,
    sources: rd.Sources,
    repo_root: Path = rp.REPO_ROOT,
    overrides: SyntheticOverrides | None = None,
) -> ModelsJob:
    files = settings["files"]
    job_settings = settings["models_job"]
    return ModelsJob(
        sources,
        files["bo_best_hyperparameters"],
        files["bo_trial_log"],
        settings["bo_best_key"],
        job_settings["predictions_file"],
        repo_root,
        overrides,
        preload_modules=tuple(job_settings["preload_modules"]),
    )
