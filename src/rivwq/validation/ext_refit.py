from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TextIO

import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import budget, scoring
from rivwq.validation import ext_config as ec
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_learners as rl
from rivwq.validation import runner_memory as rmem
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_jobs import JobRequest, JobResult, StopRunError
from rivwq.validation.runner_unit import REFIT_ONLY, Unit

CODE_ROOT = rp.REPO_ROOT
EXTENSION_JOB = "extension_refit"
PHASE = "extension"
INNER_FOLD = "inner_fold"
ID_SEPARATOR = rp.ID_SEPARATOR


class RefitError(StopRunError):
    pass


class RunNotFinishedError(guards.GuardError):
    pass


def unit_id(package: str, target: str, learner: str, feature_set: str, fold: str) -> str:
    return ID_SEPARATOR.join([f"ext_{package}", target, learner, feature_set, fold])


def refit_unit(
    package: str, feature_set: str, source: Unit, inner_folds: int, seeds: int, n_features: int
) -> Unit:
    fits = seeds * max(inner_folds, 1)
    return Unit(
        unit_id(package, source.target, source.learner, feature_set, source.fold),
        REFIT_ONLY,
        PHASE,
        source.target,
        source.learner,
        feature_set,
        rp.HEADLINE,
        source.fold,
        package,
        rp.HEADLINE,
        None,
        inner_folds,
        fits,
        source.rows,
        source.size_role,
        source.size_origin,
        n_features,
        float(fits),
    )


@dataclass(frozen=True)
class RefitJob:
    sources: rd.Sources
    repo_root: Path
    data_units: dict[str, Unit]
    hyperparameters: dict[str, dict]
    best_key: str
    predictions_name: str
    package: str
    inner: bool
    descriptors: pd.DataFrame | None = None
    name: str = EXTENSION_JOB
    kinds: frozenset[str] = frozenset({REFIT_ONLY})
    requires_clean_repo: bool = True
    reads_real_data: bool = True
    preload_modules: tuple[str, ...] = field(default=())

    def output_names(self, unit: Unit) -> tuple[str, ...]:
        return (self.predictions_name,)

    def features(self, data: md.UnitData) -> pd.DataFrame:
        if self.descriptors is None:
            return data.features
        sites = data.ids[sp.SITE].astype(str)
        added = self.descriptors.reindex(sites.to_numpy()).set_axis(data.features.index)
        if added.isna().any().any():
            missing = sorted(set(sites[added.isna().any(axis=1).to_numpy()]))
            raise RefitError(f"stations without descriptors: {missing}")
        return pd.concat([data.features, added], axis=1)

    def run(self, request: JobRequest) -> JobResult:
        started = time.monotonic()
        unit = request.unit
        inputs = rp.load_inputs(self.repo_root)
        source = self.data_units[unit.unit_id]
        data = md.load_unit_data(source, self.sources, inputs)
        entry = self.hyperparameters[unit.unit_id]
        params = lj.frozen_hyperparameters(entry, self.best_key)[self.best_key]
        fixed = rm.fixed_parameters(inputs, unit.learner)
        features = self.features(data)
        parts, folds = [], []
        for fold in data.folds:
            for seed in request.seeds:
                predicted = rl.fit_predict(
                    unit.learner,
                    fixed,
                    params,
                    int(seed),
                    features.loc[fold.train],
                    data.values.loc[fold.train].to_numpy(),
                    features.loc[fold.test],
                )
                frame = rm.prediction_frame(unit, data, fold.test, int(seed), predicted)
                if self.inner:
                    frame[INNER_FOLD] = fold.name
                parts.append(frame)
            folds.append(rm.fold_counts(fold))
        frame = pd.concat(parts, ignore_index=True)
        summary = {
            "unit_id": unit.unit_id,
            "kind": unit.kind,
            "package": self.package,
            "data_unit": source.unit_id,
            "seeds": [int(seed) for seed in request.seeds],
            "hyperparameters_from": entry["bo_unit"],
            "hyperparameters_file_sha256": entry["sha256"],
            "hyperparameters": params,
            "features": list(features.columns),
            "target_scale": data.scale,
            "split_files": data.split_files,
            "prediction_columns": list(frame.columns),
            "duration_seconds": round(time.monotonic() - started, 3),
            "peak_resident_memory_mib": rm.peak_memory_mib(),
        }
        if self.inner:
            summary["inner_folds"] = len(folds)
            summary["inner_fold_rows"] = folds
        else:
            summary["train_rows"] = folds[0]["train_rows"]
            summary["test_rows"] = folds[0]["test_rows"]
        return JobResult({self.predictions_name: rm.parquet_bytes(frame)}, summary)


class UnitWatcher:
    def __init__(self, path: Path, total: int, poll: float, label: str, stream: TextIO | None):
        self.path = path
        self.poll = poll
        self.progress = scoring.Progress(label, total, stream)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def done_units(self) -> int:
        try:
            return int(json.loads(self.path.read_text(encoding="utf-8"))["units_done"])
        except (OSError, ValueError, KeyError):
            return self.progress.done

    def catch_up(self) -> None:
        while self.progress.done < min(self.done_units(), self.progress.total):
            self.progress.step()

    def watch(self) -> None:
        while not self.stopped.wait(self.poll):
            self.catch_up()

    def __enter__(self) -> UnitWatcher:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stopped.set()
        self.thread.join()
        self.catch_up()
        self.progress.__exit__(*exc)


def worker_counts(units: list[Unit], count: int) -> dict[str, int]:
    return {learner: int(count) for learner in sorted({unit.learner for unit in units})}


@dataclass(frozen=True)
class Session:
    repo_root: Path
    run_dir: Path
    run_id: str
    runner: dict
    workers: int
    resume: bool
    extra: dict
    show_progress: bool = True
    memory_reader: Callable[[], int] | None = None
    stream: TextIO | None = None


def execute(session: Session, units: list[Unit], job: RefitJob, seeds: list[int]) -> dict:
    runner = session.runner
    files = runner["files"]
    run_dir = session.run_dir
    workers = worker_counts(units, session.workers)
    frozen_files = guards.check_frozen_files(CODE_ROOT, runner["frozen_files"])
    git_state = primary_module.git_state(session.repo_root)
    budget.limit_threads()
    with guards.RunLock(run_dir / files["lock"]):
        memory_guard = rmem.memory_guard(runner, session.memory_reader)
        record = engine.session_record(
            CODE_ROOT, runner, job, workers, {"job": job.name}, frozen_files, git_state
        )
        record["config_sha256"][ec.CONFIG_NAME] = primary_module.file_sha256(
            CODE_ROOT / ec.CONFIG_NAME
        )
        record["stop_rule"] = None
        record["memory_guard"] = memory_guard.describe()
        record["extension"] = {
            **session.extra,
            "workers": session.workers,
            "resume": session.resume,
        }
        manifest = engine.start_manifest(
            run_dir, runner, session.run_id, rp.plan_hash(units), record, session.resume
        )
        rp.plan_frame(units).to_csv(run_dir / files["plan"], index=False)
        previous = engine.read_json(run_dir / files["progress"])
        state = {
            "run_id": session.run_id,
            "status": engine.RUNNING,
            "started_at": record["started_at"],
            "started_monotonic": time.monotonic(),
            "elapsed_before": previous.get("elapsed_seconds_all_sessions", 0.0),
        }
        watcher = contextlib.nullcontext()
        if session.show_progress:
            watcher = UnitWatcher(
                run_dir / files["progress"],
                len(units),
                runner["progress"]["poll_seconds"],
                f"{job.package} units",
                session.stream,
            )
        with watcher:
            outcome = engine.run_units(
                units, job, run_dir, runner, workers, seeds, state, None, False, None, memory_guard
            )
        engine.end_manifest(run_dir, runner, manifest, outcome)
    result = {"outcome": asdict(outcome), "manifest": manifest}
    if outcome.status != engine.FINISHED:
        raise RunNotFinishedError(
            f"the {job.package} refits ended with status {outcome.status!r}; finished units are "
            "kept; resume the same run with --resume"
        )
    return result


def refit_job(
    sources: rd.Sources,
    repo_root: Path,
    runner: dict,
    package: str,
    data_units: dict[str, Unit],
    hyperparameters: dict[str, dict],
    inner: bool,
    descriptors: pd.DataFrame | None = None,
) -> RefitJob:
    preload = (*runner["models_job"]["preload_modules"], __name__)
    return RefitJob(
        sources,
        repo_root,
        data_units,
        hyperparameters,
        runner["bo_best_key"],
        runner["models_job"]["predictions_file"],
        package,
        inner,
        descriptors,
        preload_modules=preload,
    )
