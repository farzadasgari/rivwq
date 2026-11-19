from __future__ import annotations

import hashlib
import json
import os
import signal
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import threadpoolctl

from rivwq.validation.runner_unit import BO, REFIT, REFIT_ONLY, Unit

TEMPORARY_SUFFIX = ".tmp"
FAILURE_FILE = "_failure.json"
DUMMY = "dummy"


class UnitOutputError(RuntimeError):
    pass


class StopRunError(RuntimeError):
    pass


@dataclass(frozen=True)
class JobRequest:
    unit: Unit
    dependency: dict | None
    seeds: tuple[int, ...]


@dataclass(frozen=True)
class JobResult:
    files: dict[str, bytes]
    summary: dict


class Job(Protocol):
    name: str
    kinds: frozenset[str]
    requires_clean_repo: bool
    reads_real_data: bool

    def output_names(self, unit: Unit) -> tuple[str, ...]: ...

    def run(self, request: JobRequest) -> JobResult: ...


@dataclass(frozen=True)
class DummyJob:
    seconds_per_planned_second: float
    max_seconds_per_unit: float
    best_name: str
    trial_name: str
    best_key: str
    name: str = DUMMY
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY})
    requires_clean_repo: bool = False
    reads_real_data: bool = False

    def output_names(self, unit: Unit) -> tuple[str, ...]:
        if unit.kind == BO:
            return (self.best_name, self.trial_name)
        return ("dummy_predictions.csv",)

    def sleep_seconds(self, unit: Unit) -> float:
        return min(unit.planned_cost * self.seconds_per_planned_second, self.max_seconds_per_unit)

    def run(self, request: JobRequest) -> JobResult:
        unit = request.unit
        time.sleep(self.sleep_seconds(unit))
        summary = {"dummy": True, "unit_id": unit.unit_id, "kind": unit.kind}
        if unit.kind == BO:
            lines = [
                json.dumps({"dummy": True, "inner_fold_number": number})
                for number in range(unit.inner_folds)
            ]
            best = {"dummy": True, self.best_key: {"dummy_parameter": 0}}
            files = {
                self.best_name: json_bytes(best),
                self.trial_name: ("\n".join(lines) + "\n").encode(),
            }
            return JobResult(files, summary)
        summary["hyperparameters_from"] = unit.depends_on
        summary["dependency_best_params"] = (request.dependency or {}).get(self.best_key)
        rows = ["seed,dummy"] + [f"{seed},0" for seed in request.seeds]
        return JobResult({"dummy_predictions.csv": ("\n".join(rows) + "\n").encode()}, summary)


def job_registry(settings: dict, extra_jobs: tuple = ()) -> dict[str, Job]:
    dummy = settings["dummy_job"]
    job = DummyJob(
        dummy["seconds_per_planned_second"],
        dummy["max_seconds_per_unit"],
        settings["files"]["bo_best_hyperparameters"],
        settings["files"]["bo_trial_log"],
        settings["bo_best_key"],
    )
    registry = {DUMMY: job}
    for extra in extra_jobs:
        if extra.name in registry:
            raise ValueError(f"job {extra.name} is registered twice")
        registry[extra.name] = extra
    return registry


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True, default=str).encode("utf-8")


def fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_atomic(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}{TEMPORARY_SUFFIX}")
    with open(temporary, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fsync_directory(path.parent)


def execute_unit(job: Job, request: JobRequest, unit_dir: str, summary_name: str) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    directory = Path(unit_dir)
    try:
        threadpoolctl.threadpool_limits(1)
        result = job.run(request)
        expected = set(job.output_names(request.unit))
        if set(result.files) != expected:
            raise UnitOutputError(f"returned {sorted(result.files)}, declared {sorted(expected)}")
        for name, data in result.files.items():
            write_atomic(directory / name, data)
        write_atomic(directory / summary_name, json_bytes(result.summary))
    except Exception as error:
        failure = {
            "error": repr(error),
            "traceback": traceback.format_exc(),
            "stop_run": isinstance(error, StopRunError),
        }
        write_atomic(directory / FAILURE_FILE, json_bytes(failure))
        os._exit(1)
