from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_jobs import JobRequest, JobResult, StopRunError, sha256_bytes
from rivwq.validation.runner_unit import REFIT_ONLY, Unit

RUNG_JOB = "rung"


class RungSourceError(StopRunError):
    pass


class RungRowsError(StopRunError):
    pass


def data_unit(unit: Unit) -> Unit:
    return dataclasses.replace(unit, scenario=rp.HEADLINE)


def frozen_hyperparameters(entry: dict, best_key: str) -> dict:
    data = Path(entry["path"]).read_bytes()
    if sha256_bytes(data) != entry["sha256"]:
        raise RungSourceError(f"{entry['path']} differs from the hash checked at the run start")
    payload = json.loads(data)
    if not isinstance(payload.get(best_key), dict):
        raise RungSourceError(f"{entry['path']} holds no {best_key}")
    return payload


@dataclass(frozen=True)
class RungJob:
    models: rm.ModelsJob
    sources: dict[str, str]
    frozen: dict[str, dict]
    expected_rows: dict[str, dict[str, dict[str, int]]]
    source_run: str
    name: str = RUNG_JOB
    kinds: frozenset[str] = frozenset({REFIT_ONLY})
    requires_clean_repo: bool = True
    reads_real_data: bool = True
    preload_modules: tuple[str, ...] = field(default=())

    def output_names(self, unit: Unit) -> tuple[str, ...]:
        return (self.models.predictions_name,)

    def check_rows(self, unit: Unit, data: md.UnitData) -> dict[str, int]:
        (fold,) = data.folds
        found = {"train_rows": int(len(fold.train)), "test_rows": int(len(fold.test))}
        expected = self.expected_rows.get(unit.target, {}).get(unit.fold)
        if expected != found:
            raise RungRowsError(
                f"{unit.unit_id}: rows {found} differ from the headline refit rows {expected}"
            )
        return found

    def run(self, request: JobRequest) -> JobResult:
        started = time.monotonic()
        unit = request.unit
        models = self.models
        if models.overrides is not None:
            md.assert_not_real_tables(models.sources, models.repo_root)
        bo_id = self.sources[unit.unit_id]
        dependency = frozen_hyperparameters(self.frozen[bo_id], models.best_key)
        inputs = rp.load_inputs(models.repo_root)
        data = md.load_unit_data(data_unit(unit), models.sources, inputs)
        self.check_rows(unit, data)
        refit_request = JobRequest(unit, dependency, request.seeds)
        files, summary = rm.run_refit(models, refit_request, data, inputs)
        summary.update(
            {
                "unit_id": unit.unit_id,
                "kind": unit.kind,
                "scenario": unit.scenario,
                "hyperparameters_from": bo_id,
                "hyperparameters_source_run": self.source_run,
                "hyperparameters_file_sha256": self.frozen[bo_id]["sha256"],
                "target_scale": data.scale,
                "split_files": data.split_files,
                "duration_seconds": round(time.monotonic() - started, 3),
                "peak_resident_memory_mib": rm.peak_memory_mib(),
                "synthetic_overrides": models.overrides is not None,
            }
        )
        return JobResult(files, summary)


def rung_job(
    settings: dict,
    sources,
    repo_root: Path,
    hyperparameter_sources: dict[str, str],
    frozen: dict[str, dict],
    expected_rows: dict,
    source_run: str,
    overrides: rm.SyntheticOverrides | None = None,
) -> RungJob:
    models = rm.models_job(settings, sources, repo_root, overrides)
    preload = (*models.preload_modules, __name__)
    return RungJob(
        models,
        hyperparameter_sources,
        frozen,
        expected_rows,
        source_run,
        preload_modules=preload,
    )
