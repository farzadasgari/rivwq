from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_jobs as jobs
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import REFIT
from tests import support_runner as support
from tests.support_scoring import runner, settings, synthetic_rows

SYNTHETIC_SEED = 20261120
NOISE = {"Full": 0.3, "R": 0.5, "training_mean": 0.8, "linear_harmonic_regression_on_S": 0.7}
OTHER_NOISE = 0.6


def unit_for(kind: str, learner: str, target: str, feature_set: str, fold: str):
    for unit in support.plan().units:
        fields = (unit.kind, unit.learner, unit.target, unit.feature_set, unit.scenario, unit.fold)
        if fields == (kind, learner, target, feature_set, rp.HEADLINE, fold):
            return unit
    raise LookupError(f"no {kind} {learner} {target} {feature_set} {fold}")


def expected_frame(target: str, fold: str, count: int) -> pd.DataFrame:
    rows = synthetic_rows({fold: count}, target)
    rows.insert(0, sp.ROW_INDEX, np.arange(100, 100 + count, dtype="int64"))
    return rows


def prediction_rows(expected: pd.DataFrame, fold: str, seeds: list, scale: str) -> pd.DataFrame:
    parts = []
    for seed in seeds:
        part = expected[[sp.ROW_INDEX, *md.ID_COLUMNS]].copy()
        part[rm.FOLD] = fold
        part[rm.SEED] = pd.array([seed] * len(part), dtype="Int64")
        part[rm.PREDICTION] = 0.5
        part[rm.TARGET_SCALE] = scale
        parts.append(part)
    return pd.concat(parts, ignore_index=True)[rm.PREDICTION_COLUMNS]


def write_unit(run_dir: Path, unit, frame: pd.DataFrame, test_rows: int) -> None:
    files = runner()["files"]
    unit_dir = engine.unit_directory(run_dir, runner(), unit.unit_id)
    unit_dir.mkdir(parents=True, exist_ok=True)
    contents = {
        runner()["models_job"]["predictions_file"]: rm.parquet_bytes(frame),
        files["summary"]: jobs.json_bytes({"unit_id": unit.unit_id, "test_rows": test_rows}),
    }
    for name, data in contents.items():
        (unit_dir / name).write_bytes(data)
    marker = {
        "unit_id": unit.unit_id,
        "job": rm.MODELS,
        "files": {name: jobs.sha256_bytes(data) for name, data in contents.items()},
    }
    (unit_dir / files["done_marker"]).write_bytes(jobs.json_bytes(marker))


def noise_scale(unit) -> float:
    name = unit.feature_set if unit.kind == REFIT else unit.learner
    return NOISE.get(name, OTHER_NOISE)


def unit_predictions(
    unit, data, test: np.ndarray, rng: np.random.Generator, constant: float | None = None
) -> pd.DataFrame:
    center = data.values.loc[test].to_numpy()
    if constant is not None:
        center = np.full(len(test), constant)
    scale = 0.0 if constant is not None else noise_scale(unit)
    if unit.kind != REFIT:
        noisy = center + rng.normal(0.0, scale, len(test))
        return rm.prediction_frame(unit, data, test, None, noisy)
    parts = [
        rm.prediction_frame(unit, data, test, seed, center + rng.normal(0.0, scale, len(test)))
        for seed in scoring.seeds(settings())
    ]
    return pd.concat(parts, ignore_index=True)


def write_status(run_dir: Path, units: list, status: str = engine.FINISHED, **progress) -> None:
    files = runner()["files"]
    rp.plan_frame(units).to_csv(run_dir / files["plan"], index=False)
    payload = {
        "status": status,
        "units_done": len(units),
        "units_total": len(units),
        "units_failed": 0,
        "units_blocked": 0,
        **progress,
    }
    (run_dir / files["progress"]).write_bytes(jobs.json_bytes(payload))
    manifest = {
        "run_id": "synthetic",
        "plan_hash": "synthetic",
        "status": status,
        "config_sha256": engine.config_hashes(support.REPO_ROOT),
        "sessions": [{"git": {"head": "synthetic", "dirty": False}}],
    }
    (run_dir / files["manifest"]).write_bytes(jobs.json_bytes(manifest))


def write_fake_run(run_dir: Path, sources, constant: float | None = None) -> Path:
    inputs = support.inputs()
    units = support.plan().units
    scored = sinp.scored_units(units, inputs["settings"])
    rng = np.random.default_rng(SYNTHETIC_SEED)
    run_dir.mkdir(parents=True)
    for (_, _), fold_units in sorted(sinp.units_by_fold(scored).items()):
        floor = sinp.expected_rows_unit(fold_units, inputs["settings"])
        data = md.load_unit_data(floor, sources, inputs)
        (fold,) = data.folds
        for unit in fold_units:
            frame = unit_predictions(unit, data, fold.test, rng, constant)
            write_unit(run_dir, unit, frame, len(fold.test))
    write_status(run_dir, units)
    return run_dir


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
