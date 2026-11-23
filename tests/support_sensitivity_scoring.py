from __future__ import annotations

import copy
import functools
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import sensitivity_scoring as ss
from rivwq.validation import sensitivity_scoring_guards as ssg
from rivwq.validation import sensitivity_scoring_run as ssr
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from rivwq.validation.runner_unit import FLOOR
from tests import support_ladder_rung as rs
from tests import support_runner as support
from tests import support_runner_models as sm
from tests import support_scoring

ENTRY = support.REPO_ROOT / "pipeline" / "sensitivity_scoring.py"
SYNTHETIC_SEED = 20261122
SET_FACTOR = {
    "Full": 0.8,
    "O_S": 0.85,
    "O": 0.9,
    "R": 1.0,
    "S_H": 1.1,
    "S": 1.2,
    "Full_without_dlogq_24h": 0.82,
    "R_without_dlogq_24h": 1.02,
    "Full_band_means": 0.81,
    "Full_with_B1_B9": 0.79,
}
VARIANT_FACTOR = 0.9
FLOOR_NOISE = 1.3
BASE_NOISE = 0.5
LABELS_BYTES = b"target,label\nsynthetic,not read\n"
RUNS: dict = {}


@functools.cache
def config() -> dict:
    return ss.load_config()


def fresh_config() -> dict:
    return copy.deepcopy(config())


def inputs() -> dict:
    return support.inputs()


def settings() -> dict:
    return inputs()["settings"]


def amendments() -> dict:
    return inputs()["amendments"]


def runner() -> dict:
    return inputs()["runner"]


@functools.cache
def gate_a() -> dict:
    return ss.load_gate_a()


@functools.cache
def models_units() -> list:
    return ssr.build_groups(inputs(), config())[0]


@functools.cache
def groups() -> dict:
    return ssr.build_groups(inputs(), config())[1]


def needed_units() -> list:
    return [unit for name in ssg.GROUPS for unit in groups()[name]]


def write_unit(run_dir: Path, unit_id: str, files: dict[str, bytes]) -> None:
    rs.write_unit(engine.unit_directory(run_dir, runner(), unit_id), unit_id, files)


class FoldCache:
    def __init__(self, sources):
        self.sources = sources
        self.data: dict = {}

    def get(self, unit) -> md.UnitData:
        (name,) = md.split_names(unit, inputs())
        key = (name, unit.target, unit.fold, md.rows_rule(unit, inputs()), unit.kind == FLOOR)
        if key not in self.data:
            self.data[key] = md.load_unit_data(unit, self.sources, inputs())
        return self.data[key]


def noise(unit) -> float:
    if unit.kind == FLOOR:
        return FLOOR_NOISE
    return BASE_NOISE * SET_FACTOR.get(unit.feature_set, VARIANT_FACTOR)


def predictions(unit, data: md.UnitData, rng: np.random.Generator) -> pd.DataFrame:
    (fold,) = data.folds
    center = data.values.loc[fold.test].to_numpy()
    scale = noise(unit)
    if unit.kind == FLOOR:
        noisy = center + rng.normal(0.0, scale, len(center))
        return rm.prediction_frame(unit, data, fold.test, None, noisy)
    parts = [
        rm.prediction_frame(
            unit, data, fold.test, seed, center + rng.normal(0.0, scale, len(center))
        )
        for seed in scoring.seeds(settings())
    ]
    return pd.concat(parts, ignore_index=True)


def summary_bytes(unit, data: md.UnitData) -> bytes:
    (fold,) = data.folds
    summary = {
        "unit_id": unit.unit_id,
        "kind": unit.kind,
        "train_rows": int(len(fold.train)),
        "test_rows": int(len(fold.test)),
    }
    if unit.kind != FLOOR:
        summary["seeds"] = scoring.seeds(settings())
    return json_bytes(summary)


def write_prediction_unit(run_dir: Path, unit, cache: FoldCache, rng) -> int:
    data = cache.get(unit)
    files = {
        runner()["models_job"]["predictions_file"]: rm.parquet_bytes(predictions(unit, data, rng)),
        runner()["files"]["summary"]: summary_bytes(unit, data),
    }
    write_unit(run_dir, unit.unit_id, files)
    return len(data.folds[0].test)


def write_frozen(run_dir: Path, rows_used: dict) -> None:
    files = runner()["files"]
    for unit in groups()[ssg.FROZEN_BO]:
        best = {runner()["bo_best_key"]: rs.BEST_PARAMS[unit.learner], "best_trial_number": 0}
        summary = {"rows_used": rows_used[unit.target], "kind": "bo", "unit_id": unit.unit_id}
        write_unit(
            run_dir,
            unit.unit_id,
            {
                files["bo_best_hyperparameters"]: json_bytes(best),
                files["bo_trial_log"]: b'{"number": 0}\n',
                files["summary"]: json_bytes(summary),
            },
        )


def status_files(run_dir: Path, units: list, run_id: str, head: str = "synthetic") -> None:
    files = runner()["files"]
    rp.plan_frame(units).to_csv(run_dir / files["plan"], index=False)
    progress = {
        "status": engine.FINISHED,
        "units_done": len(units),
        "units_total": len(units),
        "units_failed": 0,
        "units_blocked": 0,
    }
    (run_dir / files["progress"]).write_bytes(json_bytes(progress))
    manifest = {
        "run_id": run_id,
        "plan_hash": rp.plan_hash(units),
        "status": engine.FINISHED,
        "config_sha256": engine.config_hashes(support.REPO_ROOT),
        "sessions": [{"git": {"head": head, "dirty": False}}],
    }
    (run_dir / files["manifest"]).write_bytes(json_bytes(manifest))


@dataclass(frozen=True)
class SyntheticRuns:
    root: Path
    models_run_dir: Path
    labels: Path
    config: dict
    sources: object

    def paths(self, out_dir: Path | None = None) -> ssr.Paths:
        return ssr.Paths(self.models_run_dir, self.sources.splits_dir, out_dir)


def first_set_rows(units: list, rows: dict) -> dict:
    totals: Counter = Counter()
    for unit in units:
        totals[(unit.scenario, unit.target, unit.learner, unit.feature_set)] += rows[unit.unit_id]
    result: dict = {}
    for (scenario, target, _, _), total in totals.items():
        result.setdefault((scenario, target), total)
    return result


def synthetic_config(rows: dict, labels: Path) -> dict:
    found = fresh_config()
    found["inputs"]["headline_scoring"]["dir"] = str(labels.parent)
    found["inputs"]["headline_scoring"]["labels_file"] = labels.name
    found["inputs"]["headline_scoring"]["labels_sha256"] = sha256_bytes(labels.read_bytes())
    per_scenario = first_set_rows(groups()[ssg.SENSITIVITY], rows)
    for item in found["scenarios"].values():
        for target in item["targets"]:
            item["test_rows_per_set"][target] = per_scenario[(item["plan_scenario"], target)]
    headline = first_set_rows(groups()[ssg.HEADLINE_REFIT], rows)
    for target in found["targets"]:
        value = headline[(found["headline"]["plan_scenario"], target)]
        found["headline"]["test_rows_per_set"][target] = value
        found["frozen_bo"]["rows_used"][target] = value
    fchl = first_set_rows(groups()[ssg.FCHL_REFIT], rows)
    found["fchl"]["test_rows_per_set"] = next(iter(fchl.values()))
    return found


def build_runs(root: Path, sources) -> SyntheticRuns:
    rng = np.random.default_rng(SYNTHETIC_SEED)
    cache = FoldCache(sources)
    models_dir = root / "runs" / "models_v1"
    models_dir.mkdir(parents=True)
    rows = {}
    for name in ssg.PREDICTION_GROUPS:
        for unit in groups()[name]:
            rows[unit.unit_id] = write_prediction_unit(models_dir, unit, cache, rng)
    labels = root / "gate_b_scoring" / "labels.csv"
    labels.parent.mkdir(parents=True)
    labels.write_bytes(LABELS_BYTES)
    found = synthetic_config(rows, labels)
    write_frozen(models_dir, found["frozen_bo"]["rows_used"])
    status_files(models_dir, models_units(), "models_v1")
    return SyntheticRuns(root, models_dir, labels, found, sources)


def shared_runs(tmp_path_factory, sources) -> SyntheticRuns:
    key = str(sources.splits_dir)
    if key not in RUNS:
        RUNS[key] = build_runs(tmp_path_factory.mktemp("sensitivity_runs"), sources)
    return RUNS[key]


def copied_runs(runs: SyntheticRuns, root: Path) -> SyntheticRuns:
    shutil.copytree(runs.root, root)
    labels = root / runs.labels.relative_to(runs.root)
    found = copy.deepcopy(runs.config)
    found["inputs"]["headline_scoring"]["dir"] = str(labels.parent)
    return SyntheticRuns(
        root, root / runs.models_run_dir.relative_to(runs.root), labels, found, runs.sources
    )


def score(runs: SyntheticRuns, out_dir: Path, repo_root: Path = support.REPO_ROOT, **kwargs):
    return ssr.score_run(
        runs.paths(out_dir), runs.sources, runs.config, inputs(), gate_a(), repo_root, **kwargs
    )


def check_only(runs: SyntheticRuns, repo_root: Path = support.REPO_ROOT) -> dict:
    return ssr.check_only(runs.paths(), inputs(), runs.config, repo_root)


def unit_dir(run_dir: Path, unit_id: str) -> Path:
    return engine.unit_directory(run_dir, runner(), unit_id)


def unit_file(run_dir: Path, unit_id: str, name: str) -> Path:
    return unit_dir(run_dir, unit_id) / name


def rewrite_marker(run_dir: Path, unit_id: str) -> None:
    folder = unit_dir(run_dir, unit_id)
    marker_path = folder / runner()["files"]["done_marker"]
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"] = {name: sha256_bytes((folder / name).read_bytes()) for name in marker["files"]}
    marker_path.write_bytes(json_bytes(marker))


def flip_last_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))


def listing(folder: Path) -> dict[str, str]:
    return rs.listing(folder)


def scoring_repo(path: Path, tag: bool = True, annotated: bool = True, recorded=None) -> Path:
    repo = sm.clean_repo(path)
    for name in (ss.CONFIG_NAME, ss.GATE_A_NAME):
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(support.REPO_ROOT / name, target)
    (repo / ".gitignore").write_text("data/\nruns/\n", encoding="utf-8")
    support.git(repo, "add", ".")
    support.git(repo, "commit", "--quiet", "-m", "add sensitivity configs")
    if tag:
        name = config()["release"]["tag"]
        if annotated:
            digest = recorded or sha256_bytes((repo / ss.CONFIG_NAME).read_bytes())
            line = config()["release"]["message_line"].format(sha256=digest)
            support.git(repo, "tag", "-a", name, "-m", f"sensitivity scoring\n\n{line}")
        else:
            support.git(repo, "tag", name)
    return repo


def cli(*args: str, timeout: float = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ENTRY), *args],
        cwd=support.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "PYTHONPATH": str(support.REPO_ROOT / "src")},
    )


def context() -> dict:
    return {
        "config": config(),
        "settings": settings(),
        "amendments": inputs()["amendments"],
        "gate_settings": ssr.am.pointed_values(
            inputs()["amendments"]["n_eff_settings"], support.REPO_ROOT
        ),
    }


def tiny_rows(groups: dict[str, int], target: str, observed=None, sites=None) -> pd.DataFrame:
    rows = support_scoring.synthetic_rows(groups, target, observed)
    if sites is not None:
        rows[md.sp.SITE] = [sites[group](number) for group, number in tiny_numbers(rows)]
    rows.insert(0, md.sp.ROW_INDEX, np.arange(len(rows), dtype="int64"))
    rows[ss.FOLD] = rows[ss.GROUP]
    return rows


def tiny_numbers(rows: pd.DataFrame) -> list[tuple[str, int]]:
    counters: Counter = Counter()
    result = []
    for group in rows[ss.GROUP]:
        result.append((group, counters[group]))
        counters[group] += 1
    return result


def constant_errors(rows: pd.DataFrame, magnitude) -> pd.DataFrame:
    signs = np.where(np.arange(len(rows)) % 2 == 0, 1.0, -1.0)
    sizes = np.array([magnitude(group) for group in rows[ss.GROUP]], dtype=float)
    observed = rows[ss.OBSERVED].to_numpy()
    seeds = scoring.seeds(settings())
    return pd.DataFrame({seed: observed + signs * sizes for seed in seeds}, index=rows.index)


def tiny_data(
    scenario: str,
    rows: pd.DataFrame,
    magnitudes: dict,
    group: str = ss.GROUP,
    frozen: tuple = (),
    floors: dict | None = None,
) -> ss.ScenarioData:
    models = {}
    for learner in config()["learners"]:
        for name, magnitude in magnitudes.items():
            size = magnitude if callable(magnitude) else (lambda _, value=magnitude: value)
            models[(learner, name)] = constant_errors(rows, size)
    floor_frames = {
        name: rows[ss.OBSERVED] + np.where(np.arange(len(rows)) % 2 == 0, value, -value)
        for name, value in (floors or {}).items()
    }
    target = rows[md.sp.TARGET].iloc[0]
    return ss.ScenarioData(scenario, target, rows, group, models, floor_frames, frozen)


SCORED: dict = {}


def shared_score(runs: SyntheticRuns, tmp_path_factory) -> tuple[Path, dict]:
    key = str(runs.root)
    if key not in SCORED:
        out_dir = tmp_path_factory.mktemp("sensitivity_scored") / "out"
        SCORED[key] = (out_dir, score(runs, out_dir))
    return SCORED[key]
