from __future__ import annotations

import copy
import functools
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import ladder_scoring as ls
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import ladder_scoring_run as lsr
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_learners as rl
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from rivwq.validation.runner_unit import FLOOR
from tests import support_ladder_rung as rs
from tests import support_runner as support
from tests import support_runner_models as sm
from tests import support_scoring

ENTRY = support.REPO_ROOT / "pipeline" / "ladder_scoring.py"
SYNTHETIC_SEED = 20261121
SCHEME_NOISE = {"headline": 0.5, "rung": 0.4, "random_5_fold": 0.25, "leave_year_out": 0.3}
SET_FACTOR = {"Full": 0.8, "O_S": 0.85, "O": 0.9, "R": 1.0, "S_H": 1.1, "S": 1.2}
FLOOR_NOISE = 0.9
FCHL_OBJECTIVE = 0.125
LABELS_BYTES = b"target,label\nsynthetic,not read\n"
RUNS: dict = {}


@functools.cache
def config() -> dict:
    return ls.load_config()


def fresh_config() -> dict:
    return copy.deepcopy(config())


def inputs() -> dict:
    return support.inputs()


def settings() -> dict:
    return inputs()["settings"]


def runner() -> dict:
    return inputs()["runner"]


@functools.cache
def groups() -> dict:
    return lsr.build_groups(inputs(), config(), rs.rung())[1]


@functools.cache
def models_units() -> list:
    return lsr.build_groups(inputs(), config(), rs.rung())[0]


def rung_commit(repo_root: Path = support.REPO_ROOT) -> str:
    return lg.tag_commit(repo_root, config()["inputs"]["rung_run"]["release_tag"])


def write_unit(run_dir: Path, unit_id: str, files: dict[str, bytes]) -> None:
    rs.write_unit(engine.unit_directory(run_dir, runner(), unit_id), unit_id, files)


def scheme_of(unit) -> str:
    if unit.kind == FLOOR:
        return "floor"
    return ls.scenario_map(config())[unit.scenario][0]


def data_unit(unit):
    if unit.scenario == config()["schemes"]["rung"]["scenario"]:
        return lj.data_unit(unit)
    if unit.kind == FLOOR:
        return unit
    return replace(unit, feature_set="Full")


class FoldCache:
    def __init__(self, sources):
        self.sources = sources
        self.data: dict = {}

    def get(self, unit) -> md.UnitData:
        source = data_unit(unit)
        key = (source.scenario, source.target, source.fold, source.kind == FLOOR)
        if key not in self.data:
            self.data[key] = md.load_unit_data(source, self.sources, inputs())
        return self.data[key]


def noise(unit) -> float:
    if unit.kind == FLOOR:
        return FLOOR_NOISE
    return SCHEME_NOISE[scheme_of(unit)] * SET_FACTOR[unit.feature_set]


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


def write_prediction_unit(run_dir: Path, unit, cache: FoldCache, rng) -> pd.DataFrame:
    data = cache.get(unit)
    frame = predictions(unit, data, rng)
    files = {
        runner()["models_job"]["predictions_file"]: rm.parquet_bytes(frame),
        runner()["files"]["summary"]: summary_bytes(unit, data),
    }
    write_unit(run_dir, unit.unit_id, files)
    return frame


def status_files(run_dir: Path, units: list, run_id: str, extra_hashes: dict, head: str) -> None:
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
        "config_sha256": {**engine.config_hashes(support.REPO_ROOT), **extra_hashes},
        "sessions": [{"git": {"head": head, "dirty": False}}],
    }
    (run_dir / files["manifest"]).write_bytes(json_bytes(manifest))


def seed_objectives(frames: dict) -> dict:
    seed = int(config()["consistency"]["learner_seed"])
    folds: dict = {}
    for unit, (frame, data) in frames.items():
        (fold,) = data.folds
        chosen = frame[frame[rm.SEED] == seed].sort_values(md.sp.ROW_INDEX)
        observed = data.values.loc[chosen[md.sp.ROW_INDEX]].to_numpy()
        score = rl.fold_mse(observed, chosen[rm.PREDICTION].to_numpy())
        key = (unit.target, unit.learner, unit.feature_set)
        folds.setdefault(key, []).append((unit.fold, score))
    return {
        key: rl.equal_weight_objective([score for _, score in sorted(values)])
        for key, values in folds.items()
    }


def write_frozen(run_dir: Path, objectives: dict, rows_used: dict, shift: float = 0.0) -> None:
    files = runner()["files"]
    for unit in groups()[lsg.FROZEN_BO]:
        objective = objectives.get((unit.target, unit.learner, unit.feature_set), FCHL_OBJECTIVE)
        best = {
            runner()["bo_best_key"]: rs.BEST_PARAMS[unit.learner],
            "best_objective": objective * (1.0 + shift),
            "best_trial_number": 0,
        }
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


@dataclass(frozen=True)
class SyntheticRuns:
    root: Path
    models_run_dir: Path
    rung_run_dir: Path
    labels: Path
    config: dict
    sources: object

    def paths(self, out_dir: Path | None = None) -> lsr.Paths:
        return lsr.Paths(self.models_run_dir, self.rung_run_dir, self.sources.splits_dir, out_dir)


def synthetic_config(root: Path, rows: dict, labels: Path) -> dict:
    found = fresh_config()
    found["expected_test_rows"] = dict(rows)
    found["frozen_bo"]["rows_used"] = {**rows, "fchl": 99}
    found["inputs"]["headline_scoring"]["dir"] = str(labels.parent)
    found["inputs"]["headline_scoring"]["labels_file"] = labels.name
    found["inputs"]["headline_scoring"]["labels_sha256"] = sha256_bytes(labels.read_bytes())
    return found


def build_runs(root: Path, sources, objective_shift: float = 0.0) -> SyntheticRuns:
    rng = np.random.default_rng(SYNTHETIC_SEED)
    cache = FoldCache(sources)
    models_dir = root / "runs" / "models_v1"
    rung_dir = root / "runs" / "ladder_rung_v1"
    models_dir.mkdir(parents=True)
    rung_dir.mkdir(parents=True)
    found = groups()
    rows: dict = {}
    for unit in found[lsg.HEADLINE_REFIT] + found[lsg.HEADLINE_FLOOR] + found[lsg.LADDER]:
        write_prediction_unit(models_dir, unit, cache, rng)
    for unit in found[lsg.HEADLINE_FLOOR]:
        if unit.learner == scoring.floor_names(settings())[0]:
            rows[unit.target] = rows.get(unit.target, 0) + len(cache.get(unit).folds[0].test)
    frames = {}
    for unit in found[lsg.RUNG]:
        frames[unit] = (write_prediction_unit(rung_dir, unit, cache, rng), cache.get(unit))
    write_frozen(models_dir, seed_objectives(frames), {**rows, "fchl": 99}, objective_shift)
    status_files(models_dir, models_units(), "models_v1", {}, "synthetic")
    rung_hash = {lp.CONFIG_NAME: sha256_bytes((support.REPO_ROOT / lp.CONFIG_NAME).read_bytes())}
    status_files(rung_dir, found[lsg.RUNG], "ladder_rung_v1", rung_hash, rung_commit())
    labels = root / "gate_b_scoring" / "labels.csv"
    labels.parent.mkdir(parents=True)
    labels.write_bytes(LABELS_BYTES)
    return SyntheticRuns(
        root, models_dir, rung_dir, labels, synthetic_config(root, rows, labels), sources
    )


def shared_runs(tmp_path_factory, sources) -> SyntheticRuns:
    key = str(sources.splits_dir)
    if key not in RUNS:
        RUNS[key] = build_runs(tmp_path_factory.mktemp("ladder_runs"), sources)
    return RUNS[key]


def copied_runs(runs: SyntheticRuns, root: Path) -> SyntheticRuns:
    shutil.copytree(runs.root, root)
    labels = root / runs.labels.relative_to(runs.root)
    found = copy.deepcopy(runs.config)
    found["inputs"]["headline_scoring"]["dir"] = str(labels.parent)
    return SyntheticRuns(
        root,
        root / runs.models_run_dir.relative_to(runs.root),
        root / runs.rung_run_dir.relative_to(runs.root),
        labels,
        found,
        runs.sources,
    )


def score(runs: SyntheticRuns, out_dir: Path, repo_root: Path = support.REPO_ROOT, **kwargs):
    return lsr.score_run(
        runs.paths(out_dir),
        runs.sources,
        runs.config,
        inputs(),
        rs.rung(),
        repo_root,
        **kwargs,
    )


def check_only(runs: SyntheticRuns, repo_root: Path = support.REPO_ROOT) -> dict:
    return lsr.check_only(runs.paths(), inputs(), runs.config, rs.rung(), repo_root)


def unit_file(run_dir: Path, unit_id: str, name: str) -> Path:
    return engine.unit_directory(run_dir, runner(), unit_id) / name


def rewrite_marker(run_dir: Path, unit_id: str) -> None:
    unit_dir = engine.unit_directory(run_dir, runner(), unit_id)
    marker_path = unit_dir / runner()["files"]["done_marker"]
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"] = {
        name: sha256_bytes((unit_dir / name).read_bytes()) for name in marker["files"]
    }
    marker_path.write_bytes(json_bytes(marker))


def flip_last_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))


def listing(folder: Path) -> dict[str, str]:
    return rs.listing(folder)


def scoring_repo(path: Path, tag: bool = True, annotated: bool = True, recorded=None) -> Path:
    repo = sm.clean_repo(path)
    for name in (ls.CONFIG_NAME, lp.CONFIG_NAME):
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(support.REPO_ROOT / name, target)
    (repo / ".gitignore").write_text("data/\nruns/\n", encoding="utf-8")
    support.git(repo, "add", ".")
    support.git(repo, "commit", "--quiet", "-m", "add ladder configs")
    support.git(repo, "tag", "-a", rs.rung()["release"]["tag"], "-m", "rung")
    if tag:
        name = config()["release"]["tag"]
        if annotated:
            digest = recorded or sha256_bytes((repo / ls.CONFIG_NAME).read_bytes())
            line = config()["release"]["message_line"].format(sha256=digest)
            support.git(repo, "tag", "-a", name, "-m", f"ladder scoring\n\n{line}")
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


def tiny_rows(groups: dict[str, int], target: str, observed=None) -> pd.DataFrame:
    rows = support_scoring.synthetic_rows(groups, target, observed)
    rows.insert(0, md.sp.ROW_INDEX, np.arange(len(rows), dtype="int64"))
    return rows


def fold_labels(rows: pd.DataFrame, scheme: str) -> pd.Series:
    if scheme in ("headline", "rung"):
        return rows[ls.GROUP].astype(str)
    if scheme == "leave_year_out":
        return pd.Series(np.where(rows.index % 2 == 0, "2019", "2020"), index=rows.index)
    return pd.Series([f"fold_{number % 5}" for number in rows.index], index=rows.index)


def tiny_target(rows: pd.DataFrame, magnitude) -> ls.LadderTarget:
    seeds = scoring.seeds(settings())
    signs = np.where(np.arange(len(rows)) % 2 == 0, 1.0, -1.0)
    schemes = {}
    for scheme, split_seed in ls.all_scheme_keys(config()):
        models = {}
        for learner in config()["learners"]:
            for name in ls.all_sets(config()):
                sizes = np.array(
                    [
                        magnitude(scheme, split_seed, learner, name, group)
                        for group in rows[ls.GROUP]
                    ]
                )
                columns = {seed: rows[ls.OBSERVED].to_numpy() + signs * sizes for seed in seeds}
                models[(learner, name)] = pd.DataFrame(columns, index=rows.index)
        folds = fold_labels(rows, scheme)
        schemes[(scheme, split_seed)] = ls.SchemePredictions(scheme, split_seed, models, folds)
    return ls.LadderTarget(rows[md.sp.TARGET].iloc[0], rows, schemes)
