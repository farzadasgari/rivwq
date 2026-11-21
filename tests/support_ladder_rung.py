from __future__ import annotations

import copy
import functools
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from tests import support_runner as support
from tests import support_runner_models as sm

ENTRY = support.REPO_ROOT / "pipeline" / "ladder_rung.py"
MODELS_V1_PLAN_SHA256 = "e6f8e37436f725834b82174c5ca29345339f9dffe508fb22103f565001622b72"
BEST_PARAMS = {
    "random_forest": {"n_estimators": 12, "max_features": 0.5, "min_samples_leaf": 2},
    "hist_gradient_boosting": {
        "max_iter": 15,
        "learning_rate": 0.1,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 5,
    },
}
WORKERS = {"random_forest": 3, "hist_gradient_boosting": 3}


@functools.cache
def rung() -> dict:
    return lp.load_rung_config()


def fresh_rung() -> dict:
    return copy.deepcopy(rung())


@functools.cache
def plan() -> rp.Plan:
    return lp.build_rung_plan(rung(), support.inputs())


def sub_plan(units: list) -> rp.Plan:
    full = plan()
    return rp.Plan(units, full.records, full.learners, full.seeds, full.phases, full.targets)


def pick(learner: str, target: str, feature_set: str, folds: int | None = None) -> list:
    chosen = [
        unit
        for unit in plan().units
        if (unit.learner, unit.target, unit.feature_set) == (learner, target, feature_set)
    ]
    return chosen if folds is None else chosen[:folds]


def config_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def tag_message(repo: Path, recorded: str | None = None, lines: int = 1) -> str:
    digest = recorded or config_sha256(repo / lp.CONFIG_NAME)
    line = rung()["release"]["message_line"].format(sha256=digest)
    return "\n".join(["middle rung of the leakage ladder", "", *[line] * lines])


def rung_repo(
    path: Path,
    tag: bool = True,
    annotated: bool = True,
    recorded: str | None = None,
    lines: int = 1,
) -> Path:
    repo = sm.clean_repo(path)
    shutil.copyfile(support.REPO_ROOT / lp.CONFIG_NAME, repo / lp.CONFIG_NAME)
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    support.git(repo, "add", ".")
    support.git(repo, "commit", "--quiet", "-m", "add rung config")
    if tag:
        name = rung()["release"]["tag"]
        if annotated:
            support.git(repo, "tag", "-a", name, "-m", tag_message(repo, recorded, lines))
        else:
            support.git(repo, "tag", name)
    return repo


def runs_dir(repo: Path) -> Path:
    return repo / rung()["runs_dir"]


def write_unit(unit_dir: Path, unit_id: str, files: dict[str, bytes]) -> None:
    unit_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (unit_dir / name).write_bytes(data)
    hashes = {name: sha256_bytes(data) for name, data in files.items()}
    marker = {"unit_id": unit_id, "job": "models", "files": hashes, "seconds": 1.0}
    (unit_dir / support.settings()["files"]["done_marker"]).write_bytes(json_bytes(marker))


def frozen_files(config: dict, target: str, learner: str) -> dict[str, bytes]:
    files = support.settings()["files"]
    best = {config["hyperparameter_source"]["best_key"]: BEST_PARAMS[learner]}
    summary = {
        "rows_used": config["expected_test_rows"][target],
        "split_files": [lp.split_file_name(config, target)],
        "kind": "bo",
    }
    return {
        files["bo_best_hyperparameters"]: json_bytes(best),
        files["bo_trial_log"]: b'{"number": 0}\n',
        files["summary"]: json_bytes(summary),
    }


def headline_files(rows: dict[str, int]) -> dict[str, bytes]:
    files = support.settings()["files"]
    return {files["summary"]: json_bytes(rows), "predictions.parquet": b"not read"}


def write_models_run(
    run_dir: Path, config: dict, units: list, rows: dict, status: str = "finished"
) -> Path:
    files = support.settings()["files"]
    run_dir.mkdir(parents=True, exist_ok=True)
    source = config["hyperparameter_source"]["run_id"]
    (run_dir / files["manifest"]).write_text(json.dumps({"run_id": source}), encoding="utf-8")
    progress = {"status": status, "units_done": 1, "units_total": 1}
    (run_dir / files["progress"]).write_text(json.dumps(progress), encoding="utf-8")
    for unit in units:
        bo_id = lp.frozen_bo_id(config, unit.target, unit.learner, unit.feature_set)
        bo_dir = engine.unit_directory(run_dir, support.settings(), bo_id)
        if not bo_dir.exists():
            write_unit(bo_dir, bo_id, frozen_files(config, unit.target, unit.learner))
        refit_id = lp.headline_refit_id(
            config, unit.target, unit.learner, unit.feature_set, unit.fold
        )
        refit_dir = engine.unit_directory(run_dir, support.settings(), refit_id)
        write_unit(refit_dir, refit_id, headline_files(rows[unit.target][unit.fold]))
    return run_dir


def synthetic_rows(units: list, sources) -> dict:
    inputs = support.inputs()
    rows: dict = {}
    for unit in units:
        data = md.load_unit_data(lj.data_unit(unit), sources, inputs)
        (fold,) = data.folds
        counts = {"train_rows": int(len(fold.train)), "test_rows": int(len(fold.test))}
        rows.setdefault(unit.target, {})[unit.fold] = counts
    return rows


def synthetic_config(rows: dict) -> dict:
    config = fresh_rung()
    config["expected_test_rows"] = {
        target: sum(entry["test_rows"] for entry in folds.values())
        for target, folds in rows.items()
    }
    return config


def listing(folder: Path) -> dict[str, str]:
    return {
        str(path.relative_to(folder)): sha256_bytes(path.read_bytes())
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def synthetic_job(config: dict, units: list, sources, models_run: Path, rows: dict):
    frozen = lg.frozen_bo_sources(models_run, config, units, support.settings())
    return lj.rung_job(
        support.settings(),
        sources,
        support.REPO_ROOT,
        lp.hyperparameter_sources(config, units),
        frozen,
        rows,
        config["hyperparameter_source"]["run_id"],
        overrides=rm.SyntheticOverrides(),
    )


def cli(*args: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ENTRY), *args],
        cwd=support.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "PYTHONPATH": str(support.REPO_ROOT / "src")},
    )
