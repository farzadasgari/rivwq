from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import amendments as am
from rivwq.validation import features as ft
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_jobs as jobs
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, REFIT, REFIT_ONLY

REPO_ROOT = rp.REPO_ROOT
RUNNER = REPO_ROOT / "pipeline" / "validation_runner.py"
SYNTHETIC_SEED = 20261118
DATES_PER_YEAR = 3
BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
FROZEN_FILES = [
    {"path": "config/validation.yaml", "tag": "prereg-validation-v1"},
    {"path": "config/validation_amendments.yaml", "tag": "prereg-validation-amend-v2"},
    {"path": "config/models.yaml", "tag": "prereg-models-v1"},
]
GIT_IDENTITY = [
    "-c",
    "user.name=runner test",
    "-c",
    "user.email=runner-test@example.invalid",
    "-c",
    "commit.gpgsign=false",
    "-c",
    "tag.gpgsign=false",
]


@functools.cache
def inputs() -> dict:
    return rp.load_inputs()


@functools.cache
def plan() -> rp.Plan:
    return rp.build_plan(inputs())


def settings() -> dict:
    return inputs()["runner"]


def dummy_job() -> jobs.DummyJob:
    return jobs.job_registry(settings())["dummy"]


def small_units(limit_folds: int = 2) -> list:
    chosen = [
        unit
        for unit in rp.select(plan(), "random_forest", "fchl")
        if unit.kind in (BO, REFIT)
        and unit.scenario == "fchl_leave_one_station_out"
        and unit.feature_set in ("S", "Full")
    ]
    folds = sorted({unit.fold for unit in chosen})[:limit_folds]
    return [unit for unit in chosen if unit.fold in folds]


def refit_only_units() -> list:
    chosen = rp.select(plan(), "hist_gradient_boosting", "dissolved_oxygen")
    with_colorado = [
        unit
        for unit in chosen
        if unit.rule == "with_stations" and unit.feature_set == "S" and unit.fold == "colorado"
    ]
    parents = {unit.depends_on for unit in with_colorado}
    return [unit for unit in chosen if unit.unit_id in parents] + with_colorado


def run_state(run_id: str) -> dict:
    return {
        "run_id": run_id,
        "status": engine.RUNNING,
        "started_at": engine.now_text(),
        "started_monotonic": time.monotonic(),
        "elapsed_before": 0.0,
    }


def run(units, run_dir: Path, job=None, workers: int = 4, stop_after=None, progress=False):
    caps = {name: workers for name in ("random_forest", "hist_gradient_boosting")}
    return engine.run_units(
        units,
        job or dummy_job(),
        run_dir,
        settings(),
        caps,
        plan().seeds,
        run_state(run_dir.name),
        stop_after,
        progress,
    )


def marker(run_dir: Path, unit_id: str) -> dict:
    path = engine.unit_directory(run_dir, settings(), unit_id) / settings()["files"]["done_marker"]
    return json.loads(path.read_text(encoding="utf-8"))


def leftovers(run_dir: Path) -> dict:
    units_dir = run_dir / settings()["files"]["units_dir"]
    temporary = sorted(str(path) for path in units_dir.rglob(f"*{jobs.TEMPORARY_SUFFIX}"))
    unmarked = sorted(
        path.name
        for path in units_dir.iterdir()
        if path.is_dir() and engine.verify_unit(path, settings()) is None
    )
    return {"temporary": temporary, "unmarked": unmarked}


def bo_names(unit) -> tuple[str, ...]:
    if unit.kind != BO:
        return ()
    files = settings()["files"]
    return (files["bo_best_hyperparameters"], files["bo_trial_log"])


def bo_files(unit, best: dict | None = None) -> dict[str, bytes]:
    if unit.kind != BO:
        return {}
    best_name, trial_name = bo_names(unit)
    content = {settings()["bo_best_key"]: {"test_parameter": 1}} if best is None else best
    return {best_name: jobs.json_bytes(content), trial_name: b'{"trial": 0}\n'}


@dataclass(frozen=True)
class SlowJob:
    seconds: float
    name: str = "slow_test_job"
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY})
    requires_clean_repo: bool = False
    reads_real_data: bool = False

    def output_names(self, unit) -> tuple[str, ...]:
        return ("part_one.txt", "part_two.txt", *bo_names(unit))

    def run(self, request: jobs.JobRequest) -> jobs.JobResult:
        time.sleep(self.seconds)
        files = {"part_one.txt": b"one\n", "part_two.txt": b"two\n", **bo_files(request.unit)}
        return jobs.JobResult(files, {"unit_id": request.unit.unit_id})


@dataclass(frozen=True)
class FailingJob:
    failing: frozenset[str]
    name: str = "failing_test_job"
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY})
    requires_clean_repo: bool = False
    reads_real_data: bool = False

    def output_names(self, unit) -> tuple[str, ...]:
        return ("result.txt", *bo_names(unit))

    def run(self, request: jobs.JobRequest) -> jobs.JobResult:
        if request.unit.unit_id in self.failing:
            raise ValueError(f"planned failure of {request.unit.unit_id}")
        files = {"result.txt": b"ok\n", **bo_files(request.unit)}
        return jobs.JobResult(files, {"dependency": request.dependency})


@dataclass(frozen=True)
class WrongFilesJob:
    name: str = "wrong_files_test_job"
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY})
    requires_clean_repo: bool = False
    reads_real_data: bool = False

    def output_names(self, unit) -> tuple[str, ...]:
        return ("declared.txt", *bo_names(unit))

    def run(self, request: jobs.JobRequest) -> jobs.JobResult:
        return jobs.JobResult({"undeclared.txt": b"x\n", **bo_files(request.unit)}, {})


@dataclass(frozen=True)
class NoBestJob:
    name: str = "no_best_test_job"
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY})
    requires_clean_repo: bool = False
    reads_real_data: bool = False

    def output_names(self, unit) -> tuple[str, ...]:
        return ("result.txt",)

    def run(self, request: jobs.JobRequest) -> jobs.JobResult:
        return jobs.JobResult({"result.txt": b"ok\n"}, {})


@dataclass(frozen=True)
class BadBestJob:
    name: str = "bad_best_test_job"
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY})
    requires_clean_repo: bool = False
    reads_real_data: bool = False

    def output_names(self, unit) -> tuple[str, ...]:
        return ("result.txt", *bo_names(unit))

    def run(self, request: jobs.JobRequest) -> jobs.JobResult:
        files = {"result.txt": b"ok\n", **bo_files(request.unit, best={"other": 1})}
        return jobs.JobResult(files, {})


@dataclass(frozen=True)
class CleanRepoJob:
    name: str = "clean_repo_test_job"
    kinds: frozenset[str] = field(default_factory=lambda: frozenset({BO}))
    requires_clean_repo: bool = True
    reads_real_data: bool = True

    def output_names(self, unit) -> tuple[str, ...]:
        return ("result.txt",)

    def run(self, request: jobs.JobRequest) -> jobs.JobResult:
        return jobs.JobResult({"result.txt": b"ok\n"}, {})


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *GIT_IDENTITY, *args], cwd=repo, capture_output=True, text=True, check=True
    )


def tagged_repo(path: Path, lightweight: bool = False) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "--quiet")
    for entry in FROZEN_FILES:
        target = path / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO_ROOT / entry["path"]).read_bytes())
    git(path, "add", "config")
    git(path, "commit", "--quiet", "-m", "add frozen files")
    for entry in FROZEN_FILES:
        if lightweight:
            git(path, "tag", entry["tag"])
        else:
            git(path, "tag", "-a", entry["tag"], "-m", entry["tag"])
    return path


def cli(*args: str, cwd: Path | None = None, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(RUNNER), *args],
        cwd=cwd or REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )


def engine_script(run_dir: Path, job_code: str, workers: int) -> str:
    return "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "from tests import support_runner as support",
            f"job = {job_code}",
            f"outcome = support.run(support.small_units(), Path({str(run_dir)!r}), job, {workers})",
            "print(outcome.status, flush=True)",
        ]
    )


def start_engine(run_dir: Path, job_code: str, workers: int = 2) -> subprocess.Popen:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src")])}
    return subprocess.Popen(
        [sys.executable, "-c", engine_script(run_dir, job_code, workers)],
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_for_running(run_dir: Path, timeout: float = 60) -> None:
    progress = run_dir / settings()["files"]["progress"]
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if progress.exists():
            try:
                if json.loads(progress.read_text(encoding="utf-8"))["current_units"]:
                    return
            except ValueError:
                pass
        time.sleep(0.05)
    raise TimeoutError(f"no unit started in {run_dir}")


def site_dates(site_no: str, rng: np.random.Generator) -> list[pd.Timestamp]:
    dates = []
    for year in sp.training_years(inputs()["settings"]):
        days = rng.choice(np.arange(1, 360), size=DATES_PER_YEAR, replace=False)
        dates += [pd.Timestamp(year, 1, 1) + pd.Timedelta(days=int(day)) for day in sorted(days)]
    return dates


def synthetic_tables(missing_temperature: int = 5, flagged_full_rows: int = 0) -> dict:
    rng = np.random.default_rng(SYNTHETIC_SEED)
    settings_ = inputs()["settings"]
    qc_level = settings_["scope"]["qc_level"]
    rows, scenes = [], []
    for site_no, info in sorted(inputs()["sites"].items()):
        dates = site_dates(site_no, rng)
        for date in dates:
            scenes.append({"site_no": site_no, "system_index": f"S2_{site_no}_{date:%Y%m%d}"})
        for target, flagged in info["targets"].items():
            if not flagged:
                continue
            for date in dates:
                rows.append(
                    {
                        "site_no": site_no,
                        "target": target,
                        "utc_date": date,
                        "system_index": f"S2_{site_no}_{date:%Y%m%d}",
                        "site_layer": info["layer"],
                        "cv_group": info[sp.CV_GROUP],
                        "qc_level": qc_level,
                        "value": rng.random(),
                    }
                )
    modelling = pd.DataFrame(rows)
    covariates = modelling[["site_no", "target", "utc_date", "system_index"]].copy()
    covariates["log_q_spec"] = rng.normal(size=len(covariates))
    covariates["dlogq_24h"] = rng.normal(size=len(covariates))
    covariates["temp_c"] = rng.normal(15, 5, size=len(covariates))
    covariates.loc[covariates.index[:missing_temperature], "temp_c"] = np.nan
    bands = pd.DataFrame(scenes).drop_duplicates().reset_index(drop=True)
    for band in BANDS:
        bands[f"{band}_median"] = rng.uniform(100, 3000, size=len(bands))
        bands[f"{band}_mean"] = rng.uniform(100, 3000, size=len(bands))
    first = modelling[(modelling["site_layer"] == "core") & (modelling["target"] == "turbidity")]
    flagged = first.iloc[missing_temperature : missing_temperature + flagged_full_rows]
    flagged_scenes = bands["system_index"].isin(flagged["system_index"])
    bands.loc[flagged_scenes, "B4_median"] = 20000.0
    return {"modelling": modelling, "covariates": covariates, "bands": bands}


def write_synthetic_sources(root: Path, tables: dict) -> rd.Sources:
    settings_ = inputs()["settings"]
    band = am.band_source_settings(inputs()["amendments"], REPO_ROOT)
    matched = root / "matched"
    matched.mkdir(parents=True)
    modelling_path = matched / f"{settings_['scope']['modelling_table']}.parquet"
    covariates_path = matched / f"{settings_['scope']['covariates_table']}.parquet"
    tables["modelling"].to_parquet(modelling_path, index=False)
    tables["covariates"].to_parquet(covariates_path, index=False)
    tidy = root / "tidy"
    bands = tables["bands"].copy()
    bands["year"] = bands["system_index"].str[-8:-4].astype(int)
    for key, value in band["variant"].items():
        bands[key] = value
    bands[band["offset_check_column"]] = "05.11"
    for (site_no, year), part in bands.groupby(["site_no", "year"]):
        folder = tidy / site_no
        folder.mkdir(parents=True, exist_ok=True)
        name = band["file_pattern"].format(site_no=site_no, year=year)
        part.drop(columns="year").to_parquet(folder / name, index=False)
    sealed = tidy / tables["bands"]["site_no"].iloc[0] / "sealed_marker_2025.parquet"
    tables["bands"].head(1).to_parquet(sealed, index=False)
    metadata = sp.read_metadata(modelling_path, settings_)
    built, _ = sp.build_splits(metadata, settings_, inputs()["sites"])
    splits_dir = root / "splits"
    splits_dir.mkdir()
    sp.write_splits(built, metadata, settings_, splits_dir)
    return rd.Sources(modelling_path, covariates_path, tidy, splits_dir, band, None, None)


def full_rows(tables: dict, target: str) -> int:
    settings_ = inputs()["settings"]
    rows = tables["modelling"]
    core = rows[(rows["site_layer"] == "core") & (rows["target"] == target)]
    if target in sp.station_targets(settings_):
        stations = sp.target_stations(inputs()["sites"], settings_, target)
        core = core[core["site_no"].isin(stations)]
    joined = core.merge(tables["covariates"], on=["site_no", "target", "utc_date", "system_index"])
    full = inputs()["registry"][ft.FULL_RULE].features
    covariate_names = [name for name in full if name in joined.columns]
    return int(joined[covariate_names].notna().all(axis=1).sum())
