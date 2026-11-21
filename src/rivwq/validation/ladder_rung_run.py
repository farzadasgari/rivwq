from __future__ import annotations

import contextlib
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import TextIO

import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import budget, scoring
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_memory as rmem
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp


class RealDataError(RuntimeError):
    pass


class JobSourceError(guards.GuardError):
    pass


class ProgressWatcher:
    def __init__(self, path: Path, total: int, poll: float, stream: TextIO | None = None):
        self.path = path
        self.poll = poll
        self.progress = scoring.Progress("rung units", total, stream)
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

    def __enter__(self) -> ProgressWatcher:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stopped.set()
        self.thread.join()
        self.catch_up()
        self.progress.__exit__(*exc)


def real_reasons(repo_root: Path, rung: dict, paths: list[Path], sources=None) -> list[str]:
    data_dir = repo_root / rung["real_data_dir"]
    reasons = [f"{path} is under {data_dir}" for path in paths if lg.is_inside(path, data_dir)]
    if sources is not None:
        reason = md.real_tables_reason(sources, repo_root)
        if reason is not None:
            reasons.append(reason)
    return reasons


def assert_real_allowed(reasons: list[str], run_real: bool) -> None:
    if reasons and not run_real:
        raise RealDataError(f"real inputs need --run-real: {'; '.join(reasons)}")


def source_checks(models_run_dir: Path, rung: dict, plan: rp.Plan, settings: dict) -> dict:
    return {
        "models_run": lg.check_models_run(models_run_dir, rung, settings),
        "frozen": lg.frozen_bo_sources(models_run_dir, rung, plan.units, settings),
        "rows": lg.headline_rows(models_run_dir, rung, plan.units, settings),
    }


def prepare_real_job(
    repo_root: Path,
    rung: dict,
    plan: rp.Plan,
    settings: dict,
    sources: rd.Sources,
    models_run_dir: Path,
) -> lj.RungJob:
    checks = source_checks(models_run_dir, rung, plan, settings)
    return lj.rung_job(
        settings,
        sources,
        repo_root,
        lp.hyperparameter_sources(rung, plan.units),
        checks["frozen"],
        checks["rows"],
        rung["hyperparameter_source"]["run_id"],
    )


def assert_job_sources(job, checks: dict, rung: dict, plan: rp.Plan) -> None:
    if not isinstance(job, lj.RungJob):
        raise JobSourceError(f"a real rung run needs the {lj.RUNG_JOB} job, not {job.name}")
    problems = []
    if job.sources != lp.hyperparameter_sources(rung, plan.units):
        problems.append("hyperparameter sources differ from the plan")
    if job.frozen != checks["frozen"]:
        problems.append("frozen BO hashes differ from the check at the run start")
    if job.expected_rows != checks["rows"]:
        problems.append("expected rows differ from the headline refit rows")
    if job.source_run != rung["hyperparameter_source"]["run_id"]:
        problems.append(f"source run {job.source_run} is not the configured one")
    if problems:
        raise JobSourceError("; ".join(problems))


def rung_session(rung: dict, release: dict | None, checks: dict | None, models_run_dir) -> dict:
    record = {
        "scenario": rung["scenario"],
        "decision": rung["decision"],
        "release": release,
        "models_run_dir": None if models_run_dir is None else str(models_run_dir),
    }
    if checks is not None:
        record["models_run"] = checks["models_run"]
        record["frozen_bo_best_sha256"] = {
            bo_id: entry["sha256"] for bo_id, entry in checks["frozen"].items()
        }
        record["headline_test_rows"] = {
            target: sum(entry["test_rows"] for entry in folds.values())
            for target, folds in checks["rows"].items()
        }
    return record


def execute_rung_run(
    repo_root: Path,
    rung: dict,
    plan: rp.Plan,
    job,
    out_dir: Path,
    run_id: str,
    resume: bool,
    workers: dict[str, int],
    settings: dict,
    models_run_dir: Path | None,
    stop_after: int | None = None,
    show_progress: bool = True,
    memory_reader=None,
    progress_stream: TextIO | None = None,
) -> dict:
    sp.assert_out_dir_allowed(out_dir)
    run_dir = out_dir / run_id
    lg.assert_run_dir_allowed(run_dir, models_run_dir, rung)
    frozen_files = guards.check_frozen_files(repo_root, settings["frozen_files"])
    git_state = primary_module.git_state(repo_root)
    release, checks = None, None
    if job.requires_clean_repo:
        release = lg.assert_release(repo_root, rung, git_state)
        lg.assert_real_run_dir(repo_root, out_dir, run_id, rung)
        if models_run_dir is None:
            raise lg.RunDirError("a real rung run needs the source models run folder")
        checks = source_checks(models_run_dir, rung, plan, settings)
        assert_job_sources(job, checks, rung, plan)
    units = plan.units
    files = settings["files"]
    budget.limit_threads()
    with guards.RunLock(run_dir / files["lock"]):
        memory_guard = rmem.memory_guard(settings, memory_reader)
        filters = {"rung": rung["scenario"]}
        session = engine.session_record(
            repo_root, settings, job, workers, filters, frozen_files, git_state
        )
        session["config_sha256"][lp.CONFIG_NAME] = lg.config_sha256(repo_root, rung)
        session["stop_rule"] = None
        session["memory_guard"] = memory_guard.describe()
        session["rung"] = rung_session(rung, release, checks, models_run_dir)
        manifest = engine.start_manifest(
            run_dir, settings, run_id, rp.plan_hash(units), session, resume
        )
        rp.plan_frame(units).to_csv(run_dir / files["plan"], index=False)
        records = {**plan.records, "plan_hash": rp.plan_hash(units), "units": len(units)}
        (run_dir / files["plan_records"]).write_text(
            json.dumps(records, indent=2), encoding="utf-8"
        )
        previous = engine.read_json(run_dir / files["progress"])
        state = {
            "run_id": run_id,
            "status": engine.RUNNING,
            "started_at": session["started_at"],
            "started_monotonic": time.monotonic(),
            "elapsed_before": previous.get("elapsed_seconds_all_sessions", 0.0),
        }
        watcher = contextlib.nullcontext()
        if show_progress:
            watcher = ProgressWatcher(
                run_dir / files["progress"],
                len(units),
                settings["progress"]["poll_seconds"],
                progress_stream,
            )
        with watcher:
            outcome = engine.run_units(
                units,
                job,
                run_dir,
                settings,
                workers,
                plan.seeds,
                state,
                stop_after,
                False,
                None,
                memory_guard,
            )
        engine.end_manifest(run_dir, settings, manifest, outcome)
    return {"run_dir": run_dir, "outcome": asdict(outcome), "manifest": manifest}


def split_fold_counts(splits_dir: Path, rung: dict, inputs: dict) -> dict[str, dict]:
    result = {}
    runner = inputs["runner"]
    for target in rung["targets"]:
        path = splits_dir / lp.split_file_name(rung, target)
        with guards.ReadGuard(runner["forbidden_inputs"], runner["target_value_columns"], False):
            frame = pd.read_parquet(path, columns=["fold", "role", sp.ROW_INDEX])
        test = frame[frame["role"] == sp.TEST]
        per_fold = test.groupby(test["fold"].astype(str)).size()
        result[target] = {
            "file": path.name,
            "folds": sorted(per_fold.index),
            "test_rows_before_complete_case": {str(k): int(v) for k, v in per_fold.items()},
        }
    return result


def check_only(
    repo_root: Path,
    rung: dict,
    inputs: dict,
    plan: rp.Plan,
    models_run_dir: Path,
    splits_dir: Path,
) -> dict:
    settings = inputs["runner"]
    git_state = primary_module.git_state(repo_root)
    try:
        release = lg.assert_release(repo_root, rung, git_state)
    except guards.GuardError as error:
        release = {"ready": False, "reason": str(error)}
    checks = source_checks(models_run_dir, rung, plan, settings)
    folds = split_fold_counts(splits_dir, rung, inputs)
    problems = []
    for target in rung["targets"]:
        planned = sorted({unit.fold for unit in plan.units if unit.target == target})
        if folds[target]["folds"] != planned:
            problems.append(f"{target}: split folds differ from the plan folds")
        if sorted(checks["rows"][target]) != planned:
            problems.append(f"{target}: headline refit folds differ from the plan folds")
    if problems:
        raise lg.HeadlineRowsError("; ".join(problems))
    return {
        "units": len(plan.units),
        "units_per_target": {
            target: sum(1 for unit in plan.units if unit.target == target)
            for target in rung["targets"]
        },
        "plan_hash": rp.plan_hash(plan.units),
        "release": release,
        "git": {"head": git_state["head"], "dirty": git_state["dirty"]},
        "models_run": checks["models_run"],
        "frozen_bo_units_verified": len(checks["frozen"]),
        "headline_rows": checks["rows"],
        "split_folds": folds,
    }


def check_lines(summary: dict) -> list[str]:
    release = summary["release"]
    ready = "ready" if "tag_commit" in release else f"not ready ({release['reason']})"
    lines = [
        f"rung units: {summary['units']} "
        + ", ".join(f"{t} {n}" for t, n in summary["units_per_target"].items()),
        f"plan hash: {summary['plan_hash']}",
        f"git HEAD {summary['git']['head'][:12]} dirty {summary['git']['dirty']}",
        f"release check: {ready}",
        f"source run: {summary['models_run']['run_id']} {summary['models_run']['status']} "
        f"{summary['models_run']['units_done']}/{summary['models_run']['units_total']}",
        f"frozen BO units with verified hashes and best hyperparameters: "
        f"{summary['frozen_bo_units_verified']}",
    ]
    for target, folds in summary["headline_rows"].items():
        test = sum(entry["test_rows"] for entry in folds.values())
        lines.append(f"{target}: {len(folds)} folds, {test} held-out rows (headline refits)")
    for target, entry in summary["split_folds"].items():
        lines.append(f"{target}: split file {entry['file']} has {len(entry['folds'])} folds")
    return lines
