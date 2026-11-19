from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import shutil
import signal
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import tqdm

from rivwq.matching import primary as primary_module
from rivwq.validation import budget
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_memory as rmem
from rivwq.validation import runner_plan as rp
from rivwq.validation import runner_stop as rs
from rivwq.validation import splits as sp
from rivwq.validation.runner_jobs import (
    FAILURE_FILE,
    Job,
    JobRequest,
    UnitOutputError,
    execute_unit,
    json_bytes,
    sha256_bytes,
    write_atomic,
)
from rivwq.validation.runner_unit import BO, Unit

FINISHED = "finished"
FINISHED_WITH_FAILURES = "finished_with_failures"
STOPPED = "stopped"
INTERRUPTED = "interrupted"
RUNNING = "running"
DRAIN = 1
DISCARD = 2
JOBS_MODULE = "rivwq.validation.runner_jobs"
VERSION_PACKAGES = ("optuna", "scikit-learn", "numpy", "pandas")
CONFIG_FILES = (
    "config/validation.yaml",
    "config/validation_amendments.yaml",
    "config/models.yaml",
    "config/validation_runner.yaml",
    "config/validation_budget.yaml",
    "config/sites.yaml",
)


class RunStateError(RuntimeError):
    pass


class JobContractError(RunStateError):
    pass


def now_text() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def unit_directory(run_dir: Path, settings: dict, unit_id: str) -> Path:
    return run_dir / settings["files"]["units_dir"] / unit_id


def verify_unit(unit_dir: Path, settings: dict) -> dict | None:
    marker = unit_dir / settings["files"]["done_marker"]
    if not marker.exists():
        return None
    try:
        content = json.loads(marker.read_text(encoding="utf-8"))
        for name, digest in content["files"].items():
            path = unit_dir / name
            if not path.exists() or sha256_bytes(path.read_bytes()) != digest:
                return None
        summary_path = unit_dir / settings["files"]["summary"]
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return None


def write_marker(unit_dir: Path, unit: Unit, job: Job, settings: dict, timing: dict) -> None:
    names = [*job.output_names(unit), settings["files"]["summary"]]
    for name in names:
        if not (unit_dir / name).exists():
            raise UnitOutputError(f"{unit.unit_id}: {name} is missing")
    hashes = {name: sha256_bytes((unit_dir / name).read_bytes()) for name in names}
    marker = {"unit_id": unit.unit_id, "job": job.name, "files": hashes, **timing}
    write_atomic(unit_dir / settings["files"]["done_marker"], json_bytes(marker))


def bo_output_names(settings: dict) -> tuple[str, str]:
    files = settings["files"]
    return (files["bo_best_hyperparameters"], files["bo_trial_log"])


def assert_job_contract(units: list[Unit], job: Job, settings: dict) -> None:
    required = set(bo_output_names(settings))
    for unit in units:
        if unit.kind == BO and unit.kind in job.kinds:
            missing = sorted(required - set(job.output_names(unit)))
            if missing:
                raise JobContractError(f"job {job.name} does not save {missing} for BO units")


def check_bo_outputs(unit_dir: Path, unit: Unit, settings: dict) -> None:
    if unit.kind != BO:
        return
    best_path = unit_dir / settings["files"]["bo_best_hyperparameters"]
    try:
        best = json.loads(best_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise UnitOutputError(
            f"{unit.unit_id}: best hyperparameters unreadable: {error}"
        ) from error
    if not isinstance(best, dict) or settings["bo_best_key"] not in best:
        raise UnitOutputError(f"{unit.unit_id}: no {settings['bo_best_key']} in {best_path.name}")
    if not (unit_dir / settings["files"]["bo_trial_log"]).exists():
        raise UnitOutputError(f"{unit.unit_id}: trial log is missing")


def saved_hyperparameters(run_dir: Path, settings: dict, bo_id: str) -> dict:
    path = unit_directory(run_dir, settings, bo_id) / settings["files"]["bo_best_hyperparameters"]
    return json.loads(path.read_text(encoding="utf-8"))


def reset_unit(unit_dir: Path) -> None:
    if unit_dir.exists():
        shutil.rmtree(unit_dir)


def scan_units(units: list[Unit], run_dir: Path, settings: dict) -> tuple[dict, list[str]]:
    done, reset = {}, []
    for unit in units:
        unit_dir = unit_directory(run_dir, settings, unit.unit_id)
        summary = verify_unit(unit_dir, settings)
        if summary is not None:
            done[unit.unit_id] = summary
        elif unit_dir.exists():
            reset_unit(unit_dir)
            reset.append(unit.unit_id)
    return done, reset


@dataclass
class Running:
    unit: Unit
    process: mp.Process
    started: float
    started_at: str


@dataclass
class Outcome:
    status: str
    done_before: list[str]
    completed: list[str]
    failed: list[str]
    blocked: list[str]
    reset: list[str]
    discarded: list[str]
    not_run_by_job: list[str]
    seconds: dict[str, float] = field(default_factory=dict)
    stop_reason: dict | None = None
    stop_checks: list[dict] = field(default_factory=list)
    memory_guard: dict | None = None


class StopSignals:
    def __init__(self):
        self.level = 0
        self.saved = {}

    def handle(self, signum, frame) -> None:
        self.level += 1

    def __enter__(self) -> StopSignals:
        for signum in (signal.SIGINT, signal.SIGTERM):
            self.saved[signum] = signal.signal(signum, self.handle)
        return self

    def __exit__(self, *exc) -> None:
        for signum, handler in self.saved.items():
            signal.signal(signum, handler)


def progress_payload(state: dict, units: list[Unit], done: dict, running: dict) -> dict:
    by_id = {unit.unit_id: unit for unit in units}
    cost_total = sum(unit.planned_cost for unit in units)
    cost_done = sum(by_id[unit_id].planned_cost for unit_id in done if unit_id in by_id)
    cost_session = state["cost_done_in_session"]
    elapsed = time.monotonic() - state["started_monotonic"]
    remaining_cost = cost_total - cost_done
    projected = None
    if cost_session > 0:
        projected = round(remaining_cost * elapsed / cost_session, 3)
    return {
        "run_id": state["run_id"],
        "status": state["status"],
        "units_done": len([unit_id for unit_id in done if unit_id in by_id]),
        "units_total": len(units),
        "units_failed": len(state["failed"]),
        "units_blocked": len(state["blocked"]),
        "current_units": sorted(running),
        "elapsed_seconds": round(elapsed, 1),
        "elapsed_seconds_all_sessions": round(state["elapsed_before"] + elapsed, 1),
        "projected_remaining_seconds": projected,
        "projection": "remaining planned cost times session wall seconds per planned cost done",
        "planned_cost_done": round(cost_done, 3),
        "planned_cost_total": round(cost_total, 3),
        "started_at": state["started_at"],
        "updated_at": now_text(),
    }


def with_optional_fields(payload: dict, state: dict) -> dict:
    result = dict(payload)
    if state.get("stop_rule") is not None or state.get("stop_reason") is not None:
        result["stop_reason"] = state.get("stop_reason")
        result["stop_rule"] = state.get("stop_rule")
        result["stop_rule_last_checks"] = state.get("stop_rule_last_checks", {})
    if state.get("memory_guard") is not None:
        result["memory_guard"] = state["memory_guard"]
    return result


def write_progress(path: Path, payload: dict) -> None:
    write_atomic(path, json_bytes(payload))


def marker_seconds(run_dir: Path, settings: dict, unit_id: str) -> float:
    path = unit_directory(run_dir, settings, unit_id) / settings["files"]["done_marker"]
    return float(json.loads(path.read_text(encoding="utf-8"))["seconds"])


def preload_modules(job: Job) -> list[str]:
    return [JOBS_MODULE, *getattr(job, "preload_modules", ())]


def memory_record(guard: rmem.MemoryGuard) -> dict:
    return {
        **guard.describe(),
        "waiting": False,
        "waiting_since": None,
        "available_gib": None,
        "waits": 0,
        "wait_seconds_total": 0.0,
    }


def worker_caps(units: list[Unit], workers: dict[str, int]) -> tuple[dict[str, int], int]:
    learners = sorted({unit.learner for unit in units})
    missing = [learner for learner in learners if learner not in workers]
    if missing:
        raise RunStateError(f"no worker count for {missing}")
    caps = {learner: int(workers[learner]) for learner in learners}
    return caps, max(caps.values(), default=0)


def run_units(
    units: list[Unit],
    job: Job,
    run_dir: Path,
    settings: dict,
    workers: dict[str, int],
    seeds: list[int],
    state: dict,
    stop_after: int | None = None,
    show_progress: bool = True,
    stop_rule: rs.StopRule | None = None,
    memory_guard: rmem.MemoryGuard | None = None,
) -> Outcome:
    files = settings["files"]
    runnable = [unit for unit in units if unit.kind in job.kinds]
    not_run = [unit.unit_id for unit in units if unit.kind not in job.kinds]
    by_id = {unit.unit_id: unit for unit in runnable}
    (run_dir / files["units_dir"]).mkdir(parents=True, exist_ok=True)
    assert_job_contract(runnable, job, settings)
    done, reset = scan_units(runnable, run_dir, settings)
    done_before = sorted(done)
    pending = [unit for unit in runnable if unit.unit_id not in done]
    caps, total_cap = worker_caps(pending, workers)
    context = mp.get_context("forkserver")
    context.set_forkserver_preload(preload_modules(job))
    running: dict[str, Running] = {}
    completed, failed, discarded, seconds = [], [], [], {}
    stop_checks: list[dict] = []
    bo_finished: dict[str, list[tuple[float, float]]] = {}
    for unit_id in done_before:
        unit = by_id[unit_id]
        if unit.kind == BO:
            entry = (unit.planned_cost, marker_seconds(run_dir, settings, unit_id))
            bo_finished.setdefault(unit.learner, []).append(entry)
    state.update(
        {
            "failed": failed,
            "blocked": [],
            "cost_done_in_session": 0.0,
            "stop_reason": None,
            "stop_rule": None if stop_rule is None else stop_rule.describe(),
            "stop_rule_last_checks": {},
            "memory_guard": None if memory_guard is None else memory_record(memory_guard),
        }
    )
    memory_wait_started: list[float] = []
    progress_path = run_dir / files["progress"]
    bar = tqdm.tqdm(
        total=sum(unit.planned_cost for unit in runnable),
        initial=sum(by_id[unit_id].planned_cost for unit_id in done),
        unit="cost-s",
        disable=not show_progress,
    )

    def refresh() -> None:
        bar.set_postfix_str(f"units {len(done)}/{len(runnable)} running {len(running)}")
        payload = progress_payload(state, runnable, done, running)
        write_progress(progress_path, with_optional_fields(payload, state))

    def blocked_ids() -> list[str]:
        dead = set(failed)
        result = []
        for unit in pending:
            parent = unit.depends_on
            if parent is None or parent in done:
                continue
            if parent in dead or parent not in by_id:
                result.append(unit.unit_id)
        return result

    def ready() -> list[Unit]:
        result = []
        for unit in pending:
            if unit.unit_id in running or unit.unit_id in failed:
                continue
            if unit.depends_on is None or unit.depends_on in done:
                result.append(unit)
        return result

    def start(unit: Unit) -> None:
        unit_dir = unit_directory(run_dir, settings, unit.unit_id)
        reset_unit(unit_dir)
        unit_dir.mkdir(parents=True)
        dependency = None
        if unit.depends_on is not None:
            dependency = saved_hyperparameters(run_dir, settings, unit.depends_on)
        request = JobRequest(unit, dependency, tuple(seeds))
        process = context.Process(
            target=execute_unit, args=(job, request, str(unit_dir), files["summary"])
        )
        process.start()
        running[unit.unit_id] = Running(unit, process, time.monotonic(), now_text())

    def check_stop_rule(learner: str) -> None:
        if stop_rule is None or learner not in stop_rule.planned_bo_cost:
            return
        result = rs.check(stop_rule, learner, bo_finished.get(learner, []))
        result["checked_at"] = now_text()
        stop_checks.append(result)
        state["stop_rule_last_checks"][learner] = result
        if result["exceeded"] and state["stop_reason"] is None:
            state["stop_reason"] = rs.stop_reason(result)

    def record_failure(unit: Unit, details: dict) -> None:
        unit_dir = unit_directory(run_dir, settings, unit.unit_id)
        failure = {"unit_id": unit.unit_id, "at": now_text(), **details}
        failure_path = unit_dir / FAILURE_FILE
        if failure_path.exists():
            failure.update(json.loads(failure_path.read_text(encoding="utf-8")))
        if failure.get("stop_run") and state["stop_reason"] is None:
            state["stop_reason"] = {
                "kind": rs.UNIT_FAILED,
                "unit_id": unit.unit_id,
                "message": failure.get("error"),
            }
        with open(run_dir / files["failures"], "a", encoding="utf-8") as handle:
            handle.write(json.dumps(failure) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        reset_unit(unit_dir)
        failed.append(unit.unit_id)

    def finish(item: Running) -> None:
        unit = item.unit
        unit_dir = unit_directory(run_dir, settings, unit.unit_id)
        elapsed = time.monotonic() - item.started
        if item.process.exitcode != 0:
            record_failure(unit, {"exitcode": item.process.exitcode})
            return
        timing = {
            "started_at": item.started_at,
            "finished_at": now_text(),
            "seconds": round(elapsed, 3),
        }
        try:
            check_bo_outputs(unit_dir, unit, settings)
            write_marker(unit_dir, unit, job, settings, timing)
        except UnitOutputError as error:
            record_failure(unit, {"exitcode": 0, "error": repr(error)})
            return
        done[unit.unit_id] = verify_unit(unit_dir, settings)
        completed.append(unit.unit_id)
        seconds[unit.unit_id] = elapsed
        state["cost_done_in_session"] += unit.planned_cost
        bar.update(unit.planned_cost)
        pending.remove(unit)
        if unit.kind == BO:
            finished = bo_finished.setdefault(unit.learner, [])
            finished.append((unit.planned_cost, elapsed))
            if stop_rule is not None and rs.due(stop_rule, len(finished)):
                check_stop_rule(unit.learner)

    def memory_allows_start() -> bool:
        if memory_guard is None:
            return True
        record = state["memory_guard"]
        available = memory_guard.reader()
        record["available_gib"] = rmem.gib(available)
        if available < memory_guard.min_available_bytes:
            if not record["waiting"]:
                record.update({"waiting": True, "waiting_since": now_text()})
                record["waits"] += 1
                memory_wait_started.append(time.monotonic())
                refresh()
            return False
        if record["waiting"]:
            waited = time.monotonic() - memory_wait_started[-1]
            record["wait_seconds_total"] = round(record["wait_seconds_total"] + waited, 3)
            record.update({"waiting": False, "waiting_since": None})
        return True

    def waiting_for_memory() -> bool:
        record = state["memory_guard"]
        return record is not None and record["waiting"] and bool(ready())

    def start_ready() -> bool:
        started = False
        for unit in ready():
            if len(running) >= total_cap:
                break
            busy = sum(1 for item in running.values() if item.unit.learner == unit.learner)
            if busy < caps[unit.learner]:
                if not memory_allows_start():
                    break
                start(unit)
                started = True
        return started

    def discard_running() -> None:
        for unit_id, item in list(running.items()):
            item.process.terminate()
            item.process.join()
            reset_unit(unit_directory(run_dir, settings, unit_id))
            discarded.append(unit_id)
            del running[unit_id]

    poll = settings["progress"]["poll_seconds"]
    status = FINISHED
    if stop_rule is not None:
        for learner, finished in sorted(bo_finished.items()):
            if len(finished) >= stop_rule.first_check:
                check_stop_rule(learner)
    refresh()
    with StopSignals() as signals:
        try:
            while True:
                if stop_after is not None and len(completed) >= stop_after:
                    signals.level = max(signals.level, DRAIN)
                if state["stop_reason"] is not None:
                    signals.level = max(signals.level, DRAIN)
                if signals.level >= DISCARD:
                    discard_running()
                    status = INTERRUPTED
                    break
                if signals.level < DRAIN and start_ready():
                    state["blocked"] = blocked_ids()
                    refresh()
                if not running:
                    if signals.level >= DRAIN:
                        status = STOPPED
                        break
                    if not waiting_for_memory():
                        break
                time.sleep(poll)
                for unit_id, item in list(running.items()):
                    if not item.process.is_alive():
                        item.process.join()
                        del running[unit_id]
                        finish(item)
                        refresh()
        finally:
            if running:
                discard_running()
                status = INTERRUPTED
            state["blocked"] = blocked_ids()
            if status == FINISHED and (failed or state["blocked"] or pending):
                status = FINISHED_WITH_FAILURES if failed else STOPPED
            if status == FINISHED_WITH_FAILURES and state["stop_reason"] is not None:
                status = STOPPED
            state["status"] = status
            refresh()
            bar.close()
    return Outcome(
        status,
        done_before,
        completed,
        failed,
        state["blocked"],
        reset,
        discarded,
        not_run,
        seconds,
        state["stop_reason"],
        stop_checks,
        state["memory_guard"],
    )


def package_versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for name in VERSION_PACKAGES:
        result[name] = metadata.version(name)
    return result


def config_hashes(repo_root: Path) -> dict[str, str]:
    return {path: primary_module.file_sha256(repo_root / path) for path in CONFIG_FILES}


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def start_manifest(
    run_dir: Path,
    settings: dict,
    run_id: str,
    plan_digest: str,
    session: dict,
    resume: bool,
) -> dict:
    path = run_dir / settings["files"]["manifest"]
    manifest = read_json(path)
    if manifest and not resume:
        raise RunStateError(f"run id {run_id} exists in {run_dir.parent}; pass --resume")
    if resume and not manifest:
        raise RunStateError(f"run id {run_id} has no manifest in {run_dir}; nothing to resume")
    if manifest:
        if manifest["plan_hash"] != plan_digest:
            raise RunStateError(f"{run_id}: the plan changed since the first session")
        if manifest["config_sha256"] != session["config_sha256"]:
            raise RunStateError(f"{run_id}: a config file changed since the first session")
    else:
        manifest = {
            "run_id": run_id,
            "plan_hash": plan_digest,
            "config_sha256": session["config_sha256"],
            "frozen_files": session["frozen_files"],
            "sessions": [],
        }
    manifest["sessions"].append(session)
    write_atomic(path, json_bytes(manifest))
    return manifest


def end_manifest(run_dir: Path, settings: dict, manifest: dict, outcome: Outcome) -> None:
    session = manifest["sessions"][-1]
    session.update(
        {
            "ended_at": now_text(),
            "status": outcome.status,
            "units_completed": len(outcome.completed),
            "units_failed": outcome.failed,
            "units_blocked": len(outcome.blocked),
            "units_discarded": outcome.discarded,
            "units_reset_bad_hash": outcome.reset,
            "stop_reason": outcome.stop_reason,
            "stop_rule_checks": outcome.stop_checks,
            "memory_guard": outcome.memory_guard,
        }
    )
    manifest["status"] = outcome.status
    write_atomic(run_dir / settings["files"]["manifest"], json_bytes(manifest))


def new_run_id(settings: dict) -> str:
    return f"{settings['run_id_prefix']}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"


def session_record(
    repo_root: Path,
    settings: dict,
    job: Job,
    workers: dict[str, int],
    filters: dict,
    frozen: list[dict],
    git_state: dict,
) -> dict:
    return {
        "started_at": now_text(),
        "git": git_state,
        "job": job.name,
        "job_is_dummy": job.name == "dummy",
        "workers": workers,
        "filters": filters,
        "frozen_files": frozen,
        "config_sha256": config_hashes(repo_root),
        "versions": package_versions(),
        "cpu_count": os.cpu_count(),
        "thread_environment": budget.thread_environment(),
        "stage": settings["stage"],
    }


def execute_run(
    repo_root: Path,
    plan: rp.Plan,
    units: list[Unit],
    job: Job,
    out_dir: Path,
    run_id: str,
    resume: bool,
    workers: dict[str, int],
    settings: dict,
    filters: dict,
    stop_after: int | None = None,
    show_progress: bool = True,
    stop_factor: float | None = None,
    memory_reader=None,
) -> dict:
    sp.assert_out_dir_allowed(out_dir)
    frozen = guards.check_frozen_files(repo_root, settings["frozen_files"])
    git_state = primary_module.git_state(repo_root)
    if job.requires_clean_repo:
        guards.assert_clean(git_state)
    run_dir = out_dir / run_id
    budget.limit_threads()
    with guards.RunLock(run_dir / settings["files"]["lock"]):
        stop_rule = rs.build_stop_rule(plan.units, units, settings, workers, stop_factor)
        memory_guard = rmem.memory_guard(settings, memory_reader)
        session = session_record(repo_root, settings, job, workers, filters, frozen, git_state)
        session["stop_rule"] = stop_rule.describe()
        session["memory_guard"] = memory_guard.describe()
        manifest = start_manifest(run_dir, settings, run_id, rp.plan_hash(units), session, resume)
        rp.plan_frame(units).to_csv(run_dir / settings["files"]["plan"], index=False)
        previous = read_json(run_dir / settings["files"]["progress"])
        state = {
            "run_id": run_id,
            "status": RUNNING,
            "started_at": session["started_at"],
            "started_monotonic": time.monotonic(),
            "elapsed_before": previous.get("elapsed_seconds_all_sessions", 0.0),
        }
        outcome = run_units(
            units,
            job,
            run_dir,
            settings,
            workers,
            plan.seeds,
            state,
            stop_after,
            show_progress,
            stop_rule,
            memory_guard,
        )
        end_manifest(run_dir, settings, manifest, outcome)
    return {"run_dir": run_dir, "outcome": asdict(outcome), "manifest": manifest}
