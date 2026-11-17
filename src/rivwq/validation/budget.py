from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import queue
import signal
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import threadpoolctl
import tqdm
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from rivwq.matching import primary as primary_module
from rivwq.validation import amendments as am
from rivwq.validation import features as ft
from rivwq.validation import splits as sp

REPO_ROOT = sp.REPO_ROOT
CONFIG_PATH = REPO_ROOT / "config" / "validation_budget.yaml"
RANDOM_FOREST = "random_forest"
HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"
MIDDLE = "middle"
LEVEL_POSITIONS = {"low": 0, MIDDLE: 1, "high": 2}
SIZE_FEATURES = "size_features"
PARAMETERS = "parameters"
CHECK = "check"
THROUGHPUT = "throughput"
RF_N_JOBS = "rf_n_jobs"
SINGLE_SECTIONS = (SIZE_FEATURES, PARAMETERS, CHECK)
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
MEASUREMENTS_FILE = "measurements.csv"
PLAN_FILE = "plan.csv"
PROGRESS_FILE = "progress.json"
PROVENANCE_FILE = "provenance.json"
SPLIT_COLUMNS = ("outer_fold", "fold", "role", sp.ROW_INDEX)
COMPLETE_CASE_COLUMNS = (sp.ROW_INDEX,)
COMPLETE_CASE_GROUP_COLUMNS = (sp.ROW_INDEX, sp.SITE, sp.DATE)
PROPOSAL_GROUPINGS = ("site", "year")
HEADLINE_SCHEME = "headline"
SAME_DATE_SCHEME = "same_date"
COMPLETE_CASE_RULE = "Full"
SAME_DATE_SPLIT = "sensitivity_same_date_exclusion"
MEASUREMENT_COLUMNS = [
    "measurement_id",
    "section",
    "learner",
    "config_name",
    "params",
    "n_train",
    "n_features",
    "n_predict",
    "repeat",
    "workers",
    "learner_n_jobs",
    "fits",
    "fit_seconds",
    "predict_seconds",
    "wall_seconds",
    "fits_per_hour",
    "fit_seconds_median",
    "fit_seconds_min",
    "fit_seconds_max",
    "baseline_rss_mb",
    "peak_rss_mb",
    "peak_reset",
    "peak_rss_mb_max_worker",
    "peak_rss_mb_sum_workers",
    "mem_available_min_mb",
    "swap_used_increase_mb",
    "memory_flag",
    "finished_at",
]
SECONDS_PER_HOUR = 3600.0
MIB_PER_GIB = 1024.0
KIB_PER_MIB = 1024.0
UNIT_SCALE = 1.0e-6


class BudgetConfigError(RuntimeError):
    pass


class PlanMismatchError(RuntimeError):
    pass


class WorkerError(RuntimeError):
    pass


class InnerFoldCountError(RuntimeError):
    pass


class SplitColumnError(RuntimeError):
    pass


class MissingMeasurementError(RuntimeError):
    pass


class FoldShapeError(RuntimeError):
    pass


@dataclass
class Measurement:
    section: str
    learner: str
    config_name: str
    params: dict
    n_train: int
    n_features: int
    repeat: int = 0
    workers: int = 1
    learner_n_jobs: int = 1
    fits: int = 1
    estimate_seconds: float = field(default=0.0, compare=False)

    @property
    def measurement_id(self) -> str:
        return (
            f"{self.section}|{self.learner}|{self.config_name}|n{self.n_train}"
            f"|p{self.n_features}|w{self.workers}|j{self.learner_n_jobs}|r{self.repeat}"
        )


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def learner_levels(config: dict, learner: str, mode: str) -> dict:
    levels = dict(config["learners"][learner]["levels"])
    overrides = config["runs"][mode]["level_overrides"].get(learner, {})
    levels.update(overrides)
    for name, values in levels.items():
        if len(values) != len(LEVEL_POSITIONS):
            raise BudgetConfigError(f"{learner} {name}: expected low, middle and high values")
    return levels


def level_value(levels: dict, name: str, label: str):
    return levels[name][LEVEL_POSITIONS[label]]


def middle_params(levels: dict) -> dict:
    return {name: level_value(levels, name, MIDDLE) for name in levels}


def parameter_configs(config: dict, learner: str, mode: str) -> dict[str, dict]:
    levels = learner_levels(config, learner, mode)
    middle = middle_params(levels)
    result = {}
    for name in levels:
        for label in ("low", "high"):
            changed = dict(middle)
            changed[name] = level_value(levels, name, label)
            result[f"{name}_{label}"] = changed
    for corner, labels in config["learners"][learner]["corners"].items():
        result[corner] = {name: level_value(levels, name, labels[name]) for name in levels}
    return result


def model_params(config: dict, learner: str, mode: str, config_name: str) -> dict:
    if config_name == MIDDLE:
        return middle_params(learner_levels(config, learner, mode))
    return parameter_configs(config, learner, mode)[config_name]


def repeats_for(size: int, run: dict) -> int:
    if size <= run["small_size_max"]:
        return run["repeats_small"]
    return run["repeats_large"]


def assert_run_consistent(run: dict) -> None:
    if len(run["sizes"]) < 1 or sorted(run["sizes"]) != list(run["sizes"]):
        raise BudgetConfigError("sizes must be sorted")
    if not set(run["parameter_sizes"]) <= set(run["sizes"]):
        raise BudgetConfigError("parameter sizes must be among the sizes")
    if run["parameter_feature_count"] not in run["feature_counts"]:
        raise BudgetConfigError("the parameter feature count must be among the feature counts")


def size_feature_plan(config: dict, mode: str, run: dict) -> list[Measurement]:
    plan = []
    for learner in config["learners"]:
        middle = model_params(config, learner, mode, MIDDLE)
        for size in run["sizes"]:
            for features in run["feature_counts"]:
                for repeat in range(repeats_for(size, run)):
                    plan.append(
                        Measurement(SIZE_FEATURES, learner, MIDDLE, middle, size, features, repeat)
                    )
    return plan


def parameter_plan(config: dict, mode: str, run: dict) -> list[Measurement]:
    plan = []
    features = run["parameter_feature_count"]
    for learner in config["learners"]:
        for size in run["parameter_sizes"]:
            for name, params in parameter_configs(config, learner, mode).items():
                for repeat in range(repeats_for(size, run)):
                    plan.append(
                        Measurement(PARAMETERS, learner, name, params, size, features, repeat)
                    )
    return plan


def check_plan(config: dict, mode: str, run: dict) -> list[Measurement]:
    plan = []
    for learner in config["learners"]:
        configs = parameter_configs(config, learner, mode)
        for corner in config["learners"][learner]["corners"]:
            for size in run["check_sizes"]:
                for features in run["check_feature_counts"]:
                    for repeat in range(run["check_repeats"]):
                        plan.append(
                            Measurement(
                                CHECK, learner, corner, configs[corner], size, features, repeat
                            )
                        )
    return plan


def throughput_plan(config: dict, mode: str, run: dict) -> list[Measurement]:
    plan = []
    size, features = run["throughput_size"], run["throughput_feature_count"]
    for learner in config["learners"]:
        middle = model_params(config, learner, mode, MIDDLE)
        for workers in run["throughput_workers"]:
            plan.append(
                Measurement(
                    THROUGHPUT,
                    learner,
                    MIDDLE,
                    middle,
                    size,
                    features,
                    workers=workers,
                    fits=run["throughput_fits_per_worker"],
                )
            )
    if RANDOM_FOREST not in config["learners"]:
        return plan
    middle = model_params(config, RANDOM_FOREST, mode, MIDDLE)
    for jobs in run["rf_n_jobs"]:
        plan.append(
            Measurement(
                RF_N_JOBS,
                RANDOM_FOREST,
                MIDDLE,
                middle,
                size,
                features,
                learner_n_jobs=jobs,
                fits=run["rf_n_jobs_fits"],
            )
        )
    return plan


def build_plan(config: dict, mode: str) -> list[Measurement]:
    run = config["runs"][mode]
    assert_run_consistent(run)
    plan = []
    for section_plan in (size_feature_plan, parameter_plan, check_plan, throughput_plan):
        plan.extend(section_plan(config, mode, run))
    ids = [item.measurement_id for item in plan]
    if len(ids) != len(set(ids)):
        raise BudgetConfigError("measurement ids are not unique")
    for item in plan:
        item.estimate_seconds = estimate_seconds(item, config)
    return plan


def split_count(fraction: float, features: int) -> int:
    return max(1, int(fraction * features))


def single_fit_estimate(learner: str, params: dict, rows: int, features: int, estimate: dict):
    if learner == RANDOM_FOREST:
        tried = split_count(params["max_features"], features)
        work = rows * math.log2(max(rows, 2)) * tried * UNIT_SCALE
        per_tree = estimate["random_forest_seconds_per_tree"]
        per_tree += estimate["random_forest_seconds_per_tree_unit"] * work
        return params["n_estimators"] * per_tree
    work = rows * features * UNIT_SCALE
    per_iteration = estimate["hist_gradient_boosting_seconds_per_iteration"]
    per_iteration += estimate["hist_gradient_boosting_seconds_per_iteration_unit"] * work
    return params["max_iter"] * per_iteration


def estimate_seconds(item: Measurement, config: dict) -> float:
    estimate = config["estimate"]
    one = single_fit_estimate(item.learner, item.params, item.n_train, item.n_features, estimate)
    if item.section in SINGLE_SECTIONS:
        return one
    return estimate["process_start_seconds"] + item.fits * one


def plan_hash(plan: list[Measurement], config: dict, mode: str) -> str:
    payload = {
        "mode": mode,
        "synthetic": config["synthetic"],
        "fixed": {name: config["learners"][name]["fixed"] for name in config["learners"]},
        "measurements": [[item.measurement_id, item.params, item.fits] for item in plan],
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def synthetic_data(
    rows: int, features: int, predict_rows: int, synthetic: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    generator = np.random.default_rng(synthetic["seed"])
    total = rows + predict_rows
    x = generator.standard_normal((total, features))
    signal_part = np.sin(x[:, : synthetic["signal_features"]]).sum(axis=1)
    y = signal_part + synthetic["noise_sd"] * generator.standard_normal(total)
    return x[:rows], y[:rows], x[rows:]


def make_model(learner: str, params: dict, fixed: dict, learner_n_jobs: int, seed: int):
    if learner == RANDOM_FOREST:
        return RandomForestRegressor(**params, **fixed, n_jobs=learner_n_jobs, random_state=seed)
    if learner == HIST_GRADIENT_BOOSTING:
        return HistGradientBoostingRegressor(**params, **fixed, random_state=seed)
    raise BudgetConfigError(f"unknown learner {learner}")


def status_mb(name: str) -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(f"{name}:"):
                    return float(line.split()[1]) / KIB_PER_MIB
    except OSError:
        return float("nan")
    return float("nan")


def reset_peak() -> bool:
    try:
        with open("/proc/self/clear_refs", "w", encoding="utf-8") as handle:
            handle.write("5")
        return True
    except OSError:
        return False


def meminfo_mb() -> dict[str, float]:
    values = {}
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                name, rest = line.split(":", 1)
                values[name] = float(rest.split()[0]) / KIB_PER_MIB
    except OSError:
        return {}
    return values


def swap_used_mb(info: dict[str, float]) -> float:
    if "SwapTotal" not in info:
        return float("nan")
    return info["SwapTotal"] - info["SwapFree"]


def ignore_interrupt() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def task_for(item: Measurement, config: dict) -> dict:
    return {
        "learner": item.learner,
        "params": item.params,
        "fixed": config["learners"][item.learner]["fixed"],
        "n_train": item.n_train,
        "n_features": item.n_features,
        "learner_n_jobs": item.learner_n_jobs,
        "fits": item.fits,
        "synthetic": config["synthetic"],
        "warmup_rows": config["monitor"]["warmup_rows"],
    }


def timed_fit(task: dict, x_train: np.ndarray, y_train: np.ndarray):
    model = make_model(
        task["learner"],
        task["params"],
        task["fixed"],
        task["learner_n_jobs"],
        task["synthetic"]["model_seed"],
    )
    started = time.perf_counter()
    model.fit(x_train, y_train)
    return model, time.perf_counter() - started


def measure_single(task: dict) -> dict:
    synthetic = task["synthetic"]
    with threadpoolctl.threadpool_limits(limits=1):
        peak_reset = reset_peak()
        baseline = status_mb("VmRSS")
        x_train, y_train, x_predict = synthetic_data(
            task["n_train"], task["n_features"], synthetic["predict_rows"], synthetic
        )
        model, fit_seconds = timed_fit(task, x_train, y_train)
        started = time.perf_counter()
        model.predict(x_predict)
        predict_seconds = time.perf_counter() - started
        peak = status_mb("VmHWM")
    return {
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "n_predict": synthetic["predict_rows"],
        "baseline_rss_mb": baseline,
        "peak_rss_mb": peak,
        "peak_reset": peak_reset,
    }


def throughput_worker(task: dict, barrier, results) -> None:
    ignore_interrupt()
    synthetic = task["synthetic"]
    with threadpoolctl.threadpool_limits(limits=1):
        x_train, y_train, _ = synthetic_data(task["n_train"], task["n_features"], 0, synthetic)
        rows = task["warmup_rows"]
        timed_fit(task, x_train[:rows], y_train[:rows])
        peak_reset = reset_peak()
        baseline = status_mb("VmRSS")
        barrier.wait()
        started = time.monotonic()
        fit_times = [timed_fit(task, x_train, y_train)[1] for _ in range(task["fits"])]
        ended = time.monotonic()
        peak = status_mb("VmHWM")
    results.put(
        {
            "started": started,
            "ended": ended,
            "fit_times": fit_times,
            "baseline_rss_mb": baseline,
            "peak_rss_mb": peak,
            "peak_reset": peak_reset,
        }
    )


def summarize_throughput(results: list[dict], memory: dict, monitor: dict) -> dict:
    fit_times = [value for result in results for value in result["fit_times"]]
    wall = max(result["ended"] for result in results) - min(r["started"] for r in results)
    peaks = [result["peak_rss_mb"] for result in results]
    summary = {
        "wall_seconds": wall,
        "fits_per_hour": len(fit_times) / wall * SECONDS_PER_HOUR if wall > 0 else float("nan"),
        "fit_seconds_median": float(np.median(fit_times)),
        "fit_seconds_min": float(np.min(fit_times)),
        "fit_seconds_max": float(np.max(fit_times)),
        "baseline_rss_mb": float(np.max([result["baseline_rss_mb"] for result in results])),
        "peak_rss_mb_max_worker": float(np.max(peaks)),
        "peak_rss_mb_sum_workers": float(np.sum(peaks)),
        "peak_reset": all(result["peak_reset"] for result in results),
        "mem_available_min_mb": memory["available_min"],
        "swap_used_increase_mb": memory["swap_increase"],
    }
    summary["memory_flag"] = memory_flag(summary, monitor)
    return summary


def memory_flag(summary: dict, monitor: dict) -> str:
    flags = []
    limit_mb = monitor["memory_limit_gib"] * MIB_PER_GIB
    if summary["peak_rss_mb_sum_workers"] >= monitor["memory_flag_fraction"] * limit_mb:
        flags.append("near_limit")
    if summary["swap_used_increase_mb"] > monitor["swap_increase_flag_mb"]:
        flags.append("swap")
    return "+".join(flags)


def run_throughput(task: dict, workers: int, monitor: dict, context) -> dict:
    barrier = context.Barrier(workers)
    results_queue = context.Queue()
    processes = [
        context.Process(target=throughput_worker, args=(task, barrier, results_queue))
        for _ in range(workers)
    ]
    info = meminfo_mb()
    swap_start = swap_used_mb(info)
    memory = {"available_min": info.get("MemAvailable", float("nan")), "swap_peak": swap_start}
    results = []
    try:
        for process in processes:
            process.start()
        while len(results) < workers:
            try:
                results.append(results_queue.get(timeout=monitor["memory_poll_seconds"]))
            except queue.Empty:
                failed = [p.exitcode for p in processes if p.exitcode not in (None, 0)]
                if failed:
                    raise WorkerError(f"throughput worker exited with {failed}") from None
            info = meminfo_mb()
            memory["available_min"] = min(
                memory["available_min"], info.get("MemAvailable", float("nan"))
            )
            memory["swap_peak"] = max(memory["swap_peak"], swap_used_mb(info))
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
    memory["swap_increase"] = memory["swap_peak"] - swap_start
    return summarize_throughput(results, memory, monitor)


def warmup_task(task: dict) -> dict:
    return {**task, "n_train": min(task["warmup_rows"], task["n_train"])}


class LocalExecutor:
    def __init__(self, monitor: dict):
        self.monitor = monitor
        self.context = mp.get_context("spawn")
        self.pool = None
        self.warmed = set()

    def __enter__(self) -> LocalExecutor:
        self.pool = self.context.Pool(1, initializer=ignore_interrupt)
        return self

    def __exit__(self, *exc) -> None:
        self.pool.terminate()
        self.pool.join()

    def single(self, task: dict) -> dict:
        if task["learner"] not in self.warmed:
            self.pool.apply_async(measure_single, (warmup_task(task),)).get()
            self.warmed.add(task["learner"])
        return self.pool.apply_async(measure_single, (task,)).get()

    def throughput(self, task: dict, workers: int) -> dict:
        return run_throughput(task, workers, self.monitor, self.context)


def measurement_row(item: Measurement, result: dict) -> dict:
    row = {column: "" for column in MEASUREMENT_COLUMNS}
    row.update(
        {
            "measurement_id": item.measurement_id,
            "section": item.section,
            "learner": item.learner,
            "config_name": item.config_name,
            "params": json.dumps(item.params, sort_keys=True),
            "n_train": item.n_train,
            "n_features": item.n_features,
            "repeat": item.repeat,
            "workers": item.workers,
            "learner_n_jobs": item.learner_n_jobs,
            "fits": item.workers * item.fits,
            "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    )
    row.update({key: value for key, value in result.items() if key in row})
    return row


def append_row(path: Path, row: dict) -> None:
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MEASUREMENT_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def drop_partial_row(path: Path) -> None:
    if not path.exists():
        return
    content = path.read_bytes()
    if content and not content.endswith(b"\n"):
        path.write_bytes(content[: content.rfind(b"\n") + 1])


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return set()
        if header != MEASUREMENT_COLUMNS:
            raise PlanMismatchError(f"{path} has unexpected columns")
        return {row[0] for row in reader if len(row) == len(MEASUREMENT_COLUMNS)}


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def plan_table(plan: list[Measurement]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "measurement_id": item.measurement_id,
                "section": item.section,
                "learner": item.learner,
                "config_name": item.config_name,
                "n_train": item.n_train,
                "n_features": item.n_features,
                "workers": item.workers,
                "learner_n_jobs": item.learner_n_jobs,
                "fits": item.workers * item.fits,
                "estimate_seconds": round(item.estimate_seconds, 3),
            }
            for item in plan
        ]
    )


def plan_summary(plan: list[Measurement]) -> pd.DataFrame:
    table = plan_table(plan)
    summary = table.groupby("section", sort=False).agg(
        measurements=("measurement_id", "size"), estimate_seconds=("estimate_seconds", "sum")
    )
    summary["estimate_minutes"] = (summary["estimate_seconds"] / 60).round(1)
    return summary.reset_index()


def dry_run_text(plan: list[Measurement], mode: str) -> str:
    table = plan_table(plan)
    summary = plan_summary(plan)
    total = table["estimate_seconds"].sum()
    lines = [
        f"mode {mode}: {len(plan)} measurements, rough estimate {total / 60:.1f} minutes",
        "throughput estimates assume no slowdown under load; the real time is longer",
        "",
        summary.to_string(index=False),
        "",
        table.to_string(index=False),
    ]
    return "\n".join(lines)


def thread_environment() -> dict[str, str]:
    return {name: os.environ.get(name, "") for name in THREAD_VARIABLES}


def limit_threads() -> None:
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def machine_info() -> dict:
    info = meminfo_mb()
    affinity = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    return {
        "cpu_count": os.cpu_count(),
        "cpu_affinity_count": len(affinity) if affinity is not None else None,
        "mem_total_mb": info.get("MemTotal"),
        "swap_total_mb": info.get("SwapTotal"),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }


def versions() -> dict:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "threadpoolctl": threadpoolctl.__version__,
        "tqdm": tqdm.__version__,
    }


def now_text() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def assert_resumable(out_dir: Path, digest: str) -> None:
    previous = read_json(out_dir / PROGRESS_FILE).get("plan_hash")
    has_rows = bool(done_ids(out_dir / MEASUREMENTS_FILE))
    if has_rows and previous != digest:
        raise PlanMismatchError(f"{out_dir} holds results of a different plan; use a new --out-dir")


def progress_payload(status: str, done: int, total: int, remaining: float, **extra) -> dict:
    return {
        "status": status,
        "done": done,
        "total": total,
        "remaining_estimate_seconds": round(remaining, 1),
        "updated_at": now_text(),
        **extra,
    }


def start_provenance(out_dir: Path, config: dict, mode: str, digest: str, config_path: Path):
    path = out_dir / PROVENANCE_FILE
    provenance = read_json(path)
    session = {"started_at": now_text(), "git": primary_module.git_state(REPO_ROOT)}
    provenance.update(
        {
            "mode": mode,
            "plan_hash": digest,
            "config_path": str(config_path),
            "config_sha256": primary_module.file_sha256(config_path),
            "config_of_run": {
                "synthetic": config["synthetic"],
                "learners": config["learners"],
                "resolved_levels": {
                    learner: learner_levels(config, learner, mode) for learner in config["learners"]
                },
                "run": config["runs"][mode],
                "estimate": config["estimate"],
                "monitor": config["monitor"],
            },
            "versions": versions(),
            "machine": machine_info(),
            "thread_environment": thread_environment(),
            "git": session["git"],
        }
    )
    provenance.setdefault("sessions", []).append(session)
    write_json(path, provenance)
    return provenance


def end_provenance(out_dir: Path, provenance: dict, status: str) -> None:
    csv_path = out_dir / MEASUREMENTS_FILE
    session = provenance["sessions"][-1]
    session["ended_at"] = now_text()
    session["status"] = status
    provenance["started_at"] = provenance["sessions"][0]["started_at"]
    provenance["ended_at"] = session["ended_at"]
    provenance["status"] = status
    provenance["measurements_csv"] = MEASUREMENTS_FILE
    provenance["measurements_sha256"] = (
        primary_module.file_sha256(csv_path) if csv_path.exists() else None
    )
    write_json(out_dir / PROVENANCE_FILE, provenance)


def run_benchmark(
    plan: list[Measurement],
    config: dict,
    mode: str,
    out_dir: Path,
    executor,
    config_path: Path = CONFIG_PATH,
    show_progress: bool = True,
) -> dict:
    sp.assert_out_dir_allowed(out_dir)
    digest = plan_hash(plan, config, mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_resumable(out_dir, digest)
    plan_table(plan).to_csv(out_dir / PLAN_FILE, index=False)
    csv_path = out_dir / MEASUREMENTS_FILE
    drop_partial_row(csv_path)
    finished = done_ids(csv_path)
    pending = [item for item in plan if item.measurement_id not in finished]
    done_estimate = sum(i.estimate_seconds for i in plan if i.measurement_id in finished)
    total_estimate = sum(item.estimate_seconds for item in plan)
    provenance = start_provenance(out_dir, config, mode, digest, config_path)
    done = len(plan) - len(pending)
    bar = tqdm.tqdm(
        total=round(total_estimate, 1),
        initial=round(done_estimate, 1),
        unit="est-s",
        disable=not show_progress,
    )
    status, measured = "finished", []
    progress_path = out_dir / PROGRESS_FILE
    try:
        for item in pending:
            write_json(
                progress_path,
                progress_payload(
                    "running",
                    done,
                    len(plan),
                    total_estimate - done_estimate,
                    plan_hash=digest,
                    current=item.measurement_id,
                ),
            )
            task = task_for(item, config)
            if item.section in SINGLE_SECTIONS:
                result = executor.single(task)
            else:
                result = executor.throughput(task, item.workers)
            append_row(csv_path, measurement_row(item, result))
            measured.append(item.measurement_id)
            done += 1
            done_estimate += item.estimate_seconds
            bar.set_postfix_str(item.measurement_id, refresh=False)
            bar.update(round(item.estimate_seconds, 1))
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        bar.close()
        write_json(
            progress_path,
            progress_payload(
                status, done, len(plan), total_estimate - done_estimate, plan_hash=digest
            ),
        )
        end_provenance(out_dir, provenance, status)
    return {"status": status, "measured": measured, "skipped": sorted(finished), "done": done}


def assert_split_read_list(
    columns: tuple[str, ...], allowed: tuple[str, ...] = SPLIT_COLUMNS
) -> None:
    forbidden = set(columns) & ft.TARGET_VALUE_COLUMNS
    unexpected = set(columns) - set(allowed)
    if forbidden or unexpected:
        raise SplitColumnError(f"refused to read columns {sorted(forbidden | unexpected)}")


def read_columns(
    path: Path, columns: tuple[str, ...], allowed: tuple[str, ...] = SPLIT_COLUMNS
) -> pd.DataFrame:
    assert_split_read_list(columns, allowed)
    return pd.read_parquet(path, columns=list(columns))


def complete_case_groups(features_dir: Path, target: str) -> pd.DataFrame:
    path = features_dir / ft.output_name(target, COMPLETE_CASE_RULE)
    rows = read_columns(path, COMPLETE_CASE_GROUP_COLUMNS, COMPLETE_CASE_GROUP_COLUMNS)
    return pd.DataFrame(
        {
            sp.ROW_INDEX: rows[sp.ROW_INDEX],
            "site": rows[sp.SITE].astype(str),
            "year": pd.to_datetime(rows[sp.DATE]).dt.year.astype(str),
        }
    )


def leave_one_out_inner_sizes(labels: pd.Series, scheme: str) -> pd.DataFrame:
    counts = labels.value_counts().sort_index()
    total = int(counts.sum())
    rows = [
        {
            "outer_fold": f"{scheme}:{outer}",
            "fold": inner,
            "train_rows_all": pd.NA,
            "train_rows": total - int(counts[outer]) - int(counts[inner]),
        }
        for outer in counts.index
        for inner in counts.index
        if inner != outer
    ]
    return pd.DataFrame(rows)


def assert_outer_matches_groups(outer_sizes: pd.DataFrame, labels: pd.Series, scheme: str):
    counts = labels.value_counts()
    expected = {str(label): int(counts.sum() - count) for label, count in counts.items()}
    found = dict(zip(outer_sizes["fold"].astype(str), outer_sizes["train_rows"], strict=True))
    if found != expected:
        raise FoldShapeError(f"{scheme}: outer folds in the split file differ from the groups")


def complete_case_index(features_dir: Path, target: str) -> pd.Index:
    path = features_dir / ft.output_name(target, COMPLETE_CASE_RULE)
    return pd.Index(read_columns(path, COMPLETE_CASE_COLUMNS)[sp.ROW_INDEX])


def train_sizes(split: pd.DataFrame, complete: pd.Index, fold_columns: list[str]) -> pd.DataFrame:
    frame = split.copy()
    frame["train"] = frame["role"] == sp.TRAIN
    frame["train_complete_case"] = frame["train"] & frame[sp.ROW_INDEX].isin(complete)
    sizes = frame.groupby(fold_columns, sort=True, dropna=False).agg(
        train_rows_all=("train", "sum"), train_rows=("train_complete_case", "sum")
    )
    return sizes.reset_index()


def headline_file(settings: dict, target: str) -> str:
    return f"headline_{settings['splits']['headline']['scheme']}__{target}.parquet"


def inner_file(settings: dict, target: str) -> str:
    return f"inner_{settings['splits']['inner']['scheme']}__{target}.parquet"


def same_date_file(target: str) -> str:
    return f"{SAME_DATE_SPLIT}__{target}.parquet"


def expected_inner_folds(settings: dict, target: str) -> int:
    groups = settings["targets"][target]["cv_groups"]
    return groups * (groups - 1)


def shape_rows(
    sizes: pd.DataFrame, target: str, design: str, scheme: str, prefix: str = ""
) -> pd.DataFrame:
    outer = sizes["outer_fold"] if "outer_fold" in sizes else pd.Series(pd.NA, index=sizes.index)
    outer = outer.where(outer.notna(), prefix + sizes["fold"].astype(str))
    frame = pd.DataFrame(
        {
            "target": target,
            "design": design,
            "scheme": scheme,
            "outer_fold": outer,
            "fold": sizes["fold"].astype(str),
            "train_rows_all": sizes["train_rows_all"].astype("Int64"),
            "train_rows": sizes["train_rows"].astype(int),
        }
    )
    return frame


def station_target_shape(
    splits_dir: Path, features_dir: Path, settings: dict, target: str, proposal: dict | None
) -> list[pd.DataFrame]:
    groups = complete_case_groups(features_dir, target)
    complete = pd.Index(groups[sp.ROW_INDEX])
    parts = []
    for name in ft.split_files(settings)[target]:
        split = read_columns(splits_dir / name, SPLIT_COLUMNS)
        scheme = name.removesuffix(f"__{target}.parquet")
        outer_sizes = train_sizes(split, complete, ["fold"])
        parts.append(shape_rows(outer_sizes, target, "outer", scheme, f"{scheme}:"))
        if proposal is None:
            continue
        grouping = proposal[scheme]
        if grouping not in PROPOSAL_GROUPINGS:
            raise BudgetConfigError(f"{scheme}: unknown inner grouping {grouping}")
        assert_outer_matches_groups(outer_sizes, groups[grouping], scheme)
        parts.append(
            shape_rows(leave_one_out_inner_sizes(groups[grouping], scheme), target, "inner", scheme)
        )
    return parts


def real_shape(
    splits_dir: Path, features_dir: Path, settings: dict, fchl_proposal: dict | None = None
) -> pd.DataFrame:
    parts = []
    for target in sp.headline_targets(settings):
        complete = complete_case_index(features_dir, target)
        headline = read_columns(splits_dir / headline_file(settings, target), SPLIT_COLUMNS)
        parts.append(
            shape_rows(train_sizes(headline, complete, ["fold"]), target, "outer", HEADLINE_SCHEME)
        )
        same_date = read_columns(splits_dir / same_date_file(target), SPLIT_COLUMNS)
        same_date_sizes = train_sizes(same_date, complete, ["fold"])
        parts.append(shape_rows(same_date_sizes, target, "outer_same_date", SAME_DATE_SCHEME))
        inner = read_columns(splits_dir / inner_file(settings, target), SPLIT_COLUMNS)
        inner_sizes = train_sizes(inner, complete, ["outer_fold", "fold"])
        if len(inner_sizes) != expected_inner_folds(settings, target):
            raise InnerFoldCountError(
                f"{target}: {len(inner_sizes)} inner folds, expected "
                f"{expected_inner_folds(settings, target)}"
            )
        parts.append(shape_rows(inner_sizes, target, "inner", HEADLINE_SCHEME))
    for target in sp.station_targets(settings):
        parts.extend(
            station_target_shape(splits_dir, features_dir, settings, target, fchl_proposal)
        )
    return pd.concat(parts, ignore_index=True)


def sum_or_missing(values: pd.Series):
    return values.sum(min_count=1)


def shape_summary(shape: pd.DataFrame) -> pd.DataFrame:
    grouped = shape.groupby(["target", "design", "scheme"], sort=False)
    summary = grouped.agg(
        folds=("fold", "size"),
        outer_folds=("outer_fold", "nunique"),
        train_rows_min=("train_rows", "min"),
        train_rows_median=("train_rows", "median"),
        train_rows_max=("train_rows", "max"),
        train_rows_sum=("train_rows", "sum"),
        train_rows_all_min=("train_rows_all", "min"),
        train_rows_all_max=("train_rows_all", "max"),
        train_rows_all_sum=("train_rows_all", sum_or_missing),
    )
    return summary.reset_index()


def read_measurements(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"measurement_id": str, "memory_flag": str})


def single_fit_table(measurements: pd.DataFrame) -> pd.DataFrame:
    single = measurements[measurements["section"].isin(SINGLE_SECTIONS)]
    grouped = single.groupby(["learner", "config_name", "n_train", "n_features"], sort=True)
    table = grouped.agg(
        median=("fit_seconds", "median"),
        low=("fit_seconds", "min"),
        high=("fit_seconds", "max"),
        repeats=("fit_seconds", "size"),
        predict_median=("predict_seconds", "median"),
        peak_rss_mb=("peak_rss_mb", "max"),
    )
    return table.reset_index()


def interpolate_log(xs: list[float], ys: list[float], x: float) -> float:
    if len(xs) == 1:
        return float(ys[0])
    position = min(max(int(np.searchsorted(xs, x)) - 1, 0), len(xs) - 2)
    x0, x1 = math.log(xs[position]), math.log(xs[position + 1])
    y0, y1 = math.log(ys[position]), math.log(ys[position + 1])
    return math.exp(y0 + (y1 - y0) / (x1 - x0) * (math.log(x) - x0))


def interpolate_linear(xs: list[float], ys: list[float], x: float) -> float:
    if len(xs) == 1:
        return float(ys[0])
    position = min(max(int(np.searchsorted(xs, x)) - 1, 0), len(xs) - 2)
    slope = (ys[position + 1] - ys[position]) / (xs[position + 1] - xs[position])
    return float(ys[position] + slope * (x - xs[position]))


class FitTimeModel:
    def __init__(self, table: pd.DataFrame, parameter_features: int):
        self.parameter_features = parameter_features
        self.curves = {}
        for (learner, config_name, features), group in table.groupby(
            ["learner", "config_name", "n_features"], sort=True
        ):
            group = group.sort_values("n_train")
            for stat in ("low", "median", "high"):
                self.curves[(learner, config_name, int(features), stat)] = (
                    group["n_train"].astype(float).tolist(),
                    group[stat].astype(float).tolist(),
                )
        self.middle_features = {
            learner: sorted(
                int(features)
                for (name, config_name, features, stat) in self.curves
                if name == learner and config_name == MIDDLE and stat == "median"
            )
            for learner in table["learner"].unique()
        }

    def curve(self, learner: str, config_name: str, features: int, stat: str):
        key = (learner, config_name, int(features), stat)
        if key not in self.curves:
            raise MissingMeasurementError(f"no {learner} {config_name} p={features} measurements")
        return self.curves[key]

    def base(self, learner: str, rows: float, features: float, stat: str) -> float:
        measured = self.middle_features[learner]
        if not measured:
            raise MissingMeasurementError(f"no {learner} middle measurements")
        at_features = [
            interpolate_log(*self.curve(learner, MIDDLE, p, stat), rows) for p in measured
        ]
        return interpolate_linear([float(p) for p in measured], at_features, float(features))

    def ratio(self, learner: str, level: str, rows: float, stat: str) -> float:
        if level == MIDDLE:
            return 1.0
        sizes, level_times = self.curve(learner, level, self.parameter_features, stat)
        middle = self.curve(learner, MIDDLE, self.parameter_features, stat)
        ratios = [
            value / interpolate_log(*middle, size)
            for size, value in zip(sizes, level_times, strict=True)
        ]
        clipped = min(max(rows, sizes[0]), sizes[-1])
        return interpolate_log(sizes, ratios, clipped)

    def seconds(self, learner: str, level: str, rows: float, features: float, stat: str):
        return self.base(learner, rows, features, stat) * self.ratio(learner, level, rows, stat)


def interpolation_errors(table: pd.DataFrame, parameter_features: int) -> pd.DataFrame:
    model = FitTimeModel(table, parameter_features)
    rows = []
    middle = table[table["config_name"] == MIDDLE]
    for (learner, features), group in middle.groupby(["learner", "n_features"], sort=True):
        group = group.sort_values("n_train")
        sizes, times = group["n_train"].tolist(), group["median"].tolist()
        for position in range(1, len(sizes) - 1):
            kept_sizes = sizes[:position] + sizes[position + 1 :]
            kept_times = times[:position] + times[position + 1 :]
            predicted = interpolate_log(kept_sizes, kept_times, sizes[position])
            rows.append(
                error_row(
                    "leave_one_size_out",
                    learner,
                    MIDDLE,
                    sizes[position],
                    features,
                    times[position],
                    predicted,
                )
            )
    checks = table[(table["config_name"] != MIDDLE) & (table["n_features"] != parameter_features)]
    for record in checks.itertuples():
        predicted = model.seconds(
            record.learner, record.config_name, record.n_train, record.n_features, "median"
        )
        rows.append(
            error_row(
                "separable_ratio_check",
                record.learner,
                record.config_name,
                record.n_train,
                record.n_features,
                record.median,
                predicted,
            )
        )
    return pd.DataFrame(rows)


def error_row(kind, learner, config_name, rows, features, measured, predicted) -> dict:
    return {
        "kind": kind,
        "learner": learner,
        "config_name": config_name,
        "n_train": int(rows),
        "n_features": int(features),
        "measured_seconds": measured,
        "predicted_seconds": predicted,
        "relative_error": (predicted - measured) / measured,
    }


def throughput_speedups(measurements: pd.DataFrame, learner: str) -> dict[int, float]:
    rows = measurements[
        (measurements["section"] == THROUGHPUT) & (measurements["learner"] == learner)
    ]
    rates = dict(zip(rows["workers"].astype(int), rows["fits_per_hour"], strict=True))
    if 1 not in rates:
        raise MissingMeasurementError(f"{learner}: no single-worker throughput")
    return {workers: rate / rates[1] for workers, rate in sorted(rates.items())}


def worker_peak_mb(table: pd.DataFrame, learner: str, level: str) -> float:
    rows = table[(table["learner"] == learner) & (table["config_name"] == level)]
    return float(rows["peak_rss_mb"].max())


def choose_workers(
    speedups: dict[int, float], threads: int, memory_gib: float, peak_mb: float
) -> dict:
    memory_workers = int(memory_gib * MIB_PER_GIB // peak_mb) if peak_mb > 0 else threads
    within_threads = {k: s for k, s in speedups.items() if k <= threads}
    allowed = {k: s for k, s in within_threads.items() if k <= memory_workers}
    if not allowed:
        allowed = {min(speedups): speedups[min(speedups)]}
    workers = max(allowed, key=lambda k: (allowed[k], -k))
    unlimited = max(within_threads, key=lambda k: (within_threads[k], -k), default=workers)
    return {
        "workers": workers,
        "speedup": allowed[workers],
        "memory_workers": memory_workers,
        "memory_limited": unlimited != workers,
    }


def fit_counts(
    inner_folds: int,
    outer_folds: int,
    trials: int,
    seeds: int,
    feature_sets: int,
    learners: int,
) -> dict[str, int]:
    inner = inner_folds * trials * seeds * feature_sets * learners
    outer = outer_folds * seeds * feature_sets * learners
    return {"inner": inner, "outer": outer, "total": inner + outer}


def inner_fit_sizes(shape: pd.DataFrame, target: str, design: dict) -> list[tuple[float, int]]:
    inner = shape[(shape["target"] == target) & (shape["design"] == "inner")]
    if design["kind"] == "all_inner_folds":
        return [(float(rows), 1) for rows in inner["train_rows"]]
    result = []
    for _, group in inner.groupby("outer_fold", sort=True):
        mean_rows = float(group["train_rows"].mean())
        if design["kind"] == "groups_per_fold":
            folds = math.ceil(len(group) / design["groups_per_fold"])
        elif design["kind"] == "random_subset":
            folds = max(1, math.ceil(design["fraction_of_inner_folds"] * len(group)))
        else:
            raise BudgetConfigError(f"unknown inner design {design['kind']}")
        result.append((mean_rows, folds))
    return result


def outer_fit_sizes(shape: pd.DataFrame, target: str) -> list[float]:
    outer = shape[(shape["target"] == target) & (shape["design"] == "outer")]
    return [float(rows) for rows in outer["train_rows"]]


def feature_counts_by_name(names: list[str]) -> list[int]:
    registry = ft.registry_by_name(ft.build_registry(sp.load_config(), am.load_amendments()))
    return [len(registry[name].features) for name in names]


class DesignSeconds:
    def __init__(self, model: FitTimeModel, shape: pd.DataFrame, designs: dict):
        self.model = model
        self.inner = {
            (target, name): inner_fit_sizes(shape, target, design)
            for target in shape["target"].unique()
            for name, design in designs.items()
            if not shape[(shape["target"] == target) & (shape["design"] == "inner")].empty
        }
        self.outer = {target: outer_fit_sizes(shape, target) for target in shape["target"].unique()}
        self.cache = {}

    def sums(self, target, design_name, learner, level, features, stat) -> tuple[float, float]:
        key = (target, design_name, learner, level, features, stat)
        if key not in self.cache:
            seconds = self.model.seconds
            inner = sum(
                folds * seconds(learner, level, rows, features, stat)
                for rows, folds in self.inner[(target, design_name)]
            )
            outer = sum(
                seconds(learner, level, rows, features, stat) for rows in self.outer[target]
            )
            self.cache[key] = (inner, outer)
        return self.cache[key]

    def cpu_seconds(self, targets, design_name, learner, level, counts, trials, seeds, stat):
        total = 0.0
        for target in targets:
            for features in counts:
                inner, outer = self.sums(target, design_name, learner, level, features, stat)
                total += seeds * (trials * inner + outer)
        return total

    def fold_counts(self, targets: list[str], design_name: str) -> tuple[int, int]:
        inner = sum(folds for t in targets for _, folds in self.inner[(t, design_name)])
        outer = sum(len(self.outer[t]) for t in targets)
        return inner, outer


def size_range_flags(table: pd.DataFrame, shape: pd.DataFrame, counts: list[int]) -> str:
    sizes = table["n_train"]
    measured_p = set(int(p) for p in table["n_features"])
    flags = []
    if shape["train_rows"].max() > sizes.max() or shape["train_rows"].min() < sizes.min():
        flags.append("size_extrapolated")
    outside = [p for p in counts if p > max(measured_p) or p < min(measured_p)]
    between = [p for p in counts if p not in measured_p and p not in outside]
    if outside:
        flags.append("features_extrapolated")
    if between:
        flags.append("features_interpolated")
    return "+".join(flags)


def registered_seed_count(settings: dict) -> int:
    return len(settings["learners"]["seeds"])


def seeds_label(seeds: int, registered: int, price: dict) -> str:
    labels = price["seed_labels"]
    return labels["registered"] if seeds == registered else labels["reference"]


def target_label(targets: list[str], price: dict) -> str:
    return "; ".join(f"{target}: {price['target_labels'][target]}" for target in targets)


def design_applies(design: dict, targets: list[str], price: dict) -> bool:
    if design["kind"] == "all_inner_folds":
        return True
    return set(targets) <= set(price["alternative_design_targets"])


def machine_workers(table, speedups, machine: dict, learners: list[str], level: str) -> dict:
    return {
        learner: choose_workers(
            speedups[learner],
            machine["threads"],
            machine["memory_gib"],
            worker_peak_mb(table, learner, level),
        )
        for learner in learners
    }


def price_grid(
    measurements: pd.DataFrame,
    shape: pd.DataFrame,
    price: dict,
    parameter_features: int,
    registered_seeds: int,
) -> pd.DataFrame:
    table = single_fit_table(measurements)
    priced = shape[shape["design"].isin(["outer", "inner"])]
    designs = DesignSeconds(FitTimeModel(table, parameter_features), priced, price["inner_designs"])
    speedups = {
        learner: throughput_speedups(measurements, learner) for learner in table["learner"].unique()
    }
    rows = []
    for feature_option, names in price["feature_set_options"].items():
        counts = feature_counts_by_name(names)
        for target_option, targets in price["target_options"].items():
            flags = size_range_flags(table, priced[priced["target"].isin(targets)], counts)
            for learner_option, learners in price["learner_options"].items():
                for design_name, design in price["inner_designs"].items():
                    if not design_applies(design, targets, price):
                        continue
                    for level in price["parameter_levels"]:
                        for machine_name, machine in price["machines"].items():
                            workers = machine_workers(table, speedups, machine, learners, level)
                            labels = {
                                "option": "option, not a recommendation",
                                "target_option": target_option,
                                "target_label": target_label(targets, price),
                                "learner_option": learner_option,
                                "feature_option": feature_option,
                                "inner_design": design_name,
                                "inner_design_label": design["label"],
                                "needs_preregistration_decision": design[
                                    "needs_preregistration_decision"
                                ],
                                "parameter_level": level,
                                "machine": machine_name,
                                "machine_reference_only": machine["reference_only"],
                                "interpolation_flags": flags,
                            }
                            for trials in price["trials"]:
                                for seeds in price["seeds"]:
                                    labels["seeds_label"] = seeds_label(
                                        seeds, registered_seeds, price
                                    )
                                    rows.append(
                                        price_row(
                                            designs,
                                            targets,
                                            learners,
                                            level,
                                            counts,
                                            trials,
                                            seeds,
                                            design_name,
                                            workers,
                                            dict(labels),
                                        )
                                    )
    return pd.DataFrame(rows)


def price_row(
    designs: DesignSeconds,
    targets: list[str],
    learners: list[str],
    level: str,
    counts: list[int],
    trials: int,
    seeds: int,
    design_name: str,
    workers: dict,
    labels: dict,
) -> dict:
    inner_folds, outer_folds = designs.fold_counts(targets, design_name)
    fits = fit_counts(inner_folds, outer_folds, trials, seeds, len(counts), len(learners))
    cpu, wall = {"low": 0.0, "high": 0.0}, {"low": 0.0, "high": 0.0}
    for learner in learners:
        for bound in cpu:
            seconds = designs.cpu_seconds(
                targets, design_name, learner, level, counts, trials, seeds, bound
            )
            cpu[bound] += seconds
            wall[bound] += seconds / workers[learner]["speedup"]
    row = {
        **labels,
        "targets": " ".join(targets),
        "learners": " ".join(learners),
        "n_feature_sets": len(counts),
        "feature_counts": " ".join(str(p) for p in counts),
        "trials": trials,
        "seeds": seeds,
        "inner_folds": inner_folds,
        "outer_folds": outer_folds,
        "fits_inner": fits["inner"],
        "fits_outer": fits["outer"],
        "fits_total": fits["total"],
        "cpu_hours_low": cpu["low"] / SECONDS_PER_HOUR,
        "cpu_hours_high": cpu["high"] / SECONDS_PER_HOUR,
        "wall_hours_low": wall["low"] / SECONDS_PER_HOUR,
        "wall_hours_high": wall["high"] / SECONDS_PER_HOUR,
        "memory_limited": any(workers[learner]["memory_limited"] for learner in learners),
    }
    for learner in learners:
        row[f"workers_{learner}"] = workers[learner]["workers"]
        row[f"speedup_{learner}"] = workers[learner]["speedup"]
    return row


def same_date_sizes(shape: pd.DataFrame, target: str) -> list[float]:
    rows = shape[(shape["target"] == target) & (shape["design"] == "outer_same_date")]
    return [float(value) for value in rows["train_rows"]]


def price_same_date(
    measurements: pd.DataFrame,
    shape: pd.DataFrame,
    price: dict,
    parameter_features: int,
    registered_seeds: int,
) -> pd.DataFrame:
    table = single_fit_table(measurements)
    model = FitTimeModel(table, parameter_features)
    speedups = {
        learner: throughput_speedups(measurements, learner) for learner in table["learner"].unique()
    }
    settings = price["same_date_refits"]
    targets = price["target_options"][settings["target_option"]]
    sizes = {target: same_date_sizes(shape, target) for target in targets}
    rows = []
    for feature_option, names in price["feature_set_options"].items():
        counts = feature_counts_by_name(names)
        for learner_option, learners in price["learner_options"].items():
            for level in price["parameter_levels"]:
                for machine_name, machine in price["machines"].items():
                    workers = machine_workers(table, speedups, machine, learners, level)
                    per_seed = {"low": 0.0, "high": 0.0}
                    wall_per_seed = {"low": 0.0, "high": 0.0}
                    for learner in learners:
                        for bound in per_seed:
                            seconds = sum(
                                model.seconds(learner, level, rows, features, bound)
                                for target in targets
                                for rows in sizes[target]
                                for features in counts
                            )
                            per_seed[bound] += seconds
                            wall_per_seed[bound] += seconds / workers[learner]["speedup"]
                    folds = sum(len(sizes[target]) for target in targets)
                    for seeds in price["seeds"]:
                        rows.append(
                            {
                                "option": "option, not a recommendation",
                                "label": settings["label"],
                                "reuses_headline_hyperparameters": settings[
                                    "reuses_headline_hyperparameters"
                                ],
                                "bayesian_optimization": False,
                                "targets": " ".join(targets),
                                "learner_option": learner_option,
                                "feature_option": feature_option,
                                "parameter_level": level,
                                "machine": machine_name,
                                "machine_reference_only": machine["reference_only"],
                                "seeds": seeds,
                                "seeds_label": seeds_label(seeds, registered_seeds, price),
                                "outer_folds": folds,
                                "fits_total": folds * seeds * len(counts) * len(learners),
                                "cpu_hours_low": seeds * per_seed["low"] / SECONDS_PER_HOUR,
                                "cpu_hours_high": seeds * per_seed["high"] / SECONDS_PER_HOUR,
                                "wall_hours_low": seeds * wall_per_seed["low"] / SECONDS_PER_HOUR,
                                "wall_hours_high": seeds * wall_per_seed["high"] / SECONDS_PER_HOUR,
                            }
                        )
    return pd.DataFrame(rows)


def floors_table(shape: pd.DataFrame, price: dict) -> pd.DataFrame:
    rows = []
    for target in shape[shape["design"] == "outer"]["target"].unique():
        for floor in price["floors"]:
            rows.append(
                {
                    "target": target,
                    "floor": floor,
                    "fits_per_seed": len(outer_fit_sizes(shape, target)),
                    "seconds": "not measured",
                }
            )
    return pd.DataFrame(rows)


def throughput_table(measurements: pd.DataFrame) -> pd.DataFrame:
    rows = measurements[measurements["section"].isin([THROUGHPUT, RF_N_JOBS])]
    columns = [
        "section",
        "learner",
        "workers",
        "learner_n_jobs",
        "fits",
        "wall_seconds",
        "fits_per_hour",
        "fit_seconds_median",
        "peak_rss_mb_max_worker",
        "peak_rss_mb_sum_workers",
        "mem_available_min_mb",
        "swap_used_increase_mb",
        "memory_flag",
    ]
    return rows[columns].reset_index(drop=True)


def range_text(low: float, high: float) -> str:
    return f"{low:.1f} to {high:.1f}"


def markdown_table(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(str(value) for value in row) + " |" for row in frame.to_numpy()]
    return "\n".join([header, rule, *body])


def wall_pivot(grid: pd.DataFrame, index: list[str]) -> pd.DataFrame:
    grid = grid.copy()
    grid["wall_hours"] = [
        range_text(low, high)
        for low, high in zip(grid["wall_hours_low"], grid["wall_hours_high"], strict=True)
    ]
    pivot = grid.pivot_table(
        index=index, columns="trials", values="wall_hours", aggfunc="first", sort=False
    )
    pivot.columns = [f"trials {column}" for column in pivot.columns]
    return pivot.reset_index()


def price_markdown(
    grid: pd.DataFrame,
    same_date: pd.DataFrame,
    errors: pd.DataFrame,
    throughput: pd.DataFrame,
    price: dict,
) -> str:
    view = price["markdown"]
    registered_label = price["seed_labels"]["registered"]
    at_level = grid[grid["parameter_level"] == view["parameter_level"]]
    registered = at_level[at_level["seeds_label"] == registered_label]
    headline = registered[
        (registered["inner_design"] == view["inner_design"])
        & (registered["machine"] == view["machine"])
        & (registered["target_option"] != "fchl_proposal")
    ]
    fchl = registered[
        (registered["target_option"] == "fchl_proposal")
        & (registered["machine"] == view["machine"])
    ]
    chosen = (
        (at_level["target_option"] == view["alternative_target_option"])
        & (at_level["learner_option"] == view["alternative_learner_option"])
        & (at_level["feature_option"] == view["alternative_feature_option"])
    )
    alternatives = at_level[chosen & (at_level["seeds_label"] == registered_label)]
    reference = at_level[
        chosen
        & (at_level["inner_design"] == view["inner_design"])
        & (at_level["machine"] == view["machine"])
    ]
    same = same_date[
        (same_date["parameter_level"] == view["parameter_level"])
        & (same_date["machine"] == view["machine"])
    ].copy()
    same["wall_hours"] = [
        range_text(low, high)
        for low, high in zip(same["wall_hours_low"], same["wall_hours_high"], strict=True)
    ]
    error_summary = (
        errors.assign(abs_error=errors["relative_error"].abs())
        .groupby(["kind", "learner"])["abs_error"]
        .agg(["count", "median", "max"])
        .round(3)
        .reset_index()
    )
    level_text = f"parameter level {view['parameter_level']}, machine {view['machine']}"
    sections = [
        "# Budget price table (options only, none recommended)",
        "",
        f"Registered plan: {int(registered['seeds'].iloc[0])} seeds. Wall-clock hours, low to "
        f"high, {level_text}, inner design {view['inner_design']} (D11).",
        "",
        markdown_table(wall_pivot(headline, ["target_option", "learner_option", "feature_option"])),
        "",
        f"fChl, {price['target_labels']['fchl']}. Registered seeds, {level_text}.",
        "",
        markdown_table(wall_pivot(fchl, ["learner_option", "feature_option"])),
        "",
        "Structural alternatives (needs a pre-registration decision; D11 fixes the current "
        "design; neither is adopted) and the PC reference, registered seeds "
        f"({view['alternative_target_option']}, {view['alternative_learner_option']}, "
        f"{view['alternative_feature_option']}).",
        "",
        markdown_table(wall_pivot(alternatives, ["machine", "inner_design"])),
        "",
        "Seed scale reference: seed counts other than the registered one are labelled "
        f"'{price['seed_labels']['reference']}'. Same selection, D11, laptop.",
        "",
        markdown_table(wall_pivot(reference, ["seeds", "seeds_label"])),
        "",
        f"Same-date sensitivity: outer refits only, no BO, {price['same_date_refits']['label']}.",
        "",
        markdown_table(
            same[
                [
                    "learner_option",
                    "feature_option",
                    "seeds",
                    "seeds_label",
                    "fits_total",
                    "wall_hours",
                ]
            ]
        ),
        "",
        "Interpolation error (relative, predicted minus measured over measured).",
        "",
        markdown_table(error_summary),
        "",
        "Throughput.",
        "",
        markdown_table(throughput.round(2)),
    ]
    return "\n".join(sections) + "\n"


def run_pricing(
    bench_dir: Path,
    splits_dir: Path,
    features_dir: Path,
    out_dir: Path,
    assumptions_path: Path = CONFIG_PATH,
) -> dict:
    sp.assert_out_dir_allowed(out_dir)
    config = load_config(assumptions_path)
    price = config["price"]
    provenance = read_json(bench_dir / PROVENANCE_FILE)
    mode = provenance.get("mode", "full")
    parameter_features = config["runs"][mode]["parameter_feature_count"]
    measurements = read_measurements(bench_dir / MEASUREMENTS_FILE)
    settings = sp.load_config()
    registered = registered_seed_count(settings)
    if registered not in price["seeds"]:
        raise BudgetConfigError(f"the registered seed count {registered} is not priced")
    shape = real_shape(splits_dir, features_dir, settings, price["fchl_inner_proposal"])
    table = single_fit_table(measurements)
    grid = price_grid(measurements, shape, price, parameter_features, registered)
    same_date = price_same_date(measurements, shape, price, parameter_features, registered)
    errors = interpolation_errors(table, parameter_features)
    throughput = throughput_table(measurements)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "real_shape.csv": shape,
        "real_shape_summary.csv": shape_summary(shape),
        "single_fits.csv": table,
        "price_grid.csv": grid,
        "interpolation_error.csv": errors,
        "price_same_date_refits.csv": same_date,
        "floors.csv": floors_table(shape, price),
        "throughput.csv": throughput,
    }
    for name, frame in outputs.items():
        frame.to_csv(out_dir / name, index=False)
    markdown_path = out_dir / "price_table.md"
    markdown_path.write_text(
        price_markdown(grid, same_date, errors, throughput, price), encoding="utf-8"
    )
    manifest = {
        "created_at": now_text(),
        "git": primary_module.git_state(REPO_ROOT),
        "bench_dir": str(bench_dir),
        "bench_mode": mode,
        "measurements_sha256": primary_module.file_sha256(bench_dir / MEASUREMENTS_FILE),
        "bench_provenance_measurements_sha256": provenance.get("measurements_sha256"),
        "assumptions_path": str(assumptions_path),
        "assumptions_sha256": primary_module.file_sha256(assumptions_path),
        "outputs": {
            name: primary_module.file_sha256(out_dir / name)
            for name in [*outputs, markdown_path.name]
        },
    }
    write_json(out_dir / "manifest_price.json", manifest)
    return {"grid": grid, "shape": shape, "manifest": manifest, "out_dir": out_dir}
