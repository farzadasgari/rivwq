from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import runner_learners as rl
from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_unit import BO

UNIT_FIELDS = ("kind", "target", "learner", "feature_set", "scenario", "fold")
GROUP_KEYS = ["target", "learner", "feature_set", "scenario"]
LOW = "low"
HIGH = "high"
INSIDE = "inside"
FAIL = "FAIL"
COMPLETE = "COMPLETE"


class ConvergenceError(RuntimeError):
    pass


def parse_unit_id(unit_id: str) -> dict:
    parts = unit_id.split(rp.ID_SEPARATOR)
    if len(parts) != len(UNIT_FIELDS):
        raise ConvergenceError(f"{unit_id} is not a unit id")
    return {"unit_id": unit_id, **dict(zip(UNIT_FIELDS, parts, strict=True))}


def read_trials(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def transformed(value: float, entry: dict) -> float:
    if entry["distribution"] == rl.LOG_UNIFORM:
        return math.log(float(value))
    return float(value)


def bound_position(value: float, entry: dict, tolerance_share: float) -> str:
    low = transformed(entry["low"], entry)
    high = transformed(entry["high"], entry)
    point = transformed(value, entry)
    tolerance = tolerance_share * (high - low)
    if point - low <= tolerance:
        return LOW
    if high - point <= tolerance:
        return HIGH
    return INSIDE


def best_so_far(records: list[dict], after: int) -> float | None:
    if len(records) < after:
        return None
    values = [
        record["objective"]
        for record in records
        if record["number"] < after
        and record["state"] == COMPLETE
        and record["objective"] is not None
        and math.isfinite(record["objective"])
    ]
    return min(values) if values else None


def timing(durations: list[float], quantile: float) -> dict:
    if not durations:
        return {"median": None, "p95": None, "max": None, "total": 0.0}
    array = np.asarray(durations, dtype=float)
    return {
        "median": float(np.median(array)),
        "p95": float(np.quantile(array, quantile)),
        "max": float(array.max()),
        "total": float(array.sum()),
    }


def done_bo_dirs(run_dir: Path, settings: dict) -> list[Path]:
    files = settings["files"]
    units_dir = run_dir / files["units_dir"]
    if not units_dir.is_dir():
        raise ConvergenceError(f"{units_dir} does not exist")
    result = []
    for path in sorted(units_dir.iterdir()):
        if not path.is_dir() or not path.name.startswith(f"{BO}{rp.ID_SEPARATOR}"):
            continue
        if (path / files["done_marker"]).exists():
            result.append(path)
    return result


def unit_row(unit_dir: Path, settings: dict, spaces: dict) -> tuple[dict, list[float]]:
    files, convergence = settings["files"], settings["convergence"]
    fields = parse_unit_id(unit_dir.name)
    records = read_trials(unit_dir / files["bo_trial_log"])
    saved = json.loads((unit_dir / files["bo_best_hyperparameters"]).read_text(encoding="utf-8"))
    best_params = saved[settings["bo_best_key"]]
    from_log = rl.best_trial(records)
    durations = [record["duration_seconds"] or 0.0 for record in records]
    row = {
        **fields,
        "trials": len(records),
        "failed_trials": sum(1 for record in records if record["state"] == FAIL),
        "best_trial_number": saved.get("best_trial_number"),
        "best_objective": saved.get("best_objective"),
        "best_matches_trial_log": from_log is not None
        and from_log["number"] == saved.get("best_trial_number")
        and from_log["params"] == best_params,
    }
    for after in convergence["best_so_far_after_trials"]:
        row[f"best_so_far_after_{after}"] = best_so_far(records, after)
    positions = []
    for name, entry in spaces[fields["learner"]].items():
        position = bound_position(best_params[name], entry, convergence["bound_tolerance_share"])
        row[f"{name}_value"] = best_params[name]
        row[f"{name}_bound"] = position
        positions.append(position)
    row["any_parameter_at_bound"] = any(position != INSIDE for position in positions)
    for key, value in timing(durations, convergence["timing_quantile"]).items():
        row[f"trial_seconds_{key}"] = value
    return row, durations


def group_rows(rows: list[dict], durations: dict, spaces: dict, settings: dict) -> pd.DataFrame:
    convergence = settings["convergence"]
    frame = pd.DataFrame(rows)
    result = []
    for keys, part in frame.groupby(GROUP_KEYS, sort=True):
        entry = dict(zip(GROUP_KEYS, keys, strict=True))
        entry["units"] = int(len(part))
        entry["units_any_parameter_at_bound"] = int(part["any_parameter_at_bound"].sum())
        for name in spaces[entry["learner"]]:
            entry[f"{name}_at_low"] = int((part[f"{name}_bound"] == LOW).sum())
            entry[f"{name}_at_high"] = int((part[f"{name}_bound"] == HIGH).sum())
        entry["best_trial_number_median"] = float(part["best_trial_number"].median())
        entry["best_trial_number_max"] = int(part["best_trial_number"].max())
        for after in convergence["best_so_far_after_trials"]:
            column = f"best_so_far_after_{after}"
            entry[f"{column}_median"] = part[column].median()
        entry["failed_trials"] = int(part["failed_trials"].sum())
        pooled = [value for unit_id in part["unit_id"] for value in durations[unit_id]]
        for key, value in timing(pooled, convergence["timing_quantile"]).items():
            entry[f"trial_seconds_{key}"] = value
        result.append(entry)
    return pd.DataFrame(result)


def convergence_tables(run_dir: Path, settings: dict, models: dict) -> tuple:
    spaces = models["search_spaces"]
    rows, durations = [], {}
    for unit_dir in done_bo_dirs(run_dir, settings):
        row, unit_durations = unit_row(unit_dir, settings, spaces)
        rows.append(row)
        durations[row["unit_id"]] = unit_durations
    if not rows:
        raise ConvergenceError(f"no finished BO unit in {run_dir}")
    units = pd.DataFrame(rows)
    return units, group_rows(rows, durations, spaces, settings)


def bound_lines(units: pd.DataFrame, spaces: dict) -> list[str]:
    lines = [
        "| Learner | Parameter | Units | At low | At high |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for learner, part in units.groupby("learner", sort=True):
        for name in spaces[learner]:
            low = int((part[f"{name}_bound"] == LOW).sum())
            high = int((part[f"{name}_bound"] == HIGH).sum())
            lines.append(f"| {learner} | {name} | {len(part)} | {low} | {high} |")
    return lines


def table_lines(frame: pd.DataFrame) -> list[str]:
    header = "| " + " | ".join(str(column) for column in frame.columns) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = [
        "| " + " | ".join(cell_text(value) for value in row) + " |"
        for row in frame.itertuples(index=False)
    ]
    return [header, divider, *body]


def cell_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def markdown(
    run_dir: Path, units: pd.DataFrame, groups: pd.DataFrame, settings: dict, spaces: dict
) -> str:
    convergence = settings["convergence"]
    share = convergence["bound_tolerance_share"]
    lines = [
        f"# Convergence report: {run_dir.name}",
        "",
        "Read only the trial logs and best-hyperparameter files of finished BO units "
        "(headline, fChl and frozen). Search-space bounds come from config/models.yaml.",
        "",
        f"- BO units read: {len(units)}",
        f"- Units with any parameter at a bound: {int(units['any_parameter_at_bound'].sum())}",
        f"- Failed trials: {int(units['failed_trials'].sum())}",
        f"- Best trial differs from the trial log: {int((~units['best_matches_trial_log']).sum())}",
        "",
        f"At a bound: within {share:g} of the parameter range of the best trial, on the "
        "transformed scale (natural log for log-uniform parameters, raw for uniform ones).",
        "Best so far after k trials: lowest finished objective among trials 0 to k-1.",
        "Timing: trial durations in seconds from the trial logs.",
        "",
        "## Bound hits per parameter",
        "",
        *bound_lines(units, spaces),
        "",
        "## Per target, learner, feature set and BO scenario",
        "",
        *table_lines(groups),
        "",
    ]
    return "\n".join(lines)


def write_convergence_report(
    run_dir: Path, out_dir: Path, settings: dict, models: dict
) -> dict[str, Path]:
    units, groups = convergence_tables(run_dir, settings, models)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = settings["convergence"]["files"]
    paths = {name: out_dir / file_name for name, file_name in files.items()}
    units.to_csv(paths["units"], index=False)
    groups.to_csv(paths["groups"], index=False)
    text = markdown(run_dir, units, groups, settings, models["search_spaces"])
    paths["report"].write_text(text, encoding="utf-8")
    return paths
