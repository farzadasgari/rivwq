from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import ladder_scoring as ls
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring, scoring_run
from rivwq.validation.runner_unit import BO, FLOOR, REFIT, REFIT_ONLY, Unit

SHA256 = re.compile("^[0-9a-f]{64}$")
SHOWN = 5
HEADLINE_REFIT = "headline_refit"
HEADLINE_FLOOR = "headline_floor"
LADDER = "ladder"
RUNG = "rung"
FROZEN_BO = "frozen_bo"
CHECKED_GROUPS = (LADDER, RUNG, FROZEN_BO)


class LabelsError(guards.GuardError):
    pass


class RunStatusError(guards.GuardError):
    pass


class UnitCountError(guards.GuardError):
    pass


class MarkerError(guards.GuardError):
    pass


class RowCountError(guards.GuardError):
    pass


def configured_path(repo_root: Path, value: str) -> Path:
    return repo_root / value


def labels_path(repo_root: Path, config: dict) -> Path:
    headline = config["inputs"]["headline_scoring"]
    return configured_path(repo_root, headline["dir"]) / headline["labels_file"]


def check_labels(repo_root: Path, config: dict) -> dict:
    path = labels_path(repo_root, config)
    recorded = config["inputs"]["headline_scoring"]["labels_sha256"]
    if not isinstance(recorded, str) or not SHA256.match(recorded):
        raise LabelsError(f"the config records no valid labels sha256 ({recorded!r})")
    if not path.is_file():
        raise LabelsError(f"{path} does not exist; the headline label must exist first")
    found = primary_module.file_sha256(path)
    if found != recorded:
        raise LabelsError(f"{path} sha256 {found[:12]} differs from the config {recorded[:12]}")
    return {"path": str(path), "sha256": found}


def assert_release(repo_root: Path, config: dict) -> dict:
    return lg.assert_release(repo_root, config, primary_module.git_state(repo_root))


def unit_groups(models_units: list[Unit], rung_units: list[Unit], config: dict) -> dict:
    targets = set(config["targets"])
    ladder_scenarios = {
        ls.scenario_name(config, scheme, seed)
        for scheme in config["ladder_schemes"]
        for _, seed in ls.scheme_keys(config, scheme)
    }
    headline = config["schemes"]["headline"]["scenario"]
    frozen = config["frozen_bo"]
    return {
        HEADLINE_REFIT: [
            unit
            for unit in models_units
            if unit.kind == REFIT and unit.scenario == headline and unit.target in targets
        ],
        HEADLINE_FLOOR: [
            unit
            for unit in models_units
            if unit.kind == FLOOR and unit.scenario == headline and unit.target in targets
        ],
        LADDER: [
            unit
            for unit in models_units
            if unit.kind == REFIT_ONLY
            and unit.scenario in ladder_scenarios
            and unit.target in targets
        ],
        FROZEN_BO: [
            unit
            for unit in models_units
            if unit.kind == BO
            and unit.scenario == frozen["scenario"]
            and unit.fold == frozen["fold"]
            and unit.target in frozen["targets"]
        ],
        RUNG: list(rung_units),
    }


def count_problems(groups: dict, config: dict) -> list[str]:
    problems = []
    for name, expected in config["expected_units"].items():
        units = groups[name]
        if len(units) != expected["total"]:
            problems.append(f"{name}: {len(units)} units, config expects {expected['total']}")
        found = Counter(unit.target for unit in units)
        if dict(found) != expected["per_target"]:
            problems.append(f"{name}: per target {dict(found)}, config {expected['per_target']}")
    return problems


def assert_unit_counts(groups: dict, config: dict) -> dict:
    problems = count_problems(groups, config)
    if problems:
        raise UnitCountError("; ".join(problems))
    return {name: len(units) for name, units in groups.items()}


def read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def plan_ids(run_dir: Path, runner: dict) -> list[str]:
    path = run_dir / runner["files"]["plan"]
    if not path.is_file():
        raise RunStatusError(f"{path} is missing")
    return pd.read_csv(path, usecols=["unit_id"])["unit_id"].astype(str).tolist()


def status_problems(run_dir: Path, units: list[Unit], runner: dict, run: dict) -> list[str]:
    files = runner["files"]
    progress = read_json(run_dir / files["progress"])
    manifest = read_json(run_dir / files["manifest"])
    ids = plan_ids(run_dir, runner)
    expected = sorted(unit.unit_id for unit in units)
    problems = scoring_run.progress_problems(progress, len(units))
    if sorted(ids) != expected:
        problems.append(f"plan.csv lists {len(ids)} units that differ from the plan built now")
    if manifest.get("run_id") != run["run_id"]:
        problems.append(f"manifest run id {manifest.get('run_id')!r} is not {run['run_id']!r}")
    if manifest.get("status") != engine.FINISHED:
        problems.append(f"manifest status is {manifest.get('status')!r}")
    if manifest.get("plan_hash") != run["plan_hash"]:
        problems.append("manifest plan hash differs from the config")
    if rp.plan_hash(units) != run["plan_hash"]:
        problems.append("the plan built now has another hash than the config")
    return problems


def check_models_run(run_dir: Path, units: list[Unit], runner: dict, config: dict) -> dict:
    run = config["inputs"]["models_run"]
    problems = status_problems(run_dir, units, runner, run)
    if problems:
        raise RunStatusError(f"{run_dir}: {'; '.join(problems)}")
    return {"run_id": run["run_id"], "units": len(units), "plan_hash": run["plan_hash"]}


def check_rung_run(
    run_dir: Path, units: list[Unit], runner: dict, config: dict, repo_root: Path
) -> dict:
    run = config["inputs"]["rung_run"]
    problems = status_problems(run_dir, units, runner, run)
    manifest = read_json(run_dir / runner["files"]["manifest"])
    commit = lg.tag_commit(repo_root, run["release_tag"])
    sessions = manifest.get("sessions", [])
    if not sessions:
        problems.append("the manifest records no session")
    for number, session in enumerate(sessions):
        git = session.get("git", {})
        if git.get("dirty") is not False:
            problems.append(f"session {number} records git dirty {git.get('dirty')!r}")
        if git.get("head") != commit:
            problems.append(f"session {number} HEAD is not the commit of {run['release_tag']}")
    if problems:
        raise RunStatusError(f"{run_dir}: {'; '.join(problems)}")
    return {
        "run_id": run["run_id"],
        "units": len(units),
        "plan_hash": run["plan_hash"],
        "release_tag": run["release_tag"],
        "tag_commit": commit,
        "sessions": len(sessions),
    }


def marker_lines(run_dir: Path, runner: dict, unit_id: str) -> tuple[list[str], dict]:
    files = runner["files"]
    unit_dir = engine.unit_directory(run_dir, runner, unit_id)
    marker = read_json(unit_dir / files["done_marker"])
    if marker.get("unit_id") != unit_id or not isinstance(marker.get("files"), dict):
        raise LookupError(f"{unit_id}: done marker missing or not naming the unit")
    if files["summary"] not in marker["files"]:
        raise LookupError(f"{unit_id}: the marker lists no {files['summary']}")
    lines = []
    for name, digest in sorted(marker["files"].items()):
        path = unit_dir / name
        if not path.is_file():
            raise LookupError(f"{unit_id}: {name} is missing")
        if primary_module.file_sha256(path) != digest:
            raise LookupError(f"{unit_id}: {name} differs from its marker hash")
        lines.append(f"{unit_id} {name} {digest}")
    summary = json.loads((unit_dir / files["summary"]).read_text(encoding="utf-8"))
    return lines, summary


def hash_units(run_dir: Path, runner: dict, units: list[Unit], label: str) -> tuple[list, dict]:
    lines, summaries, problems = [], {}, []
    with scoring.Progress(label, len(units)) as progress:
        for unit in units:
            try:
                found, summary = marker_lines(run_dir, runner, unit.unit_id)
                lines += found
                summaries[unit.unit_id] = summary
            except (LookupError, OSError, ValueError) as error:
                problems.append(str(error))
            progress.step()
    if problems:
        raise MarkerError(
            f"{len(problems)} of {len(units)} {label} fail: {'; '.join(problems[:SHOWN])}"
        )
    return lines, summaries


def digest(lines: list[str]) -> str:
    text = "".join(f"{line}\n" for line in sorted(lines))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fold_rows_problems(units: list[Unit], summaries: dict, by: tuple) -> list[str]:
    values: dict = {}
    for unit in units:
        key = tuple(getattr(unit, name) for name in by)
        values.setdefault(key, []).append((unit.unit_id, summaries[unit.unit_id].get("test_rows")))
    problems = []
    for key, entries in sorted(values.items()):
        common, _ = Counter(rows for _, rows in entries).most_common(1)[0]
        problems += [
            f"{unit_id}: test_rows {rows} differ from {common} in {key}"
            for unit_id, rows in entries
            if rows != common
        ]
    return problems


def total_rows_problems(units: list[Unit], summaries: dict, config: dict) -> list[str]:
    totals: Counter = Counter()
    for unit in units:
        key = (unit.target, unit.learner, unit.feature_set, unit.scenario)
        totals[key] += int(summaries[unit.unit_id].get("test_rows") or 0)
    return [
        f"{key}: test rows {total}, config expects {config['expected_test_rows'][key[0]]}"
        for key, total in sorted(totals.items())
        if total != config["expected_test_rows"][key[0]]
    ]


def seed_problems(units: list[Unit], summaries: dict, config: dict) -> list[str]:
    seeds = list(config["learner_seeds"])
    return [
        f"{unit.unit_id}: seeds {summaries[unit.unit_id].get('seeds')}"
        for unit in units
        if summaries[unit.unit_id].get("seeds") != seeds
    ]


def headline_summaries(run_dir: Path, units: list[Unit], runner: dict) -> dict:
    summaries, problems = {}, []
    for unit in units:
        unit_dir = engine.unit_directory(run_dir, runner, unit.unit_id)
        try:
            _, summaries[unit.unit_id] = lg.marked_summary(unit_dir, unit.unit_id, runner)
        except (LookupError, OSError, ValueError) as error:
            problems.append(str(error))
    if problems:
        raise MarkerError(f"{len(problems)} headline summaries fail: {problems[:SHOWN]}")
    return summaries


def rung_headline_problems(
    rung_units: list[Unit], rung: dict, summaries: dict, headline: dict
) -> list[str]:
    problems = []
    for unit in rung_units:
        refit_id = lp.headline_refit_id(
            rung, unit.target, unit.learner, unit.feature_set, unit.fold
        )
        expected = headline.get(refit_id, {}).get("test_rows")
        if summaries[unit.unit_id].get("test_rows") != expected:
            problems.append(f"{unit.unit_id}: test rows differ from {refit_id}")
    return problems


def frozen_problems(units: list[Unit], summaries: dict, config: dict) -> list[str]:
    expected = config["frozen_bo"]["rows_used"]
    return [
        f"{unit.unit_id}: rows_used {summaries[unit.unit_id].get('rows_used')}"
        for unit in units
        if summaries[unit.unit_id].get("rows_used") != expected[unit.target]
    ]


def row_count_checks(
    groups: dict, summaries: dict, headline: dict, rung: dict, config: dict
) -> dict:
    ladder, rung_units = groups[LADDER], groups[RUNG]
    problems = (
        fold_rows_problems(ladder, summaries[LADDER], ("target", "scenario", "fold"))
        + total_rows_problems(ladder, summaries[LADDER], config)
        + seed_problems(ladder, summaries[LADDER], config)
        + fold_rows_problems(rung_units, summaries[RUNG], ("target", "fold"))
        + total_rows_problems(rung_units, summaries[RUNG], config)
        + seed_problems(rung_units, summaries[RUNG], config)
        + rung_headline_problems(rung_units, rung, summaries[RUNG], headline)
        + frozen_problems(groups[FROZEN_BO], summaries[FROZEN_BO], config)
    )
    if problems:
        raise RowCountError(f"{len(problems)} row count problems: {'; '.join(problems[:SHOWN])}")
    ladder_sums = Counter()
    for unit in ladder:
        ladder_sums[unit.target] += int(summaries[LADDER][unit.unit_id]["test_rows"])
    return {
        "ladder_test_rows_per_target": dict(ladder_sums),
        "ladder_split_sums_checked": len(
            {(unit.target, unit.learner, unit.feature_set, unit.scenario) for unit in ladder}
        ),
        "rung_folds_checked": len({(unit.target, unit.fold) for unit in rung_units}),
        "frozen_bo_checked": len(groups[FROZEN_BO]),
    }


def hash_only_check(
    models_run_dir: Path,
    rung_run_dir: Path,
    groups: dict,
    models_units: list[Unit],
    runner: dict,
    config: dict,
    rung: dict,
    repo_root: Path,
) -> dict:
    models = check_models_run(models_run_dir, models_units, runner, config)
    rung_status = check_rung_run(rung_run_dir, groups[RUNG], runner, config, repo_root)
    counts = assert_unit_counts(groups, config)
    folders = {LADDER: models_run_dir, RUNG: rung_run_dir, FROZEN_BO: models_run_dir}
    lines, summaries = {}, {}
    for name in CHECKED_GROUPS:
        lines[name], summaries[name] = hash_units(
            folders[name], runner, groups[name], f"hashing {name} units"
        )
    headline = headline_summaries(models_run_dir, groups[HEADLINE_REFIT], runner)
    rows = row_count_checks(groups, summaries, headline, rung, config)
    every_line = [line for name in CHECKED_GROUPS for line in lines[name]]
    git = primary_module.git_state(repo_root)
    return {
        "git_head": git["head"],
        "git_dirty": git["dirty"],
        "models": models,
        "rung": rung_status,
        "units": counts,
        "per_target": {
            name: dict(Counter(unit.target for unit in groups[name])) for name in CHECKED_GROUPS
        },
        "files_hashed": {name: len(lines[name]) for name in CHECKED_GROUPS},
        "rows": rows,
        "digest_files": len(every_line),
        "digest": digest(every_line),
    }


def per_target_text(counts: dict) -> str:
    return ", ".join(f"{target} {count}" for target, count in sorted(counts.items()))


def check_lines(summary: dict) -> list[str]:
    models, rung = summary["models"], summary["rung"]
    rows = summary["rows"]
    lines = [
        f"git HEAD {summary['git_head']} dirty {summary['git_dirty']}",
        f"OK models run {models['run_id']}: finished, {models['units']} planned units done, "
        f"plan hash matches the config",
        f"OK rung run {rung['run_id']}: finished, {rung['units']} of {rung['units']} units, "
        f"0 failed, plan hash matches, {rung['sessions']} sessions clean at "
        f"{rung['release_tag']} ({rung['tag_commit'][:12]})",
    ]
    for name in CHECKED_GROUPS:
        lines.append(
            f"OK {name} units: {summary['units'][name]} "
            f"({per_target_text(summary['per_target'][name])}), "
            f"{summary['files_hashed'][name]} files match their done markers"
        )
    lines += [
        f"OK rows: {rows['ladder_split_sums_checked']} ladder split sums, "
        f"ladder test rows per target ({per_target_text(rows['ladder_test_rows_per_target'])}), "
        f"{rows['rung_folds_checked']} rung folds equal to the headline refits, "
        f"{rows['frozen_bo_checked']} frozen BO rows_used",
        f"digest {summary['digest']} over {summary['digest_files']} files",
        "check only: hashes and counts only; no prediction content read, no score, no file written",
    ]
    return lines
