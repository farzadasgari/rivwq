from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from rivwq.matching import primary as primary_module
from rivwq.validation import amendments as am
from rivwq.validation import features as ft
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import Unit

CODE_ROOT = rp.REPO_ROOT
CONFIG_DIR = CODE_ROOT / "config"
SCORING_CONFIG = "scoring.yaml"
RUNNER_CONFIG = "validation_runner.yaml"
PROVENANCE = "provenance"
SHOWN_IDS = 5


class RunNotFinishedError(RuntimeError):
    pass


class ConfigMismatchError(RuntimeError):
    pass


class UnitVerificationError(RuntimeError):
    pass


class OutDirError(ValueError):
    pass


class RealDataError(RuntimeError):
    pass


def load_scoring_config(config_dir: Path) -> dict:
    with open(config_dir / SCORING_CONFIG, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def repo_root_of(config_dir: Path) -> Path:
    return config_dir.resolve().parent


def load_all(config_dir: Path) -> tuple[Path, dict, dict]:
    repo_root = repo_root_of(config_dir)
    inputs = rp.load_inputs(repo_root, config_dir / RUNNER_CONFIG)
    return repo_root, inputs, load_scoring_config(config_dir)


def is_inside(path: Path, folder: Path) -> bool:
    resolved, base = Path(path).resolve(), Path(folder).resolve()
    return resolved == base or base in resolved.parents


def input_folders(run_dir: Path, sources: rd.Sources, config_dir: Path) -> list[Path]:
    return [
        run_dir,
        sources.splits_dir,
        sources.modelling_table.parent,
        sources.covariates_table.parent,
        sources.tidy_dir,
        config_dir,
    ]


def check_out_dir(out_dir: Path, folders: list[Path], outputs: dict) -> None:
    for folder in folders:
        if is_inside(out_dir, folder):
            raise OutDirError(f"--out-dir {out_dir} is inside the input folder {folder}")
    existing = [name for name in outputs.values() if (out_dir / name).exists()]
    if existing:
        raise OutDirError(f"--out-dir {out_dir} already holds {existing}; use a new folder")


def path_reasons(paths: list[Path], scoring_config: dict) -> list[str]:
    data_dir = CODE_ROOT / scoring_config["real_data_dir"]
    return [f"{path} is under {data_dir}" for path in paths if is_inside(path, data_dir)]


def assert_paths_allowed(
    run_dir: Path,
    splits_dir: Path,
    config_dir: Path,
    out_dir: Path | None,
    scoring_config: dict,
    run_real: bool,
) -> None:
    if out_dir is not None:
        check_out_dir(out_dir, [run_dir, splits_dir, config_dir], scoring_config["outputs"])
    reasons = path_reasons([run_dir, splits_dir], scoring_config)
    if reasons and not run_real:
        raise RealDataError(f"real inputs need --run-real: {'; '.join(reasons)}")


def real_reasons(run_dir: Path, sources: rd.Sources, scoring_config: dict) -> list[str]:
    paths = [
        run_dir,
        sources.splits_dir,
        sources.modelling_table,
        sources.covariates_table,
        sources.tidy_dir,
    ]
    reasons = path_reasons(paths, scoring_config)
    if not reasons:
        table_reason = md.real_tables_reason(sources, CODE_ROOT)
        if table_reason is not None:
            reasons.append(table_reason)
    return reasons


def assert_real_allowed(
    run_dir: Path, sources: rd.Sources, scoring_config: dict, run_real: bool
) -> list[str]:
    reasons = real_reasons(run_dir, sources, scoring_config)
    if reasons and not run_real:
        raise RealDataError(f"real inputs need --run-real: {'; '.join(reasons)}")
    return reasons


def release_entries(scoring_config: dict) -> list[dict]:
    release = scoring_config["release"]
    return [{"path": path, "tag": release["tag"]} for path in release["files"]]


def assert_release(repo_root: Path, scoring_config: dict) -> list[dict]:
    checked = guards.check_frozen_files(repo_root, release_entries(scoring_config))
    guards.assert_clean(primary_module.git_state(repo_root))
    return checked


def failure_lines(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def progress_problems(progress: dict, planned_units: int) -> list[str]:
    if not progress:
        return ["progress.json is missing"]
    problems = []
    if progress.get("status") != engine.FINISHED:
        problems.append(f"status is {progress.get('status')!r}, not {engine.FINISHED!r}")
    if progress.get("units_total") != planned_units:
        problems.append(f"units_total {progress.get('units_total')} differs from {planned_units}")
    if progress.get("units_done") != planned_units:
        problems.append(f"units_done {progress.get('units_done')} of {planned_units}")
    for field in ("units_failed", "units_blocked"):
        if progress.get(field) != 0:
            problems.append(f"{field} is {progress.get(field)}")
    return problems


def check_run_finished(run_dir: Path, runner: dict, units: list[Unit]) -> tuple[dict, dict]:
    files = runner["files"]
    plan_path = run_dir / files["plan"]
    if not plan_path.exists():
        raise RunNotFinishedError(f"{plan_path} is missing")
    plan = pd.read_csv(plan_path, usecols=["unit_id"])
    planned = set(plan["unit_id"])
    expected = {unit.unit_id for unit in units}
    problems = []
    if len(planned) != len(plan):
        problems.append(f"plan.csv repeats {len(plan) - len(planned)} unit ids")
    if planned != expected:
        problems.append(
            f"plan.csv has {len(planned - expected)} units not in the config plan and misses "
            f"{len(expected - planned)}"
        )
    progress = engine.read_json(run_dir / files["progress"])
    problems += progress_problems(progress, len(plan))
    failures = failure_lines(run_dir / files["failures"])
    if failures:
        problems.append(f"{files['failures']} has {failures} failure lines")
    manifest = engine.read_json(run_dir / files["manifest"])
    if manifest.get("status") != engine.FINISHED:
        problems.append(f"manifest status is {manifest.get('status')!r}")
    if problems:
        raise RunNotFinishedError(f"{run_dir}: {'; '.join(problems)}")
    return progress, manifest


def current_sha256(repo_root: Path, path: str) -> str | None:
    file = repo_root / path
    if not file.is_file():
        return None
    return primary_module.file_sha256(file)


def check_config_hashes(manifest: dict, repo_root: Path, other_paths: list[str]) -> dict:
    recorded = manifest.get("config_sha256", {})
    comparison = {}
    for path in sorted(set(recorded) | set(other_paths)):
        now = current_sha256(repo_root, path)
        comparison[path] = {
            "run": recorded.get(path),
            "now": now,
            "hashed_by_run": path in recorded,
            "equal": recorded.get(path) == now,
        }
    changed = [path for path in recorded if not comparison[path]["equal"]]
    if changed:
        raise ConfigMismatchError(
            f"config files differ from the run manifest or are missing: {changed}"
        )
    return comparison


def verify_units(run_dir: Path, runner: dict, units: list[Unit]) -> dict[str, dict]:
    summaries, failed = {}, []
    with scoring.Progress("verifying units", len(units)) as progress:
        for unit in units:
            unit_dir = engine.unit_directory(run_dir, runner, unit.unit_id)
            summary = engine.verify_unit(unit_dir, runner)
            if summary is None:
                failed.append(unit.unit_id)
            else:
                summaries[unit.unit_id] = summary
            progress.step()
    if failed:
        raise UnitVerificationError(
            f"{len(failed)} of {len(units)} scored units fail the done-marker check, "
            f"first: {failed[:SHOWN_IDS]}"
        )
    return summaries


def unit_files(run_dir: Path, runner: dict, units: list[Unit]) -> list[Path]:
    files = runner["files"]
    names = [runner["models_job"]["predictions_file"], files["summary"], files["done_marker"]]
    return [
        engine.unit_directory(run_dir, runner, unit.unit_id) / name
        for unit in units
        for name in names
    ]


def source_files(sources: rd.Sources, inputs: dict, datas: list) -> list[Path]:
    settings = inputs["settings"]
    splits = [
        sources.splits_dir / rd.split_name(rp.HEADLINE, data.target, settings) for data in datas
    ]
    sites = sorted({site for data in datas for site in data.rows[sp.SITE].unique()})
    bands = ft.tidy_paths(sources.tidy_dir, sites, sources.band, settings)
    return [sources.modelling_table, sources.covariates_table, *splits, *bands]


def run_files(run_dir: Path, runner: dict) -> list[Path]:
    files = runner["files"]
    names = [files["plan"], files["progress"], files["manifest"], files["failures"]]
    return [run_dir / name for name in names if (run_dir / name).exists()]


def file_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): primary_module.file_sha256(path) for path in paths}


def config_paths(scoring_config: dict) -> list[str]:
    return [*engine.CONFIG_FILES, *scoring_config["config_files"]]


def provenance(context: dict) -> dict:
    repo_root, scoring_config, manifest = (
        context["repo_root"],
        context["scoring_config"],
        context["manifest"],
    )
    return {
        "created_at": engine.now_text(),
        "git": primary_module.git_state(CODE_ROOT),
        "run_git": [session.get("git") for session in manifest.get("sessions", [])],
        "run_id": manifest.get("run_id"),
        "plan_hash": manifest.get("plan_hash"),
        "run_dir": str(context["run_dir"]),
        "config_dir": str(context["config_dir"]),
        "run_real": context["run_real"],
        "real_reasons": context["real_reasons"],
        "release_check": context["release"],
        "config_sha256": {
            path: primary_module.file_sha256(repo_root / path)
            for path in config_paths(scoring_config)
        },
        "run_manifest_config_check": context["config_check"],
        "progress": {
            field: context["progress"].get(field)
            for field in ("status", "units_done", "units_total", "units_failed", "units_blocked")
        },
        "inputs_sha256": context["input_hashes"],
        "row_checks": context["row_checks"],
        "versions": engine.package_versions(),
        "outputs": scoring_config["outputs"],
    }


def write_outputs(out_dir: Path, outputs: dict, tables: dict, record: dict) -> list[Path]:
    if set(tables) | {PROVENANCE} != set(outputs):
        raise OutDirError(f"tables {sorted(tables)} differ from the configured outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in tables.items():
        path = out_dir / outputs[name]
        table.to_csv(path, index=False)
        written.append(path)
    path = out_dir / outputs[PROVENANCE]
    path.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    written.append(path)
    return written


def checked_inputs(
    run_dir: Path, sources: rd.Sources, inputs: dict, repo_root: Path, scoring_config: dict
) -> dict:
    runner, settings = inputs["runner"], inputs["settings"]
    units = rp.build_plan(inputs).units
    progress, manifest = check_run_finished(run_dir, runner, units)
    config_check = check_config_hashes(manifest, repo_root, config_paths(scoring_config))
    scored = sinp.scored_units(units, settings)
    summaries = verify_units(run_dir, runner, scored)
    datas, row_checks = sinp.load_targets(run_dir, scored, summaries, sources, inputs)
    return {
        "units": units,
        "progress": progress,
        "manifest": manifest,
        "config_check": config_check,
        "scored": scored,
        "datas": datas,
        "row_checks": row_checks,
    }


def target_counts(data: scoring.TargetPredictions) -> dict:
    seed_columns = {tuple(frame.columns) for frame in data.models.values()}
    return {
        "target": data.target,
        "folds": int(data.rows[scoring.GROUP].nunique()),
        "rows": len(data.rows),
        "model_sets": len(data.models),
        "seeds": [list(columns) for columns in sorted(seed_columns)],
        "floors": len(data.floors),
    }


def check_run(
    run_dir: Path,
    sources: rd.Sources,
    config_dir: Path = CONFIG_DIR,
    run_real: bool = False,
) -> dict:
    repo_root, inputs, scoring_config = load_all(config_dir)
    assert_real_allowed(run_dir, sources, scoring_config, run_real)
    checked = checked_inputs(run_dir, sources, inputs, repo_root, scoring_config)
    for data in checked["datas"]:
        scoring.check_alignment(data, inputs["settings"])
    git = primary_module.git_state(CODE_ROOT)
    config_check = checked["config_check"]
    hashed = sum(entry["hashed_by_run"] for entry in config_check.values())
    return {
        "git_head": git["head"],
        "git_dirty": git["dirty"],
        "units_planned": len(checked["units"]),
        "units_done": checked["progress"].get("units_done"),
        "units_verified": len(checked["scored"]),
        "config_files_hashed_by_run": hashed,
        "config_files_recorded_only": len(config_check) - hashed,
        "prediction_files_checked": len(checked["row_checks"]),
        "targets": [target_counts(data) for data in checked["datas"]],
    }


def check_lines(summary: dict) -> list[str]:
    lines = [
        f"git HEAD {summary['git_head']} dirty {summary['git_dirty']}",
        f"OK run finished: {summary['units_done']} of {summary['units_planned']} units done",
        f"OK config: {summary['config_files_hashed_by_run']} files hashed by the run match; "
        f"{summary['config_files_recorded_only']} more recorded only",
        f"OK markers: {summary['units_verified']} scored units verified",
        f"OK rows: {summary['prediction_files_checked']} prediction files match the expected rows",
    ]
    for entry in summary["targets"]:
        lines.append(
            f"OK {entry['target']}: {entry['folds']} folds, {entry['rows']} held-out rows, "
            f"{entry['model_sets']} learner and set pairs with seeds {entry['seeds']}, "
            f"{entry['floors']} floors"
        )
    lines.append("check only: no score computed, no file written")
    return lines


def score_run(
    run_dir: Path,
    out_dir: Path,
    sources: rd.Sources,
    config_dir: Path = CONFIG_DIR,
    run_real: bool = False,
) -> dict:
    repo_root, inputs, scoring_config = load_all(config_dir)
    runner, settings = inputs["runner"], inputs["settings"]
    outputs = scoring_config["outputs"]
    check_out_dir(out_dir, input_folders(run_dir, sources, config_dir), outputs)
    reasons = assert_real_allowed(run_dir, sources, scoring_config, run_real)
    release = assert_release(repo_root, scoring_config) if run_real else None
    checked = checked_inputs(run_dir, sources, inputs, repo_root, scoring_config)
    datas, scored = checked["datas"], checked["scored"]
    gate_settings = am.pointed_values(inputs["amendments"]["n_eff_settings"], repo_root)
    tables = scoring.score_targets(datas, settings, inputs["amendments"], gate_settings)
    hashed = [
        *run_files(run_dir, runner),
        *unit_files(run_dir, runner, scored),
        *source_files(sources, inputs, datas),
    ]
    record = provenance(
        {
            "repo_root": repo_root,
            "scoring_config": scoring_config,
            "manifest": checked["manifest"],
            "run_dir": run_dir,
            "config_dir": config_dir,
            "run_real": run_real,
            "real_reasons": reasons,
            "release": release,
            "config_check": checked["config_check"],
            "progress": checked["progress"],
            "input_hashes": file_hashes(hashed),
            "row_checks": checked["row_checks"],
        }
    )
    written = write_outputs(out_dir, outputs, tables, record)
    return {"tables": tables, "provenance": record, "written": written}
