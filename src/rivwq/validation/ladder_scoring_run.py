from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import amendments as am
from rivwq.validation import ladder_consistency as lcs
from rivwq.validation import ladder_conventional as lcv
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import ladder_scoring as ls
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import ladder_scoring_inputs as lsi
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring_run

CODE_ROOT = rp.REPO_ROOT
PROVENANCE = "provenance"
PLAN_FILE = "ladder_scoring_plan.csv"
STOPS = (
    guards.GuardError,
    scoring_run.UnitVerificationError,
    scoring_run.ConfigMismatchError,
)


class OutDirError(guards.GuardError):
    pass


class RealDataError(guards.GuardError):
    pass


@dataclass(frozen=True)
class Paths:
    models_run_dir: Path
    rung_run_dir: Path
    splits_dir: Path | None = None
    out_dir: Path | None = None


def load_all(config_path: Path = ls.CONFIG_PATH) -> tuple[dict, dict, dict]:
    return rp.load_inputs(CODE_ROOT), ls.load_config(config_path), lp.load_rung_config()


def build_groups(inputs: dict, config: dict, rung: dict) -> tuple[list, dict]:
    models_units = rp.build_plan(inputs).units
    rung_units = lp.build_rung_plan(rung, inputs).units
    return models_units, lsg.unit_groups(models_units, rung_units, config)


def plan_frame(groups: dict, config: dict) -> pd.DataFrame:
    scenarios = ls.scenario_map(config)
    rows = []
    for name, units in groups.items():
        for unit in units:
            scheme, split_seed = scenarios.get(unit.scenario, (None, None))
            rows.append(
                {
                    "group": name,
                    "unit_id": unit.unit_id,
                    "scheme": scheme,
                    "split_seed": split_seed,
                    "target": unit.target,
                    "learner": unit.learner,
                    "feature_set": unit.feature_set,
                    "fold": unit.fold,
                }
            )
    frame = pd.DataFrame(rows)
    frame["split_seed"] = frame["split_seed"].astype("Int64")
    return frame


def plan_lines(groups: dict, config: dict) -> list[str]:
    lines = []
    for name, units in groups.items():
        per_target = pd.Series([unit.target for unit in units]).value_counts().sort_index()
        text = ", ".join(f"{target} {count}" for target, count in per_target.items())
        lines.append(f"{name}: {len(units)} units ({text})")
    lines.append(f"schemes: {', '.join(config['schemes'])}")
    lines.append(f"outputs: {', '.join(config['outputs'].values())}")
    lines.append(f"release tag: {config['release']['tag']}")
    lines.append("plan only: no data, prediction, summary or score read")
    return lines


def write_plan(groups: dict, config: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / PLAN_FILE
    plan_frame(groups, config).to_csv(path, index=False)
    return path


def real_reasons(repo_root: Path, config: dict, paths: list[Path], sources=None) -> list[str]:
    data_dir = repo_root / config["real_data_dir"]
    reasons = [f"{path} is under {data_dir}" for path in paths if lg.is_inside(path, data_dir)]
    if sources is not None:
        for path in (sources.modelling_table, sources.covariates_table, sources.tidy_dir):
            if lg.is_inside(path, data_dir):
                reasons.append(f"{path} is under {data_dir}")
        reason = md.real_tables_reason(sources, CODE_ROOT)
        if reason is not None:
            reasons.append(reason)
    return reasons


def assert_real_allowed(reasons: list[str], run_real: bool) -> None:
    if reasons and not run_real:
        raise RealDataError(f"real inputs need --run-real: {'; '.join(reasons)}")


def headline_scoring_dir(repo_root: Path, config: dict) -> Path:
    return repo_root / config["inputs"]["headline_scoring"]["dir"]


def input_folders(paths: Paths, repo_root: Path, config: dict, sources=None) -> list[Path]:
    folders = [
        paths.models_run_dir,
        paths.rung_run_dir,
        headline_scoring_dir(repo_root, config),
        repo_root / "config",
    ]
    if paths.splits_dir is not None:
        folders.append(paths.splits_dir)
    if sources is not None:
        folders += [sources.modelling_table.parent, sources.covariates_table.parent]
        folders.append(sources.tidy_dir)
    return folders


def check_out_dir(out_dir: Path, folders: list[Path], config: dict) -> None:
    for folder in folders:
        if lg.is_inside(out_dir, folder) or lg.is_inside(folder, out_dir):
            raise OutDirError(f"--out-dir {out_dir} overlaps the input folder {folder}")
    existing = [name for name in config["outputs"].values() if (out_dir / name).exists()]
    if existing:
        raise OutDirError(f"--out-dir {out_dir} already holds {existing}; use a new folder")


def assert_configured_folders(repo_root: Path, config: dict, paths: Paths) -> None:
    expected = {
        "models run": (paths.models_run_dir, config["inputs"]["models_run"]["dir"]),
        "rung run": (paths.rung_run_dir, config["inputs"]["rung_run"]["dir"]),
        "out dir": (paths.out_dir, config["out_dir"]),
    }
    for name, (found, configured) in expected.items():
        path = repo_root / configured
        if found is None or Path(found).resolve() != path.resolve():
            raise OutDirError(f"a real scoring run uses the {name} {path}, not {found}")


def failure_problems(paths: Paths, runner: dict) -> None:
    name = runner["files"]["failures"]
    for folder in (paths.models_run_dir, paths.rung_run_dir):
        lines = scoring_run.failure_lines(folder / name)
        if lines:
            raise lsg.RunStatusError(f"{folder / name} has {lines} failure lines")


def manifest(folder: Path, runner: dict) -> dict:
    return lsg.read_json(folder / runner["files"]["manifest"])


def config_paths() -> list[str]:
    return [*engine.CONFIG_FILES, ls.CONFIG_NAME, lp.CONFIG_NAME]


def check_only(paths: Paths, inputs: dict, config: dict, rung: dict, repo_root: Path) -> dict:
    models_units, groups = build_groups(inputs, config, rung)
    return lsg.hash_only_check(
        paths.models_run_dir,
        paths.rung_run_dir,
        groups,
        models_units,
        inputs["runner"],
        config,
        rung,
        repo_root,
    )


def unit_files(run_dir: Path, runner: dict, units: list, names: list[str]) -> list[Path]:
    return [
        engine.unit_directory(run_dir, runner, unit.unit_id) / name
        for unit in units
        for name in names
    ]


def hashed_inputs(paths: Paths, groups: dict, runner: dict, extra: list[Path]) -> dict:
    files = runner["files"]
    run_names = [files["plan"], files["progress"], files["manifest"]]
    predictions = [runner["models_job"]["predictions_file"], files["summary"], files["done_marker"]]
    bo_names = [files["bo_best_hyperparameters"], files["summary"], files["done_marker"]]
    models = paths.models_run_dir
    hashed = [
        *[folder / name for folder in (models, paths.rung_run_dir) for name in run_names],
        *unit_files(models, runner, groups[lsg.HEADLINE_REFIT], predictions),
        *unit_files(models, runner, groups[lsg.HEADLINE_FLOOR], predictions),
        *unit_files(models, runner, groups[lsg.LADDER], predictions),
        *unit_files(paths.rung_run_dir, runner, groups[lsg.RUNG], predictions),
        *unit_files(models, runner, groups[lsg.FROZEN_BO], bo_names),
        *extra,
    ]
    return file_hashes(hashed)


def file_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path): primary_module.file_sha256(path) for path in paths if path.is_file()}


def checked_runs(paths: Paths, inputs: dict, config: dict, rung: dict, repo_root: Path) -> dict:
    runner = inputs["runner"]
    models_units, groups = build_groups(inputs, config, rung)
    labels = lsg.check_labels(repo_root, config)
    models = lsg.check_models_run(paths.models_run_dir, models_units, runner, config)
    rung_status = lsg.check_rung_run(
        paths.rung_run_dir, groups[lsg.RUNG], runner, config, repo_root
    )
    failure_problems(paths, runner)
    config_checks = {
        name: scoring_run.check_config_hashes(manifest(folder, runner), repo_root, config_paths())
        for name, folder in (("models", paths.models_run_dir), ("rung", paths.rung_run_dir))
    }
    counts = lsg.assert_unit_counts(groups, config)
    return {
        "models_units": models_units,
        "groups": groups,
        "labels": labels,
        "models": models,
        "rung": rung_status,
        "config_checks": config_checks,
        "counts": counts,
    }


def verified_summaries(paths: Paths, groups: dict, runner: dict) -> dict:
    models_groups = (lsg.HEADLINE_REFIT, lsg.HEADLINE_FLOOR, lsg.LADDER, lsg.FROZEN_BO)
    summaries = {
        name: scoring_run.verify_units(paths.models_run_dir, runner, groups[name])
        for name in models_groups
    }
    summaries[lsg.RUNG] = scoring_run.verify_units(paths.rung_run_dir, runner, groups[lsg.RUNG])
    return summaries


def score_inputs(paths: Paths, sources: rd.Sources, inputs: dict, config: dict, checked: dict):
    groups = checked["groups"]
    summaries = checked["summaries"]
    headline = groups[lsg.HEADLINE_REFIT] + groups[lsg.HEADLINE_FLOOR]
    rows = lsi.expected_rows(headline, sources, inputs, config)
    split_rows = lsi.SplitRows(sources, inputs)
    pieces: dict = {}
    row_checks = lsi.load_scheme_units(
        paths.models_run_dir,
        groups[lsg.HEADLINE_REFIT] + groups[lsg.LADDER],
        {**summaries[lsg.HEADLINE_REFIT], **summaries[lsg.LADDER]},
        rows,
        split_rows,
        inputs,
        config,
        pieces,
    )
    row_checks += lsi.load_scheme_units(
        paths.rung_run_dir,
        groups[lsg.RUNG],
        summaries[lsg.RUNG],
        rows,
        split_rows,
        inputs,
        config,
        pieces,
    )
    datas = [lsi.assemble_target(target, rows[target], pieces, config) for target in rows]
    best = lsi.best_objectives(paths.models_run_dir, groups[lsg.FROZEN_BO], inputs, config)
    return datas, best, row_checks, split_rows.read


def provenance(context: dict) -> dict:
    return {
        "created_at": engine.now_text(),
        "status": context["config"]["status_label"],
        "git": primary_module.git_state(context["repo_root"]),
        "release_check": context["release"],
        "run_real": context["run_real"],
        "real_reasons": context["real_reasons"],
        "labels_check": context["checked"]["labels"],
        "models_run": context["checked"]["models"],
        "rung_run": context["checked"]["rung"],
        "run_git": {
            name: [
                session.get("git")
                for session in manifest(folder, context["runner"]).get("sessions", [])
            ]
            for name, folder in (
                ("models", context["paths"].models_run_dir),
                ("rung", context["paths"].rung_run_dir),
            )
        },
        "run_manifest_config_checks": context["checked"]["config_checks"],
        "config_sha256": {
            path: primary_module.file_sha256(context["repo_root"] / path)
            for path in config_paths()
            if (context["repo_root"] / path).is_file()
        },
        "unit_counts": context["checked"]["counts"],
        "row_count_checks": context["row_counts"],
        "row_checks": context["row_checks"],
        "decomposition_groups": context["decomposition_counts"],
        "objective_consistency": context["consistency"],
        "inputs_sha256": context["input_hashes"],
        "versions": engine.package_versions(),
        "outputs": context["config"]["outputs"],
    }


def write_outputs(out_dir: Path, config: dict, tables: dict, record: dict) -> list[Path]:
    outputs = config["outputs"]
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


def check_rules(inputs: dict, config: dict) -> None:
    ls.check_registration(config, inputs["settings"], inputs["amendments"])
    lcs.check_consistency_config(config, inputs["models"])
    lcv.check_conventional(config, inputs["settings"])


def score_run(
    paths: Paths,
    sources: rd.Sources,
    config: dict,
    inputs: dict,
    rung: dict,
    repo_root: Path = CODE_ROOT,
    run_real: bool = False,
) -> dict:
    runner, settings = inputs["runner"], inputs["settings"]
    check_out_dir(paths.out_dir, input_folders(paths, repo_root, config, sources), config)
    folders = [paths.models_run_dir, paths.rung_run_dir, paths.splits_dir, paths.out_dir]
    reasons = real_reasons(repo_root, config, folders, sources)
    assert_real_allowed(reasons, run_real)
    release = None
    if run_real:
        release = lsg.assert_release(repo_root, config)
        assert_configured_folders(repo_root, config, paths)
    check_rules(inputs, config)
    checked = checked_runs(paths, inputs, config, rung, repo_root)
    groups = checked["groups"]
    checked["summaries"] = verified_summaries(paths, groups, runner)
    row_counts = lsg.row_count_checks(
        groups, checked["summaries"], checked["summaries"][lsg.HEADLINE_REFIT], rung, config
    )
    datas, best, row_checks, split_files = score_inputs(paths, sources, inputs, config, checked)
    gate_settings = am.pointed_values(inputs["amendments"]["n_eff_settings"], CODE_ROOT)
    tables, counts = ls.score_targets(datas, config, settings, inputs["amendments"], gate_settings)
    consistency_table, consistency = lcs.consistency_table(datas, best, config)
    tables[lcs.OBJECTIVE_CONSISTENCY] = consistency_table
    tables[lcv.CONVENTIONAL_METRICS] = lcv.conventional_table(
        datas, config, settings, inputs["amendments"]
    )
    extra = [*scoring_run.source_files(sources, inputs, datas), *split_files]
    record = provenance(
        {
            "config": config,
            "repo_root": repo_root,
            "release": release,
            "run_real": run_real,
            "real_reasons": reasons,
            "checked": checked,
            "runner": runner,
            "paths": paths,
            "row_counts": row_counts,
            "row_checks": row_checks,
            "decomposition_counts": counts,
            "consistency": consistency,
            "input_hashes": hashed_inputs(paths, groups, runner, extra),
        }
    )
    written = write_outputs(paths.out_dir, config, tables, record)
    lines = [*ls.count_lines(counts), lcs.summary_line(consistency)]
    return {"tables": tables, "provenance": record, "written": written, "lines": lines}
