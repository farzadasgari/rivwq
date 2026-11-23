from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import amendments as am
from rivwq.validation import features as ft
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring, scoring_run
from rivwq.validation import sensitivity_fchl as sfc
from rivwq.validation import sensitivity_regimes as srg
from rivwq.validation import sensitivity_scoring as ss
from rivwq.validation import sensitivity_scoring_guards as ssg
from rivwq.validation import sensitivity_scoring_inputs as ssi
from rivwq.validation import splits as sp

CODE_ROOT = rp.REPO_ROOT
PROVENANCE = "provenance"
PLAN_FILE = "sensitivity_scoring_plan.csv"
EXTRA_CONFIG_FILES = [
    ss.CONFIG_NAME,
    ss.GATE_A_NAME,
    "config/matching.yaml",
    "config/gate_table_audit.yaml",
]
STOPS = (
    guards.GuardError,
    scoring_run.UnitVerificationError,
    scoring_run.ConfigMismatchError,
    ss.SensitivityConfigError,
)


class OutDirError(guards.GuardError):
    pass


class RealDataError(guards.GuardError):
    pass


class FoldCountError(guards.GuardError):
    pass


@dataclass(frozen=True)
class Paths:
    models_run_dir: Path
    splits_dir: Path | None = None
    out_dir: Path | None = None


def load_all(config_path: Path = ss.CONFIG_PATH) -> tuple[dict, dict, dict]:
    return rp.load_inputs(CODE_ROOT), ss.load_config(config_path), ss.load_gate_a(CODE_ROOT)


def build_groups(inputs: dict, config: dict) -> tuple[list, dict]:
    models_units = rp.build_plan(inputs).units
    return models_units, ssg.unit_groups(models_units, config)


def plan_frame(groups: dict, config: dict) -> pd.DataFrame:
    scenarios = {**ss.plan_scenarios(config), **ss.fchl_plan_scenarios(config)}
    rows = []
    for name in ssg.GROUPS:
        for unit in groups[name]:
            rows.append(
                {
                    "group": name,
                    "unit_id": unit.unit_id,
                    "scenario": scenarios.get(unit.scenario, unit.scenario),
                    "plan_scenario": unit.scenario,
                    "target": unit.target,
                    "learner": unit.learner,
                    "feature_set": unit.feature_set,
                    "fold": unit.fold,
                    "hyperparameters_run": unit.hyperparameters_run,
                }
            )
    return pd.DataFrame(rows)


def plan_lines(groups: dict, config: dict) -> list[str]:
    lines = ssg.plan_text_lines(groups, config)
    lines.append(f"outputs: {', '.join(config['outputs'].values())}")
    lines.append(f"release tag: {config['release']['tag']}")
    lines.append(f"status: {config['status_label']}")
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


def protected_folders(repo_root: Path, config: dict) -> list[Path]:
    inputs = config["inputs"]
    return [
        repo_root / inputs["models_run"]["dir"],
        repo_root / inputs["headline_scoring"]["dir"],
        repo_root / inputs["ladder_scoring"]["dir"],
        repo_root / "config",
    ]


def input_folders(paths: Paths, repo_root: Path, config: dict, sources=None) -> list[Path]:
    folders = [paths.models_run_dir, *protected_folders(repo_root, config)]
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
        "out dir": (paths.out_dir, config["out_dir"]),
    }
    for name, (found, configured) in expected.items():
        path = repo_root / configured
        if found is None or Path(found).resolve() != path.resolve():
            raise OutDirError(f"a real scoring run uses the {name} {path}, not {found}")


def config_paths() -> list[str]:
    return [*engine.CONFIG_FILES, *EXTRA_CONFIG_FILES]


def manifest(folder: Path, runner: dict) -> dict:
    return lsg.read_json(folder / runner["files"]["manifest"])


def check_only(paths: Paths, inputs: dict, config: dict, repo_root: Path) -> dict:
    models_units = rp.build_plan(inputs).units
    return ssg.hash_only_check(
        paths.models_run_dir, models_units, inputs["runner"], config, repo_root
    )


def checked_runs(paths: Paths, inputs: dict, config: dict, repo_root: Path) -> dict:
    runner = inputs["runner"]
    models_units, groups = build_groups(inputs, config)
    labels = lsg.check_labels(repo_root, config)
    models = ssg.check_models_run(paths.models_run_dir, models_units, runner, config)
    config_checks = scoring_run.check_config_hashes(
        manifest(paths.models_run_dir, runner), repo_root, config_paths()
    )
    counts = ssg.assert_unit_counts(groups, config)
    return {
        "models_units": models_units,
        "groups": groups,
        "labels": labels,
        "models": models,
        "config_checks": config_checks,
        "counts": counts,
        "scenario_counts": ssg.scenario_unit_counts(groups[ssg.SENSITIVITY], config),
    }


def verified_summaries(paths: Paths, groups: dict, runner: dict) -> dict:
    return {
        name: scoring_run.verify_units(paths.models_run_dir, runner, groups[name])
        for name in ssg.GROUPS
    }


def units_by(units: list, *names: str) -> dict:
    result: dict = {}
    for unit in units:
        result.setdefault(tuple(getattr(unit, name) for name in names), []).append(unit)
    return result


def frozen_groups(units: list, config: dict, name: str, target: str) -> tuple[str, ...]:
    found = tuple(
        sorted(
            {
                unit.fold
                for unit in units
                if unit.hyperparameters_run == config["frozen_bo"]["scenario"]
            }
        )
    )
    expected = tuple(ss.scenario_settings(config, name).get("frozen_hyperparameter_groups", []))
    if found != expected:
        raise FoldCountError(f"{name} {target}: frozen hyperparameter groups {found}")
    return found


def check_folds(data: ss.ScenarioData, folds: int, rows: int) -> None:
    found = data.rows[ss.FOLD].nunique()
    if found != folds or len(data.rows) != rows:
        raise FoldCountError(
            f"{data.scenario} {data.target}: {found} folds and {len(data.rows)} rows, "
            f"config expects {folds} and {rows}"
        )


class Loader:
    def __init__(self, paths: Paths, sources: rd.Sources, inputs: dict, summaries: dict):
        self.run_dir = paths.models_run_dir
        self.rows = ssi.RowLoader(sources, inputs)
        self.summaries = {key: value for part in summaries.values() for key, value in part.items()}
        self.checks: list[dict] = []
        self.progress: scoring.Progress | None = None

    def load(self, units: list, group_is_fold: bool) -> ssi.Pieces:
        pieces, checks = ssi.load_units(
            self.run_dir, units, self.summaries, self.rows, group_is_fold, self.progress
        )
        self.checks += checks
        return pieces


def load_headlines(loader: Loader, groups: dict, config: dict) -> dict[str, ss.ScenarioData]:
    by_target = units_by(groups[ssg.HEADLINE_REFIT], "target")
    item = config["headline"]
    headlines = {}
    for target in config["targets"]:
        pieces = loader.load(by_target[(target,)], item["group_column"] == ss.GROUP)
        data = ssi.assemble(item["plan_scenario"], target, item["group_column"], pieces)
        check_folds(data, item["folds"][target], item["test_rows_per_set"][target])
        headlines[target] = data
    return headlines


def load_sensitivities(loader: Loader, groups: dict, config: dict, headlines: dict) -> list:
    by_key = units_by(groups[ssg.SENSITIVITY], "scenario", "target")
    datas = []
    for name, item in config["scenarios"].items():
        for target in item["targets"]:
            units = by_key[(item["plan_scenario"], target)]
            pieces = loader.load(units, item["group_column"] == ss.GROUP)
            frozen = frozen_groups(units, config, name, target)
            data = ssi.assemble(name, target, item["group_column"], pieces, frozen)
            check_folds(data, item["folds"][target], item["test_rows_per_set"][target])
            if item["kind"] == ss.VARIANT:
                data = ssi.with_headline_models(data, headlines[target], item["compared_with"])
            datas.append(data)
    return datas


def load_fchl(loader: Loader, groups: dict, config: dict) -> list:
    units = groups[ssg.FCHL_REFIT] + groups[ssg.FCHL_FLOOR]
    by_scenario = units_by(units, "scenario")
    fchl = config["fchl"]
    datas = []
    for item in fchl["schemes"].values():
        pieces = loader.load(by_scenario[(item["plan_scenario"],)], False)
        data = ssi.assemble(item["plan_scenario"], fchl["target"], fchl["group_column"], pieces)
        check_folds(data, item["folds"], fchl["test_rows_per_set"])
        datas.append(data)
    return datas


def load_inputs(paths: Paths, sources: rd.Sources, inputs: dict, config: dict, checked: dict):
    groups = checked["groups"]
    loader = Loader(paths, sources, inputs, checked["summaries"])
    total = sum(len(groups[name]) for name in ssg.PREDICTION_GROUPS)
    with scoring.Progress("loading units", total) as progress:
        loader.progress = progress
        headlines = load_headlines(loader, groups, config)
        datas = load_sensitivities(loader, groups, config, headlines)
        fchl = load_fchl(loader, groups, config)
    return {
        "headlines": headlines,
        "datas": datas,
        "fchl": fchl,
        "row_checks": loader.checks,
        "split_files": loader.rows.read,
    }


def score_tables(loaded: dict, context: dict) -> dict[str, pd.DataFrame]:
    config = context["config"]
    with scoring.Progress("sensitivity scoring", len(loaded["datas"])) as progress:
        tables = ss.score_scenarios(loaded["datas"], loaded["headlines"], context, progress)
    with scoring.Progress("regimes and fChl", 2) as progress:
        tables.update(srg.regime_tables(loaded["headlines"], context))
        progress.step()
        tables.update(sfc.fchl_tables(loaded["fchl"], context))
        progress.step()
    return {name: ss.labelled(table, config) for name, table in tables.items()}


def unit_files(run_dir: Path, runner: dict, units: list, names: list[str]) -> list[Path]:
    return [
        engine.unit_directory(run_dir, runner, unit.unit_id) / name
        for unit in units
        for name in names
    ]


def source_files(sources: rd.Sources, inputs: dict, loaded: dict) -> list[Path]:
    datas = [*loaded["headlines"].values(), *loaded["datas"], *loaded["fchl"]]
    sites = sorted({site for data in datas for site in data.rows[sp.SITE].astype(str)})
    bands = ft.tidy_paths(sources.tidy_dir, sites, sources.band, inputs["settings"])
    files = [sources.modelling_table, sources.covariates_table, *loaded["split_files"]]
    return [*files, *bands]


def hashed_inputs(paths: Paths, groups: dict, runner: dict, extra: list[Path]) -> dict:
    files = runner["files"]
    run_names = [files["plan"], files["progress"], files["manifest"]]
    predictions = [runner["models_job"]["predictions_file"], files["summary"], files["done_marker"]]
    bo_names = [files["bo_best_hyperparameters"], files["summary"], files["done_marker"]]
    run_dir = paths.models_run_dir
    hashed = [run_dir / name for name in run_names]
    for name in ssg.PREDICTION_GROUPS:
        hashed += unit_files(run_dir, runner, groups[name], predictions)
    hashed += unit_files(run_dir, runner, groups[ssg.FROZEN_BO], bo_names)
    hashed += extra
    return {str(path): primary_module.file_sha256(path) for path in hashed if path.is_file()}


def provenance(context: dict) -> dict:
    checked = context["checked"]
    return {
        "created_at": engine.now_text(),
        "status": context["config"]["status_label"],
        "git": primary_module.git_state(context["repo_root"]),
        "release_check": context["release"],
        "run_real": context["run_real"],
        "real_reasons": context["real_reasons"],
        "labels_check": checked["labels"],
        "models_run": checked["models"],
        "run_git": [
            session.get("git")
            for session in manifest(context["paths"].models_run_dir, context["runner"]).get(
                "sessions", []
            )
        ],
        "run_manifest_config_checks": checked["config_checks"],
        "config_sha256": {
            path: primary_module.file_sha256(context["repo_root"] / path)
            for path in config_paths()
            if (context["repo_root"] / path).is_file()
        },
        "unit_counts": checked["counts"],
        "scenario_unit_counts": checked["scenario_counts"],
        "row_count_checks": context["row_counts"],
        "row_checks": context["row_checks"],
        "dn_flag_check": context["dn_flag"],
        "inputs_sha256": context["input_hashes"],
        "versions": engine.package_versions(),
        "outputs": context["config"]["outputs"],
    }


def write_outputs(out_dir: Path, config: dict, tables: dict, record: dict) -> list[Path]:
    outputs = config["outputs"]
    if set(tables) | {PROVENANCE} != set(outputs):
        raise OutDirError(f"tables {sorted(tables)} differ from the configured outputs")
    if ss.LABELS_FILE in outputs.values():
        raise OutDirError(f"the sensitivity scoring never writes a file named {ss.LABELS_FILE}")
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


def summary_lines(tables: dict, checked: dict, dn_flag: dict) -> list[str]:
    lines = [
        f"units scored: {sum(checked['counts'][name] for name in ssg.PREDICTION_GROUPS)}",
        f"DN-flagged rows in the Full rows: {dn_flag['flagged_full_rows']}",
    ]
    for name, table in tables.items():
        lines.append(f"{name}: {len(table)} rows")
    return lines


def score_run(
    paths: Paths,
    sources: rd.Sources,
    config: dict,
    inputs: dict,
    gate_a_settings: dict,
    repo_root: Path = CODE_ROOT,
    run_real: bool = False,
) -> dict:
    runner = inputs["runner"]
    check_out_dir(paths.out_dir, input_folders(paths, repo_root, config, sources), config)
    folders = [paths.models_run_dir, paths.splits_dir, paths.out_dir]
    reasons = real_reasons(repo_root, config, folders, sources)
    assert_real_allowed(reasons, run_real)
    release = None
    if run_real:
        release = lsg.assert_release(repo_root, config)
        assert_configured_folders(repo_root, config, paths)
    ss.check_settings(config, inputs, gate_a_settings)
    checked = checked_runs(paths, inputs, config, repo_root)
    groups = checked["groups"]
    checked["summaries"] = verified_summaries(paths, groups, runner)
    row_counts = ssg.row_count_checks(groups, checked["summaries"], config)
    dn_flag = ssg.check_dn_flag(sources, inputs, config)
    loaded = load_inputs(paths, sources, inputs, config, checked)
    context = {
        "config": config,
        "settings": inputs["settings"],
        "amendments": inputs["amendments"],
        "gate_settings": am.pointed_values(inputs["amendments"]["n_eff_settings"], CODE_ROOT),
    }
    tables = score_tables(loaded, context)
    extra = source_files(sources, inputs, loaded)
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
            "row_checks": loaded["row_checks"],
            "dn_flag": dn_flag,
            "input_hashes": hashed_inputs(paths, groups, runner, extra),
        }
    )
    written = write_outputs(paths.out_dir, config, tables, record)
    return {
        "tables": tables,
        "provenance": record,
        "written": written,
        "lines": summary_lines(tables, checked, dn_flag),
    }
