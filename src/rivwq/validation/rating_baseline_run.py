from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rivwq.matching import primary as primary_module
from rivwq.validation import amendments as am
from rivwq.validation import features as ft
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import rating_baseline as rb
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import splits as sp

CODE_ROOT = rp.REPO_ROOT
FINAL = "final"
REHEARSAL = "rehearsal"
MODES = (FINAL, REHEARSAL)
DO_FCHL_NAME = "discharge-only per-station regression"
SENSITIVITY_CONFIG = "config/sensitivity_scoring.yaml"
DATA_CONFIG = "config/data.yaml"
HASHED_CONFIGS = [
    rb.CONFIG_NAME,
    "config/validation.yaml",
    "config/validation_amendments.yaml",
    "config/models.yaml",
    "config/sites.yaml",
    "config/validation_runner.yaml",
    "config/gate_table_audit.yaml",
    SENSITIVITY_CONFIG,
    DATA_CONFIG,
]
STOPS = (
    guards.GuardError,
    md.RealTablesError,
    rb.RatingConfigError,
    rb.RatingInputError,
    FileNotFoundError,
)


class OutDirError(guards.GuardError):
    pass


class RealDataError(guards.GuardError):
    pass


class RowCountError(guards.GuardError):
    pass


def read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_all(repo_root: Path = CODE_ROOT, config_path: Path = rb.CONFIG_PATH) -> tuple[dict, dict]:
    return rp.load_inputs(repo_root), rb.load_config(config_path)


def expected_columns(config: dict) -> dict[str, list[str]]:
    head = ["mode", "target", "option", "site_no", "n_train", "status"]
    tail = ["display_name", "wording"]
    return {
        "coefficients": [*head, *rb.coefficient_names(config), "x_min", "x_max", *tail],
        "station_status": [*head, "x_min", "x_max", "x_range", "condition_number", *tail],
    }


def config_problems(config: dict, inputs: dict, repo_root: Path = CODE_ROOT) -> list[str]:
    settings, models = inputs["settings"], inputs["models"]
    groups = settings["features"]["groups"]
    scope = settings["scope"]
    sensitivity = read_yaml(repo_root / SENSITIVITY_CONFIG)
    current_gee = read_yaml(repo_root / DATA_CONFIG)["current_runs"]["gee"]
    unit_set = inputs["registry"][config["training_rows"]["unit_feature_set"]]
    final, rehearsal = config["modes"][FINAL], config["modes"][REHEARSAL]
    x_feature, harmonics = config["x_feature"], list(config["harmonics"])
    checks = {
        "targets": (config["targets"], models["bo_runs"]["frozen"]["targets"]),
        "x feature group": (x_feature in groups[config["x_feature_group"]], True),
        "harmonics": (harmonics, list(groups[config["harmonics_group"]])),
        "seasonal names": (harmonics, ft.seasonal_names(settings)),
        "option A": (rb.option_features(config, "A"), [x_feature]),
        "option B": (rb.option_features(config, "B"), [x_feature, *harmonics]),
        "options": (sorted(config["options"]), list(rb.OPTIONS)),
        "min train rows": (
            config["min_train_rows"],
            settings["metrics"]["min_rows_for_macro_average"],
        ),
        "rows rule": (unit_set.rows_rule, config["training_rows"]["rows_rule"]),
        "rows used": (
            config["training_rows"]["rows_used_final"],
            sensitivity["frozen_bo"]["rows_used"],
        ),
        "frozen scenario": (config["training_rows"]["unit_scenario"], rp.FROZEN),
        "final years": (
            [final["first_year"], final["last_year"]],
            [scope["training_first_year"], scope["training_last_year"]],
        ),
        "rehearsal years": (
            [rehearsal["first_year"], rehearsal["last_year"], rehearsal["pseudo_test_year"]],
            [
                scope["training_first_year"],
                scope["training_last_year"] - 1,
                scope["training_last_year"],
            ],
        ),
        "row checks": ([final["check_rows_used"], rehearsal["check_rows_used"]], [True, False]),
        "splits dir run": (Path(config["training_rows"]["splits_dir"]).name, current_gee),
        "columns": (config["columns"], expected_columns(config)),
        "display targets": (sorted(config["display_names"]), sorted(config["targets"])),
        "rcond": (config["fit"]["rcond"], None),
        "statuses": (sorted(config["statuses"].values()), sorted(config["statuses"])),
        "out dirs differ": (final["out_dir"] != rehearsal["out_dir"], True),
    }
    problems = [
        f"{name}: config {found!r}, frozen settings {expected!r}"
        for name, (found, expected) in checks.items()
        if found != expected
    ]
    for target in config["display_names"]:
        if sorted(config["display_names"][target]) != list(rb.OPTIONS):
            problems.append(f"display names of {target} do not cover {rb.OPTIONS}")
    for target in config["discharge_only_name_targets"]:
        if config["display_names"][target]["A"] != DO_FCHL_NAME:
            problems.append(f"display name of {target} option A is not {DO_FCHL_NAME!r}")
    return problems


def assert_config(config: dict, inputs: dict, repo_root: Path = CODE_ROOT) -> None:
    problems = config_problems(config, inputs, repo_root)
    if problems:
        raise rb.RatingConfigError("; ".join(problems))


def assert_mode(mode: str) -> None:
    if mode not in MODES:
        raise rb.RatingConfigError(f"mode {mode!r} is not one of {MODES}")


def real_sources(repo_root: Path, splits_dir: Path, inputs: dict) -> rd.Sources:
    audit_settings = audit.load_config(repo_root / "config" / "gate_table_audit.yaml")
    modelling, covariates = md.real_table_paths(repo_root)
    band = am.band_source_settings(inputs["amendments"], repo_root)
    return rd.Sources(
        modelling,
        covariates,
        repo_root / band["tidy_dir"],
        splits_dir,
        band,
        audit_settings["expected_sha256_prefix"],
        audit_settings["expected_overpass_rows"],
    )


def frozen_unit(inputs: dict, config: dict, target: str):
    learner = inputs["settings"]["learners"]["primary"]
    feature_set = config["training_rows"]["unit_feature_set"]
    chosen = [
        unit
        for unit in rp.frozen_bo_units(inputs, learner)
        if unit.target == target and unit.feature_set == feature_set
    ]
    if len(chosen) != 1:
        raise rb.RatingConfigError(f"{target}: {len(chosen)} frozen {feature_set} units found")
    return chosen[0]


def station_list(inputs: dict, target: str) -> list[str]:
    settings = inputs["settings"]
    if target in sp.station_targets(settings):
        return sp.target_stations(inputs["sites"], settings, target)
    return rp.target_sites(inputs, target)


def training_rows(data: md.UnitData, config: dict) -> pd.DataFrame:
    columns = list(dict.fromkeys([config["x_feature"], *config["harmonics"]]))
    rows = data.ids[[sp.SITE, sp.DATE]].copy()
    rows[sp.SITE] = rows[sp.SITE].astype(str)
    rows[sp.YEAR] = rows[sp.DATE].dt.year.astype("int64")
    rows[rb.OBSERVED] = data.values.loc[rows.index].to_numpy(dtype="float64")
    for name in columns:
        rows[name] = data.features.loc[rows.index, name].to_numpy(dtype="float64")
    return rows.rename_axis(rb.ROW_INDEX).reset_index()


def mode_rows(rows: pd.DataFrame, config: dict, mode: str) -> pd.DataFrame:
    period = config["modes"][mode]
    inside = rows[sp.YEAR].between(period["first_year"], period["last_year"])
    return rows[inside].reset_index(drop=True)


def load_target_rows(sources: rd.Sources, inputs: dict, config: dict, target: str, mode: str):
    unit = frozen_unit(inputs, config, target)
    data = md.load_unit_data(unit, sources, inputs)
    return mode_rows(training_rows(data, config), config, mode), data.split_files


def check_rows_used(counts: dict[str, int], config: dict, mode: str) -> None:
    if not config["modes"][mode]["check_rows_used"]:
        return
    expected = config["training_rows"]["rows_used_final"]
    if counts != expected:
        raise RowCountError(f"training rows {counts} differ from the frozen BO rows {expected}")


def load_rows(sources: rd.Sources, inputs: dict, config: dict, mode: str) -> dict:
    rows, split_files = {}, {}
    with scoring.Progress("rating rows", len(config["targets"])) as progress:
        for target in config["targets"]:
            rows[target], split_files[target] = load_target_rows(
                sources, inputs, config, target, mode
            )
            progress.step()
    counts = {target: int(len(frame)) for target, frame in rows.items()}
    check_rows_used(counts, config, mode)
    return {"rows": rows, "split_files": split_files, "counts": counts}


def station_counts(rows: pd.DataFrame, stations: list[str]) -> dict[str, int]:
    found = rows[sp.SITE].value_counts()
    unknown = sorted(set(found.index) - set(stations))
    if unknown:
        raise rb.RatingInputError(f"training rows at stations outside the list {unknown}")
    return {site_no: int(found.get(site_no, 0)) for site_no in sorted(stations)}


def check_only(
    sources: rd.Sources,
    inputs: dict,
    config: dict,
    mode: str,
    run_real: bool,
    repo_root: Path = CODE_ROOT,
) -> list[str]:
    assert_mode(mode)
    assert_config(config, inputs, repo_root)
    assert_real_allowed(real_reasons(repo_root, config, sources), run_real)
    loaded = load_rows(sources, inputs, config, mode)
    lines = [f"mode {mode}: {rb.wording(config, mode)}"]
    for target in config["targets"]:
        counts = station_counts(loaded["rows"][target], station_list(inputs, target))
        enough = sum(count >= config["min_train_rows"] for count in counts.values())
        lines.append(
            f"{target}: {loaded['counts'][target]} rows, {len(counts)} stations, "
            f"{enough} with at least {config['min_train_rows']} rows"
        )
        lines += [f"  {target} {site_no}: {count} rows" for site_no, count in counts.items()]
    lines.append("check only: counts printed, no coefficient computed, nothing written")
    return lines


def plan_lines(config: dict, inputs: dict) -> list[str]:
    lines = [f"rating baseline config {rb.CONFIG_NAME}"]
    for target in config["targets"]:
        lines.append(f"{target}: {len(station_list(inputs, target))} stations in config/sites.yaml")
    lines.append(yaml.safe_dump(config, sort_keys=False).rstrip())
    lines.append("plan only: no data read")
    return lines


def real_reasons(repo_root: Path, config: dict, sources: rd.Sources) -> list[str]:
    data_dir = repo_root / config["real_data_dir"]
    paths = [sources.modelling_table, sources.covariates_table, sources.tidy_dir]
    reasons = [
        f"{path} is under {data_dir}"
        for path in [*paths, sources.splits_dir]
        if lg.is_inside(path, data_dir)
    ]
    reason = md.real_tables_reason(sources, CODE_ROOT)
    if reason is not None:
        reasons.append(reason)
    return reasons


def assert_real_allowed(reasons: list[str], run_real: bool) -> None:
    if reasons and not run_real:
        raise RealDataError(f"real inputs need --run-real: {'; '.join(reasons)}")


def input_folders(sources: rd.Sources, repo_root: Path) -> list[Path]:
    return [
        sources.modelling_table.parent,
        sources.covariates_table.parent,
        sources.tidy_dir,
        sources.splits_dir,
        repo_root / "config",
        sp.RAW_DATA_DIR,
    ]


def check_out_dir(out_dir: Path, folders: list[Path]) -> None:
    for folder in folders:
        if lg.is_inside(out_dir, folder) or lg.is_inside(folder, out_dir):
            raise OutDirError(f"--out-dir {out_dir} overlaps the input folder {folder}")
    if out_dir.exists():
        raise OutDirError(f"--out-dir {out_dir} exists; a rating run writes a new folder")


def assert_configured(repo_root: Path, config: dict, mode: str, out_dir: Path, sources) -> None:
    expected = {
        "out dir": (out_dir, repo_root / config["modes"][mode]["out_dir"]),
        "splits dir": (sources.splits_dir, repo_root / config["training_rows"]["splits_dir"]),
    }
    for name, (found, path) in expected.items():
        if Path(found).resolve() != path.resolve():
            raise OutDirError(f"a real {mode} rating run uses the {name} {path}, not {found}")


def assert_clean(repo_root: Path) -> dict:
    state = primary_module.git_state(repo_root)
    guards.assert_clean(state)
    return state


def fit_all(loaded: dict, inputs: dict, config: dict) -> list[rb.StationFit]:
    fits = []
    for target in config["targets"]:
        stations = station_list(inputs, target)
        fits += rb.fit_target(loaded["rows"][target], target, stations, config)
    return fits


def fitted_summary(fits: list[rb.StationFit], config: dict) -> dict:
    fitted = config["statuses"]["fitted"]
    summary = {}
    for target in config["targets"]:
        summary[target] = {}
        for option in rb.OPTIONS:
            chosen = [fit for fit in fits if fit.target == target and fit.option == option]
            summary[target][option] = {
                "stations": len(chosen),
                "fitted": sorted(fit.site_no for fit in chosen if fit.status == fitted),
                "not_fitted": {
                    fit.site_no: {"status": fit.status, "n_train": fit.n_train}
                    for fit in chosen
                    if fit.status != fitted
                },
            }
    return summary


def config_hashes(repo_root: Path) -> dict[str, str]:
    return {name: primary_module.file_sha256(repo_root / name) for name in HASHED_CONFIGS}


def input_hashes(sources: rd.Sources, loaded: dict) -> dict:
    names = sorted({name for files in loaded["split_files"].values() for name in files})
    return {
        "modelling_table": {
            "path": str(sources.modelling_table),
            "sha256": primary_module.file_sha256(sources.modelling_table),
        },
        "covariates_table": {
            "path": str(sources.covariates_table),
            "sha256": primary_module.file_sha256(sources.covariates_table),
        },
        "tidy_dir": str(sources.tidy_dir),
        "split_files": {
            name: primary_module.file_sha256(sources.splits_dir / name) for name in names
        },
    }


def provenance(context: dict) -> dict:
    config, mode, state = context["config"], context["mode"], context["git"]
    return {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "wording": rb.wording(config, mode),
        "years": [config["modes"][mode]["first_year"], config["modes"][mode]["last_year"]],
        "git": {
            "head": state["head"],
            "dirty": state["dirty"],
            "dirty_files": sorted(state["dirty_files"]),
        },
        "config_sha256": config_hashes(context["repo_root"]),
        "inputs": input_hashes(context["sources"], context["loaded"]),
        "row_counts": context["loaded"]["counts"],
        "rows_checked_against_frozen_bo": config["modes"][mode]["check_rows_used"],
        "stations": fitted_summary(context["fits"], config),
        "fit": config["fit"],
        "computes_error_skill_or_comparison": False,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }


def write_outputs(out_dir: Path, fits: list, config: dict, mode: str, record: dict) -> list:
    outputs = config["outputs"]
    out_dir.mkdir(parents=True)
    written = []
    for option in rb.OPTIONS:
        records = rb.coefficient_rows(fits, config, mode, option)
        path = out_dir / outputs["coefficients"][option]
        written.append(rb.write_table(records, config["columns"]["coefficients"], path, config))
    status_path = out_dir / outputs["station_status"]
    records = rb.status_rows(fits, config, mode)
    written.append(
        rb.write_table(records, config["columns"]["station_status"], status_path, config)
    )
    provenance_path = out_dir / outputs["provenance"]
    provenance_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", "utf-8")
    written.append(provenance_path)
    lines = [f"{primary_module.file_sha256(path)}  {path.name}" for path in written]
    checksum_path = out_dir / outputs["checksums"]
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [*written, checksum_path]


def result_lines(fits: list, loaded: dict, config: dict, mode: str) -> list[str]:
    summary = fitted_summary(fits, config)
    lines = [f"mode {mode}: {rb.wording(config, mode)}"]
    for target in config["targets"]:
        lines.append(f"{target}: {loaded['counts'][target]} training rows")
        for option in rb.OPTIONS:
            entry = summary[target][option]
            lines.append(
                f"  option {option}: {len(entry['fitted'])} fitted, "
                f"{len(entry['not_fitted'])} not fitted of {entry['stations']} stations"
            )
    return lines


def run(
    sources: rd.Sources,
    inputs: dict,
    config: dict,
    mode: str,
    out_dir: Path,
    run_real: bool,
    repo_root: Path = CODE_ROOT,
) -> dict:
    assert_mode(mode)
    assert_config(config, inputs, repo_root)
    check_out_dir(out_dir, input_folders(sources, repo_root))
    reasons = real_reasons(repo_root, config, sources)
    assert_real_allowed(reasons, run_real)
    if reasons:
        assert_configured(repo_root, config, mode, out_dir, sources)
        state = assert_clean(repo_root)
    else:
        state = primary_module.git_state(repo_root)
    loaded = load_rows(sources, inputs, config, mode)
    fits = fit_all(loaded, inputs, config)
    context = {
        "config": config,
        "mode": mode,
        "git": state,
        "repo_root": repo_root,
        "sources": sources,
        "loaded": loaded,
        "fits": fits,
    }
    written = write_outputs(out_dir, fits, config, mode, provenance(context))
    return {"written": written, "lines": result_lines(fits, loaded, config, mode), "fits": fits}
