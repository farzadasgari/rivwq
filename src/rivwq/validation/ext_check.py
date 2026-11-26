from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_guards as eg
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import oot_job as oj
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, REFIT, REFIT_ONLY, Unit

CODE_ROOT = rp.REPO_ROOT
HEADLINE_REFIT = "headline_refit"
HEADLINE_BO = "headline_bo"
LEAVE_YEAR_OUT = "leave_year_out"
UNIT_GROUPS = (HEADLINE_REFIT, HEADLINE_BO, LEAVE_YEAR_OUT)
OUT_OF_TIME_MODE = eg.FINAL_MODE


class RowCheckError(eg.guards.GuardError):
    pass


@dataclass(frozen=True)
class Context:
    paths: ec.ExtensionPaths
    inputs: dict
    config: dict
    values: dict
    run_real: bool
    machine: str | None = None


def load_all(code_root: Path = CODE_ROOT) -> tuple[dict, dict]:
    return rp.load_inputs(code_root), ec.load_config(code_root / ec.CONFIG_NAME)


def sets_by_target(config: dict) -> dict[str, list[str]]:
    used: dict[str, set[str]] = {target: set() for target in config["common"]["targets"]}
    used[config["e1"]["target"]] |= set(config["e1"]["comparators"])
    for target in config["e2"]["targets"]:
        pairs = config["e2"]["comparisons"].values()
        used[target] |= {name for pair in pairs for name in pair} - {config["e2"]["set_name"]}
    for target in config["e3"]["targets"]:
        used[target] |= set(config["e3"]["comparison"])
    for target in config["e4"]["targets"]:
        used[target] |= set(config["e4"]["sets"])
    return {target: sorted(names) for target, names in used.items()}


def bo_sets(config: dict) -> list[str]:
    return sorted({config["e2"]["base_set"], *config["e4"]["sets"]})


def needed_units(plan_units: list[Unit], config: dict) -> dict[str, list[Unit]]:
    learners = set(config["common"]["learners"])
    sets = sets_by_target(config)
    lyo = config["e1"]["leave_year_out"]["scenario"]
    groups = {
        HEADLINE_REFIT: [
            unit
            for unit in plan_units
            if unit.kind == REFIT
            and unit.scenario == rp.HEADLINE
            and unit.learner in learners
            and unit.feature_set in sets.get(unit.target, [])
        ],
        HEADLINE_BO: [
            unit
            for unit in plan_units
            if unit.kind == BO
            and unit.scenario == rp.HEADLINE
            and unit.learner in learners
            and unit.target in sets
            and unit.feature_set in bo_sets(config)
        ],
        LEAVE_YEAR_OUT: [
            unit
            for unit in plan_units
            if unit.kind == REFIT_ONLY
            and unit.scenario == lyo
            and unit.learner in learners
            and unit.target == config["e1"]["target"]
            and unit.feature_set in config["e1"]["comparators"]
        ],
    }
    return {name: sorted(units, key=lambda unit: unit.unit_id) for name, units in groups.items()}


def split_names(config: dict, inputs: dict) -> dict[str, str]:
    settings = inputs["settings"]
    names = {}
    for target in config["common"]["targets"]:
        names[f"headline {target}"] = rd.split_name(rp.HEADLINE, target, settings)
        names[f"inner {target}"] = rd.inner_name(target, settings)
    lyo = config["e1"]["leave_year_out"]["scenario"]
    target = config["e1"]["target"]
    names[f"leave_year_out {target}"] = rd.split_name(lyo, target, settings)
    return names


def complete_case_names(config: dict) -> dict[str, str]:
    pattern = config["inputs"]["complete_case_pattern"]
    return {target: pattern.format(target=target) for target in config["common"]["targets"]}


def listed_hashes(ctx: Context, folder: Path, names: list[str]) -> list[str]:
    config, rules = ctx.config, ctx.inputs["runner"]["forbidden_inputs"]
    listing = Path(folder) / config["inputs"]["checksum_list"]
    eg.assert_read_allowed(listing, config, rules, ctx.paths.repo_root)
    listed = dict(eg.checksum_lines(listing))
    lines, problems = [], []
    for name in names:
        found = eg.hash_file(Path(folder) / name, config, rules, ctx.paths.repo_root)
        if listed.get(name) != found:
            problems.append(f"{name} sha256 {found[:12]} differs from {listing.name}")
        lines.append(f"{name} {found}")
    if problems:
        raise eg.InputHashError("; ".join(problems))
    return lines


def models_run_check(ctx: Context, plan_units: list[Unit]) -> dict:
    run = {
        "run_id": ctx.values["models_run"]["run_id"],
        "plan_hash": ctx.values["models_run"]["plan_hash"],
    }
    runner = ctx.inputs["runner"]
    eg.assert_read_allowed(
        ctx.paths.models_run_dir, ctx.config, runner["forbidden_inputs"], ctx.paths.repo_root
    )
    problems = lsg.status_problems(ctx.paths.models_run_dir, plan_units, runner, run)
    if len(plan_units) != ctx.values["models_run"]["units_total"]:
        problems.append(
            f"the plan built now has {len(plan_units)} units, "
            f"config {ctx.values['models_run']['units_total']}"
        )
    if problems:
        raise lsg.RunStatusError(f"{ctx.paths.models_run_dir}: {'; '.join(problems)}")
    return {"run_id": run["run_id"], "units": len(plan_units), "plan_hash": run["plan_hash"]}


def hash_groups(ctx: Context, groups: dict) -> tuple[dict, dict]:
    runner = ctx.inputs["runner"]
    lines, summaries = {}, {}
    for name in UNIT_GROUPS:
        lines[name], summaries[name] = lsg.hash_units(
            ctx.paths.models_run_dir, runner, groups[name], f"hashing {name} units"
        )
    return lines, summaries


def read_rows(ctx: Context, path: Path, columns: list[str]) -> pd.DataFrame:
    rules = ctx.inputs["runner"]["forbidden_inputs"]
    with eg.ExtensionReadGuard(ctx.config, rules, ctx.paths.repo_root):
        return pd.read_parquet(path, columns=columns)


def role_counts(split: pd.DataFrame, rows: pd.Index, by: list[str], role: str) -> dict:
    chosen = split[(split["role"] == role) & split[sp.ROW_INDEX].isin(rows)]
    counts = {}
    for key, size in chosen.groupby(by).size().items():
        parts = key if isinstance(key, tuple) else (key,)
        counts[tuple(str(part) for part in parts)] = int(size)
    return counts


def refit_problems(units: list[Unit], summaries: dict, tests: dict, trains: dict) -> list[str]:
    problems = []
    for unit in units:
        summary = summaries[unit.unit_id]
        key = (unit.target, unit.fold)
        if summary.get("test_rows") != tests.get(key) or summary.get("train_rows") != trains.get(
            key
        ):
            problems.append(
                f"{unit.unit_id}: summary rows "
                f"{summary.get('train_rows')}/{summary.get('test_rows')}, "
                f"split and complete-case rows {trains.get(key)}/{tests.get(key)}"
            )
    return problems


def bo_problems(units: list[Unit], summaries: dict, tests: dict, trains: dict) -> list[str]:
    problems = []
    for unit in units:
        summary = summaries[unit.unit_id]
        entries = summary.get("inner_fold_rows") or []
        if summary.get("inner_folds") != unit.inner_folds or len(entries) != unit.inner_folds:
            problems.append(
                f"{unit.unit_id}: {summary.get('inner_folds')} inner folds, plan {unit.inner_folds}"
            )
            continue
        for entry in entries:
            key = (unit.target, unit.fold, str(entry["fold"]))
            if entry.get("test_rows") != tests.get(key) or entry.get("train_rows") != trains.get(
                key
            ):
                problems.append(
                    f"{unit.unit_id}: inner fold {entry['fold']} rows differ from the split file"
                )
    return problems


def split_row_checks(ctx: Context, groups: dict, summaries: dict) -> dict:
    config, settings = ctx.config, ctx.inputs["settings"]
    cc_rows = {
        target: pd.Index(
            read_rows(ctx, ctx.paths.features_dir / name, [sp.ROW_INDEX])[sp.ROW_INDEX]
        )
        for target, name in complete_case_names(config).items()
    }
    columns = ["outer_fold", "fold", "role", sp.ROW_INDEX, *settings["scope"]["join_keys"]]
    counts: dict[str, tuple[dict, dict]] = {}
    for label, name in split_names(config, ctx.inputs).items():
        kind, target = label.split(" ")
        split = read_rows(ctx, ctx.paths.splits_dir / name, columns)
        by = ["outer_fold", "fold"] if kind == "inner" else ["fold"]
        tests, trains = counts.setdefault(kind, ({}, {}))
        for key, size in role_counts(split, cc_rows[target], by, sp.TEST).items():
            tests[(target, *key)] = size
        for key, size in role_counts(split, cc_rows[target], by, sp.TRAIN).items():
            trains[(target, *key)] = size
    problems = refit_problems(
        groups[HEADLINE_REFIT], summaries[HEADLINE_REFIT], *counts["headline"]
    )
    problems += bo_problems(groups[HEADLINE_BO], summaries[HEADLINE_BO], *counts["inner"])
    problems += refit_problems(
        groups[LEAVE_YEAR_OUT], summaries[LEAVE_YEAR_OUT], *counts[LEAVE_YEAR_OUT]
    )
    if problems:
        shown = "; ".join(problems[: eg.SHOWN])
        raise RowCheckError(f"{len(problems)} row count problems: {shown}")
    bo_summaries = summaries[HEADLINE_BO]
    return {
        "complete_case_rows": {target: int(len(rows)) for target, rows in cc_rows.items()},
        "headline_folds": len({(unit.target, unit.fold) for unit in groups[HEADLINE_REFIT]}),
        "inner_folds": sum(
            len(bo_summaries[unit.unit_id]["inner_fold_rows"]) for unit in groups[HEADLINE_BO]
        ),
        "year_folds": len({(unit.target, unit.fold) for unit in groups[LEAVE_YEAR_OUT]}),
    }


def summary_row_checks(ctx: Context, groups: dict, summaries: dict) -> dict:
    expected = ctx.values["headline_rows"]["expected_test_rows"]
    seeds = {"learner_seeds": ec.learner_seeds(ctx.values)}
    totals = {"expected_test_rows": expected}
    problems = []
    for name in (HEADLINE_REFIT, LEAVE_YEAR_OUT):
        units, found = groups[name], summaries[name]
        problems += lsg.fold_rows_problems(units, found, ("target", "fold"))
        problems += lsg.total_rows_problems(units, found, totals)
        problems += lsg.seed_problems(units, found, seeds)
    bo = groups[HEADLINE_BO]
    used: dict = {}
    for unit in bo:
        value = summaries[HEADLINE_BO][unit.unit_id].get("rows_used")
        used.setdefault((unit.target, unit.fold), set()).add(value)
    problems += [
        f"{key}: rows_used differ between BO units {sorted(map(str, v))}"
        for key, v in sorted(used.items())
        if len(v) != 1
    ]
    if problems:
        raise RowCheckError(
            f"{len(problems)} row count problems: {'; '.join(problems[: eg.SHOWN])}"
        )
    first_learner = ctx.config["common"]["learners"][0]
    first_set = {target: names[0] for target, names in sets_by_target(ctx.config).items()}
    per_target = Counter()
    for unit in groups[HEADLINE_REFIT]:
        if unit.learner == first_learner and unit.feature_set == first_set[unit.target]:
            per_target[unit.target] += int(summaries[HEADLINE_REFIT][unit.unit_id]["test_rows"])
    return {"headline_test_rows": dict(sorted(per_target.items()))}


def oot_section(package: str) -> str:
    return package.removesuffix("_oot")


def oot_unit_ids(config: dict, package: str | None = None) -> list[str]:
    packages = [package] if package else list(config["packages"]["reads_out_of_time"])
    found = []
    for name in packages:
        section = config[oot_section(name)]
        sets = section["comparison"] if "comparison" in section else section["sets"]
        for target in section["targets"]:
            for learner in config["common"]["learners"]:
                found += [oj.unit_id(target, learner, feature_set) for feature_set in sets]
    return sorted(set(found))


def oot_unit_files(config: dict, values: dict, runner: dict, package: str | None) -> list[str]:
    units_dir = runner["files"]["units_dir"]
    name = values["out_of_time"]["unit_predictions"]
    return [f"{units_dir}/{unit_id}/{name}" for unit_id in oot_unit_ids(config, package)]


def oot_parsed_files(config: dict, values: dict, runner: dict, package: str | None) -> list[str]:
    out_of_time = values["out_of_time"]
    names = [runner["files"]["manifest"], out_of_time["checksums"]]
    if package is None:
        return names
    names += [out_of_time["test_rows"], *oot_unit_files(config, values, runner, package)]
    if "rating_option" in config[oot_section(package)]["out_of_time"]:
        names.append(out_of_time["rating_predictions"])
    return names


def oot_needed_files(config: dict, values: dict, runner: dict) -> list[str]:
    checksums = values["out_of_time"]["checksums"]
    names = set()
    for package in config["packages"]["reads_out_of_time"]:
        names |= set(oot_parsed_files(config, values, runner, package))
    return sorted(names - {checksums})


def oot_allowed_paths(
    paths: ec.ExtensionPaths, config: dict, values: dict, runner: dict, package: str | None
) -> list[Path]:
    names = oot_parsed_files(config, values, runner, package)
    return [paths.oot_run_dir / name for name in names] + [paths.oot_ledger]


def oot_check(ctx: Context) -> dict | None:
    paths, config, values = ctx.paths, ctx.config, ctx.values
    runner = ctx.inputs["runner"]
    if not paths.oot_run_dir.exists():
        return None
    allowed = set(oot_allowed_paths(paths, config, values, runner, None))
    rules = runner["forbidden_inputs"]
    for path in allowed:
        eg.assert_read_allowed(path, config, rules, paths.repo_root, allowed)
    manifest = eg.read_manifest(paths.oot_run_dir, runner)
    run = eg.assert_manifest(manifest, OUT_OF_TIME_MODE, len(oot_unit_ids(config)))
    checked = eg.assert_checksums(
        paths.oot_run_dir,
        values["out_of_time"]["checksums"],
        oot_needed_files(config, values, runner),
    )
    ledger = eg.hash_file(paths.oot_ledger, config, rules, paths.repo_root, allowed)
    eg.assert_manifest_ledger(manifest, ledger)
    return {
        "run": run,
        "checksums_sha256": checked["sha256"],
        "files": checked["files"],
        "lines": checked["lines"],
        "ledger_sha256": ledger,
        "parsed": oot_parsed_files(config, values, runner, None),
    }


def labels_sha256(ctx: Context) -> str:
    rules = ctx.inputs["runner"]["forbidden_inputs"]
    found = eg.hash_file(ctx.paths.labels, ctx.config, rules, ctx.paths.repo_root)
    expected = ctx.values["out_of_time"]["labels_sha256"]
    if found != expected:
        raise eg.InputHashError(
            f"{ctx.paths.labels} sha256 {found[:12]} differs from "
            f"config/out_of_time.yaml {expected[:12]}"
        )
    return found


def package_counts(groups: dict, config: dict, values: dict) -> dict:
    seeds = len(ec.learner_seeds(values))
    refits = groups[HEADLINE_REFIT]
    base = config["e2"]["base_set"]
    e2_units = [
        unit
        for unit in refits
        if unit.feature_set == base and unit.target in config["e2"]["targets"]
    ]
    e4_units = [
        unit
        for unit in groups[HEADLINE_BO]
        if unit.feature_set in config["e4"]["sets"] and unit.target in config["e4"]["targets"]
    ]
    inner = sum(unit.inner_folds for unit in e4_units)
    e1_folds = {unit.fold for unit in refits if unit.target == config["e1"]["target"]}
    year_folds = {unit.fold for unit in groups[LEAVE_YEAR_OUT]}
    return {
        "e1_folds": len(e1_folds),
        "e1_year_folds": len(year_folds),
        "e2_units": len(e2_units),
        "e2_fits": len(e2_units) * seeds,
        "e4_units": len(e4_units),
        "e4_inner_folds": inner,
        "e4_fits": inner * seeds,
    }


def out_dir_state(ctx: Context) -> dict:
    config = ctx.config
    present = [name for name in config["packages"]["names"] if (ctx.paths.out_dir / name).exists()]
    partial = [
        name
        for name in config["packages"]["names"]
        if eg.package_dirs(ctx.paths.out_dir, config, name)[1].exists()
    ]
    ledgers = (
        sorted(path.name for path in ctx.paths.ledger_dir.glob("*.json"))
        if ctx.paths.ledger_dir.is_dir()
        else []
    )
    return {
        "path": str(ctx.paths.out_dir),
        "finished": present,
        "partial": partial,
        "ledgers": ledgers,
    }


class ReleaseFilesError(eg.guards.GuardError):
    pass


def release_files_check(repo_root: Path, config: dict) -> dict:
    missing, untracked = [], []
    for name in config["release"]["files"]:
        if not (Path(repo_root) / name).is_file():
            missing.append(name)
            continue
        shown = eg.guards.git(Path(repo_root), "ls-files", "--error-unmatch", "--", name)
        if shown.returncode != 0:
            untracked.append(name)
    if missing or untracked:
        raise ReleaseFilesError(
            f"release files missing {missing[: eg.SHOWN]}, "
            f"not tracked by git {untracked[: eg.SHOWN]}"
        )
    return {"present": len(config["release"]["files"])}


def oot_hashes(ctx: Context) -> dict | None:
    paths, config, values = ctx.paths, ctx.config, ctx.values
    runner = ctx.inputs["runner"]
    if not paths.oot_run_dir.exists():
        return None
    allowed = set(oot_allowed_paths(paths, config, values, runner, None))
    rules = runner["forbidden_inputs"]
    checksums = paths.oot_run_dir / values["out_of_time"]["checksums"]
    return {
        "checksums_sha256": eg.hash_file(checksums, config, rules, paths.repo_root, allowed),
        "ledger_sha256": eg.hash_file(paths.oot_ledger, config, rules, paths.repo_root, allowed),
        "lines": [],
    }


def inputs_check(ctx: Context, parse_out_of_time: bool = True) -> dict:
    paths, config, inputs = ctx.paths, ctx.config, ctx.inputs
    plan_units = rp.build_plan(inputs).units
    models = models_run_check(ctx, plan_units)
    groups = needed_units(plan_units, config)
    lines, summaries = hash_groups(ctx, groups)
    split_lines = listed_hashes(ctx, paths.splits_dir, list(split_names(config, inputs).values()))
    cc_lines = listed_hashes(ctx, paths.features_dir, list(complete_case_names(config).values()))
    rows = summary_row_checks(ctx, groups, summaries)
    rows.update(split_row_checks(ctx, groups, summaries))
    rules = inputs["runner"]["forbidden_inputs"]
    fold_scores = eg.hash_file(paths.fold_scores, config, rules, paths.repo_root)
    labels = labels_sha256(ctx)
    oot = oot_check(ctx) if parse_out_of_time else oot_hashes(ctx)
    unit_lines = [line for name in UNIT_GROUPS for line in lines[name]]
    values = {
        "config": primary_module.file_sha256(paths.config_path),
        "headline_units": lsg.digest(unit_lines),
        "splits": lsg.digest(split_lines),
        "complete_case": lsg.digest(cc_lines),
        "fold_scores": fold_scores,
        "labels": labels,
        "oot_checksums": None if oot is None else oot["checksums_sha256"],
        "oot_ledger": None if oot is None else oot["ledger_sha256"],
    }
    every = [
        *unit_lines,
        *(f"split {line}" for line in split_lines),
        *(f"complete_case {line}" for line in cc_lines),
    ]
    every += [f"fold_scores {fold_scores}", f"labels {labels}", f"config {values['config']}"]
    if oot is not None:
        every += [f"out_of_time {line}" for line in oot["lines"]]
        every += [
            f"out_of_time_checksums {oot['checksums_sha256']}",
            f"out_of_time_ledger {oot['ledger_sha256']}",
        ]
    return {
        "models": models,
        "groups": groups,
        "summaries": summaries,
        "units": {name: len(groups[name]) for name in UNIT_GROUPS},
        "per_target": {
            name: dict(sorted(Counter(u.target for u in groups[name]).items()))
            for name in UNIT_GROUPS
        },
        "files_hashed": {name: len(lines[name]) for name in UNIT_GROUPS},
        "rows": rows,
        "splits": len(split_lines),
        "complete_case": len(cc_lines),
        "out_of_time": None
        if oot is None or not parse_out_of_time
        else {key: oot[key] for key in ("run", "files", "parsed")},
        "values": values,
        "digest_lines": len(every),
        "digest": lsg.digest(every),
        "package_counts": package_counts(groups, config, ctx.values),
    }


def check_only(ctx: Context) -> dict:
    eg.assert_real_allowed(ctx.paths, ctx.config, ctx.run_real, CODE_ROOT)
    ec.assert_config(ctx.config, CODE_ROOT)
    if ctx.machine is not None and ctx.machine not in ctx.config["ledger"]["machine_values"]:
        raise eg.MachineError(f"unknown machine {ctx.machine!r}")
    release = release_files_check(ctx.paths.repo_root, ctx.config)
    checked = inputs_check(ctx)
    state = primary_module.git_state(ctx.paths.repo_root)
    return {
        **{key: value for key, value in checked.items() if key not in ("groups", "summaries")},
        "release_files": release,
        "git_head": state["head"],
        "git_dirty": state["dirty"],
        "machine": ctx.machine,
        "out_dir": out_dir_state(ctx),
        "tag_title": ctx.config["release"]["title_line"],
        "tag_message_lines": eg.tag_message_lines(ctx.config, checked["values"]),
    }


def per_target_text(counts: dict) -> str:
    return ", ".join(f"{target} {count}" for target, count in sorted(counts.items()))


def check_lines(summary: dict) -> list[str]:
    models, rows = summary["models"], summary["rows"]
    counts = summary["package_counts"]
    lines = [
        f"git HEAD {summary['git_head']} dirty {summary['git_dirty']}",
        f"machine {summary['machine'] or 'not given'}",
        f"OK models run {models['run_id']}: finished, {models['units']} planned units done, "
        "plan hash matches the config",
        f"release files: {summary['release_files']['present']} present",
    ]
    for name in UNIT_GROUPS:
        lines.append(
            f"OK {name} units: {summary['units'][name]} "
            f"({per_target_text(summary['per_target'][name])}), "
            f"{summary['files_hashed'][name]} files match their done markers"
        )
    lines += [
        f"OK rows: headline test rows per target ({per_target_text(rows['headline_test_rows'])}); "
        f"{rows['headline_folds']} headline folds, {rows['inner_folds']} inner folds and "
        f"{rows['year_folds']} year folds "
        "equal to the split files restricted to the Full complete-case rows "
        f"({per_target_text(rows['complete_case_rows'])})",
        f"OK split files: {summary['splits']} match sha256sums.txt",
        f"OK complete-case files: {summary['complete_case']} match sha256sums.txt",
        "OK fold_scores.csv hashed; labels.csv equals config/out_of_time.yaml",
    ]
    oot = summary["out_of_time"]
    if oot is None:
        lines.append(
            f"out-of-time run: {eg.NOT_ON_THIS_MACHINE}; its two tag lines are skipped here"
        )
    else:
        lines.append(
            f"OK out-of-time run: {oot['run']['status']}, {oot['run']['sessions']} sessions, "
            f"mode final; hashed all {oot['files']} files listed in sha256sums.txt and the "
            f"ledger; parsed only these {len(oot['parsed'])} files: {', '.join(oot['parsed'])}; "
            "the manifest names the ledger"
        )
    state = summary["out_dir"]
    lines += [
        f"out dir {state['path']}: finished {state['finished'] or 'none'}, "
        f"partial {state['partial'] or 'none'}, "
        f"ledgers {len(state['ledgers'])}",
        f"units: e1 {counts['e1_folds']} folds and {counts['e1_year_folds']} year folds; "
        f"e2 {counts['e2_units']} units, {counts['e2_fits']} fits; "
        f"e4 {counts['e4_units']} units, {counts['e4_inner_folds']} inner folds, "
        f"{counts['e4_fits']} fits",
        f"digest {summary['digest']} over {summary['digest_lines']} lines",
        "tag message (values now):",
        f"  {summary['tag_title']}",
        *[f"  {line}" for line in summary["tag_message_lines"]],
        "check only: hashes and counts only; no prediction file or target value parsed, "
        "nothing written",
    ]
    return lines
