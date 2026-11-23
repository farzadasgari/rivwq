from __future__ import annotations

from collections import Counter
from pathlib import Path

from rivwq.matching import primary as primary_module
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import scoring_run
from rivwq.validation import sensitivity_scoring as ss
from rivwq.validation.runner_unit import BO, FLOOR, REFIT, REFIT_ONLY, Unit

SHOWN = lsg.SHOWN
SENSITIVITY = "sensitivity"
HEADLINE_REFIT = "headline_refit"
FROZEN_BO = "frozen_bo"
FCHL_REFIT = "fchl_refit"
FCHL_FLOOR = "fchl_floor"
GROUPS = (SENSITIVITY, HEADLINE_REFIT, FROZEN_BO, FCHL_REFIT, FCHL_FLOOR)
PREDICTION_GROUPS = (SENSITIVITY, HEADLINE_REFIT, FCHL_REFIT, FCHL_FLOOR)


class UnitCountError(guards.GuardError):
    pass


class RowCountError(guards.GuardError):
    pass


class DnFlagError(guards.GuardError):
    pass


class ModelsRunError(guards.GuardError):
    pass


def frozen_dependencies(units: list[Unit], config: dict) -> set[str]:
    frozen = config["frozen_bo"]
    return {
        unit.depends_on
        for unit in units
        if unit.hyperparameters_run == frozen["scenario"] and unit.depends_on is not None
    }


def unit_groups(models_units: list[Unit], config: dict) -> dict[str, list[Unit]]:
    scenarios = ss.plan_scenarios(config)
    fchl = ss.fchl_plan_scenarios(config)
    targets = set(config["targets"])
    headline = config["headline"]["plan_scenario"]
    sensitivity = [
        unit
        for unit in models_units
        if unit.kind == REFIT_ONLY and unit.scenario in scenarios and unit.target in targets
    ]
    needed = frozen_dependencies(sensitivity, config)
    return {
        SENSITIVITY: sensitivity,
        HEADLINE_REFIT: [
            unit
            for unit in models_units
            if unit.kind == REFIT and unit.scenario == headline and unit.target in targets
        ],
        FROZEN_BO: [
            unit
            for unit in models_units
            if unit.kind == BO
            and unit.scenario == config["frozen_bo"]["scenario"]
            and unit.fold == config["frozen_bo"]["fold"]
            and unit.unit_id in needed
        ],
        FCHL_REFIT: [unit for unit in models_units if unit.kind == REFIT and unit.scenario in fchl],
        FCHL_FLOOR: [unit for unit in models_units if unit.kind == FLOOR and unit.scenario in fchl],
    }


def scenario_unit_counts(units: list[Unit], config: dict) -> dict:
    scenarios = ss.plan_scenarios(config)
    found: dict = {}
    for unit in units:
        name = scenarios[unit.scenario]
        by_target = found.setdefault(name, {}).setdefault(unit.target, {})
        by_target[unit.learner] = by_target.get(unit.learner, 0) + 1
    return found


def count_problems(groups: dict, config: dict) -> list[str]:
    problems = []
    for name, expected in config["expected_units"].items():
        units = groups[name]
        if len(units) != expected["total"]:
            problems.append(f"{name}: {len(units)} units, config expects {expected['total']}")
        per_target = dict(Counter(unit.target for unit in units))
        if per_target != expected["per_target"]:
            problems.append(f"{name}: per target {per_target}, config {expected['per_target']}")
    found = scenario_unit_counts(groups[SENSITIVITY], config)
    for name, item in config["scenarios"].items():
        if found.get(name) != item["units"]:
            problems.append(f"{name}: units {found.get(name)}, config {item['units']}")
    for name, item in config["fchl"]["schemes"].items():
        for kind, group in (("refit", FCHL_REFIT), ("floor", FCHL_FLOOR)):
            count = sum(unit.scenario == item["plan_scenario"] for unit in groups[group])
            if count != config["fchl"]["units"][kind][name]:
                problems.append(f"fchl {name} {kind}: {count} units")
    return problems


def assert_unit_counts(groups: dict, config: dict) -> dict:
    problems = count_problems(groups, config)
    if problems:
        raise UnitCountError("; ".join(problems))
    return {name: len(units) for name, units in groups.items()}


def check_models_run(run_dir: Path, models_units: list[Unit], runner: dict, config: dict) -> dict:
    expected = config["inputs"]["models_run"]["units_total"]
    if len(models_units) != expected:
        raise ModelsRunError(f"the plan built now has {len(models_units)} units, not {expected}")
    status = lsg.check_models_run(run_dir, models_units, runner, config)
    lines = scoring_run.failure_lines(run_dir / runner["files"]["failures"])
    if lines:
        raise lsg.RunStatusError(f"{run_dir}: {lines} failure lines")
    return {**status, "units_total": expected, "units_failed": 0}


def per_set_totals(units: list[Unit], summaries: dict) -> Counter:
    totals: Counter = Counter()
    for unit in units:
        key = (unit.scenario, unit.target, unit.learner, unit.feature_set)
        totals[key] += int(summaries[unit.unit_id].get("test_rows") or 0)
    return totals


def sensitivity_total_problems(units: list[Unit], summaries: dict, config: dict) -> list[str]:
    scenarios = ss.plan_scenarios(config)
    problems = []
    for key, total in sorted(per_set_totals(units, summaries).items()):
        expected = config["scenarios"][scenarios[key[0]]]["test_rows_per_set"][key[1]]
        if total != expected:
            problems.append(f"{key}: test rows {total}, config expects {expected}")
    return problems


def headline_total_problems(units: list[Unit], summaries: dict, config: dict) -> list[str]:
    expected = config["headline"]["test_rows_per_set"]
    return [
        f"{key}: test rows {total}, config expects {expected[key[1]]}"
        for key, total in sorted(per_set_totals(units, summaries).items())
        if total != expected[key[1]]
    ]


def fchl_total_problems(groups: dict, summaries: dict, config: dict) -> list[str]:
    units = groups[FCHL_REFIT] + groups[FCHL_FLOOR]
    expected = config["fchl"]["test_rows_per_set"]
    return [
        f"{key}: test rows {total}, config expects {expected}"
        for key, total in sorted(per_set_totals(units, summaries).items())
        if total != expected
    ]


def paired_headline_problems(units: list[Unit], summaries: dict, config: dict) -> list[str]:
    scenarios = ss.plan_scenarios(config)
    headline: dict = {}
    for unit in units:
        if unit.scenario == config["headline"]["plan_scenario"]:
            headline[(unit.target, unit.fold)] = summaries[unit.unit_id].get("test_rows")
    problems = []
    for unit in units:
        name = scenarios.get(unit.scenario)
        if name is None or not config["scenarios"][name]["test_rows_equal_headline"]:
            continue
        expected = headline.get((unit.target, unit.fold))
        if summaries[unit.unit_id].get("test_rows") != expected:
            problems.append(f"{unit.unit_id}: test rows differ from the headline fold")
    return problems


def frozen_problems(units: list[Unit], summaries: dict, config: dict) -> list[str]:
    expected = config["frozen_bo"]["rows_used"]
    return [
        f"{unit.unit_id}: rows_used {summaries[unit.unit_id].get('rows_used')}"
        for unit in units
        if summaries[unit.unit_id].get("rows_used") != expected[unit.target]
    ]


def row_count_checks(groups: dict, summaries: dict, config: dict) -> dict:
    merged = {key: value for name in GROUPS for key, value in summaries[name].items()}
    refits = groups[SENSITIVITY] + groups[HEADLINE_REFIT] + groups[FCHL_REFIT]
    fchl = groups[FCHL_REFIT] + groups[FCHL_FLOOR]
    problems = (
        lsg.fold_rows_problems(groups[SENSITIVITY], merged, ("scenario", "target", "fold"))
        + lsg.fold_rows_problems(groups[HEADLINE_REFIT], merged, ("target", "fold"))
        + lsg.fold_rows_problems(fchl, merged, ("scenario", "fold"))
        + sensitivity_total_problems(groups[SENSITIVITY], merged, config)
        + headline_total_problems(groups[HEADLINE_REFIT], merged, config)
        + fchl_total_problems(groups, merged, config)
        + lsg.seed_problems(refits, merged, config)
        + paired_headline_problems(groups[SENSITIVITY] + groups[HEADLINE_REFIT], merged, config)
        + frozen_problems(groups[FROZEN_BO], merged, config)
    )
    if problems:
        raise RowCountError(f"{len(problems)} row count problems: {'; '.join(problems[:SHOWN])}")
    totals = per_set_totals(groups[SENSITIVITY], merged)
    scenarios = ss.plan_scenarios(config)
    per_scenario: dict = {}
    for (scenario, target, _, _), total in totals.items():
        entry = per_scenario.setdefault(scenarios[scenario], {})
        entry[target] = entry.get(target, 0) + total
    return {
        "sensitivity_test_rows_per_scenario": per_scenario,
        "set_totals_checked": len(totals),
        "headline_set_totals_checked": len(per_set_totals(groups[HEADLINE_REFIT], merged)),
        "fchl_set_totals_checked": len(per_set_totals(fchl, merged)),
        "frozen_bo_checked": len(groups[FROZEN_BO]),
    }


def hashed_files(run_dir: Path, runner: dict, lines: list[str]) -> list[Path]:
    paths = []
    for line in lines:
        unit_id, name, _ = line.split(" ")
        paths.append(engine.unit_directory(run_dir, runner, unit_id) / name)
    return paths


def hash_only_check(
    models_run_dir: Path, models_units: list[Unit], runner: dict, config: dict, repo_root: Path
) -> dict:
    models = check_models_run(models_run_dir, models_units, runner, config)
    groups = unit_groups(models_units, config)
    counts = assert_unit_counts(groups, config)
    lines, summaries = {}, {}
    for name in GROUPS:
        lines[name], summaries[name] = lsg.hash_units(
            models_run_dir, runner, groups[name], f"hashing {name} units"
        )
    rows = row_count_checks(groups, summaries, config)
    every_line = [line for name in GROUPS for line in lines[name]]
    git = primary_module.git_state(repo_root)
    return {
        "git_head": git["head"],
        "git_dirty": git["dirty"],
        "models": models,
        "units": counts,
        "per_target": {
            name: dict(Counter(unit.target for unit in groups[name])) for name in GROUPS
        },
        "per_scenario": scenario_unit_counts(groups[SENSITIVITY], config),
        "files_hashed": {name: len(lines[name]) for name in GROUPS},
        "rows": rows,
        "digest_files": len(every_line),
        "digest": lsg.digest(every_line),
        "hashed_paths": [str(path) for path in hashed_files(models_run_dir, runner, every_line)],
    }


def per_target_text(counts: dict) -> str:
    return lsg.per_target_text(counts)


def check_lines(summary: dict) -> list[str]:
    models = summary["models"]
    lines = [
        f"git HEAD {summary['git_head']} dirty {summary['git_dirty']}",
        f"OK models run {models['run_id']}: finished, {models['units']} of "
        f"{models['units_total']} units, 0 failed, plan hash matches the config",
    ]
    for name in GROUPS:
        lines.append(
            f"OK {name} units: {summary['units'][name]} "
            f"({per_target_text(summary['per_target'][name])}), "
            f"{summary['files_hashed'][name]} files match their done markers"
        )
    for name, by_target in summary["per_scenario"].items():
        text = ", ".join(
            f"{target} {sum(learners.values())}" for target, learners in sorted(by_target.items())
        )
        lines.append(f"OK scenario {name}: {text}")
    rows = summary["rows"]
    for name, by_target in sorted(rows["sensitivity_test_rows_per_scenario"].items()):
        lines.append(f"OK rows {name}: {per_target_text(by_target)} test rows over all units")
    lines += [
        f"OK rows: {rows['set_totals_checked']} sensitivity set sums, "
        f"{rows['headline_set_totals_checked']} headline set sums, "
        f"{rows['fchl_set_totals_checked']} fChl set sums, "
        f"{rows['frozen_bo_checked']} frozen BO rows_used",
        f"digest {summary['digest']} over {summary['digest_files']} files",
        "check only: hashes and counts only; no prediction content read, no score, no file written",
    ]
    return lines


def dn_flag_counts(sources: rd.Sources, inputs: dict, config: dict) -> dict[str, int]:
    runner = inputs["runner"]
    patterns = sources.band["column_patterns"]
    counts = {}
    with guards.ReadGuard(
        runner["forbidden_inputs"], runner["target_value_columns"], allow_target_values=False
    ):
        tables = rd.load_tables(sources, inputs)
        for target in config["targets"]:
            universe = tables["universes"][target]
            summary, _ = rd.target_summary(target, universe, tables, inputs, patterns)
            counts[target] = int(summary["dn_flag_rows_in_full_rows"])
    return counts


def check_dn_flag(sources: rd.Sources, inputs: dict, config: dict) -> dict:
    counts = dn_flag_counts(sources, inputs, config)
    limit = config["dn_flag_exclusion"]["refuse_when_flagged_full_rows_above"]
    flagged = {target: count for target, count in counts.items() if count > limit}
    if flagged:
        raise DnFlagError(
            f"DN-flagged rows inside the Full common rows {flagged}: the dn_flag_exclusion "
            "scenario no longer equals the headline and has no units; the run stops"
        )
    return {
        "flagged_full_rows": counts,
        "equals_headline": True,
        "counted_from": config["dn_flag_exclusion"]["counted_from"],
    }


def plan_text_lines(groups: dict, config: dict) -> list[str]:
    lines = []
    for name in GROUPS:
        lines.append(
            f"{name}: {len(groups[name])} units "
            f"({per_target_text(dict(Counter(unit.target for unit in groups[name])))})"
        )
    for name, by_target in scenario_unit_counts(groups[SENSITIVITY], config).items():
        text = ", ".join(
            f"{target} {learner} {count}"
            for target, learners in sorted(by_target.items())
            for learner, count in sorted(learners.items())
        )
        lines.append(f"  {name}: {text}")
    lines.append(
        f"dn_flag_exclusion: {config['dn_flag_exclusion']['units']} units "
        "(equal to the headline while no Full row is flagged; checked by the real run)"
    )
    return lines
