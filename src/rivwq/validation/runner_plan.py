from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import yaml

from rivwq.matching import table
from rivwq.validation import amendments as am
from rivwq.validation import budget
from rivwq.validation import features as ft
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, FLOOR, REFIT, REFIT_ONLY, Unit

REPO_ROOT = sp.REPO_ROOT
CONFIG_PATH = REPO_ROOT / "config" / "validation_runner.yaml"
MODELS_PATH = REPO_ROOT / "config" / "models.yaml"
BO_HEADLINE = "bo_headline"
BO_FROZEN = "bo_frozen"
REFIT_ONLY_PHASE = "refit_only"
LADDER_AND_REST = "ladder_and_rest"
FLOORS = "floors"
HEADLINE = "headline"
FROZEN = "frozen"
FCHL_RUN = "fchl"
UNIFORM = "uniform"
LOG_UNIFORM = "log_uniform"
ID_SEPARATOR = "__"
FROZEN_INNER_COLUMNS = {
    "leave_one_cv_group_out_over_all_groups": sp.CV_GROUP,
    "leave_one_year_out_over_all_years": sp.YEAR,
}
FCHL_SCHEME_COLUMNS = {"leave_one_station_out": sp.SITE, "leave_year_out": sp.YEAR}
SPLIT_SENSITIVITY_RULES = (
    "same_date_exclusion",
    "training_weights",
    "without_cv_groups",
    "without_stations",
    "with_stations",
    "groupings",
)
LADDER_RULE = "leakage_ladder"
DN_FLAG_RULE = "dn_flag_exclusion"
VARIANT_RULES = ("sensitivity_r0", "ablations", "added_feature_sensitivities")
LEAVE_YEAR_OUT = "leave_year_out"


class PlanError(RuntimeError):
    pass


@dataclass(frozen=True)
class Plan:
    units: list[Unit]
    records: dict
    learners: list[str]
    seeds: list[int]
    phases: list[str]
    targets: list[str]


def read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_runner_config(path: Path = CONFIG_PATH) -> dict:
    return read_yaml(path)


def load_inputs(repo_root: Path = REPO_ROOT, runner_path: Path = CONFIG_PATH) -> dict:
    settings = sp.load_config(repo_root / "config" / "validation.yaml")
    amendments = am.load_amendments(repo_root / "config" / "validation_amendments.yaml")
    models = read_yaml(repo_root / "config" / "models.yaml")
    sites = table.site_layers(read_yaml(repo_root / "config" / "sites.yaml"))
    names = am.named_values(models["validation_pointers"], repo_root)
    names.update(am.named_values(models["amendment_pointers"], repo_root))
    return {
        "settings": settings,
        "amendments": amendments,
        "models": models,
        "sites": sites,
        "names": names,
        "runner": load_runner_config(runner_path),
        "budget": budget.load_config(repo_root / "config" / "validation_budget.yaml"),
        "registry": ft.registry_by_name(ft.build_registry(settings, amendments)),
    }


def unit_id(kind: str, target: str, learner: str, feature_set: str, scenario: str, fold: str):
    return ID_SEPARATOR.join([kind, target, learner, feature_set, scenario, fold])


def learners(inputs: dict) -> list[str]:
    return [inputs["names"][name] for name in inputs["models"]["bo_runs"]["learners"]]


def bo_sets(inputs: dict) -> list[str]:
    return list(inputs["names"][inputs["models"]["bo_runs"]["feature_sets_pointer"]])


def seeds(inputs: dict) -> list[int]:
    return list(inputs["names"][inputs["models"]["optimization"]["refit"]["learner_seeds_pointer"]])


def trials(inputs: dict) -> int:
    return int(inputs["models"]["optimization"]["trials"])


def target_sites(inputs: dict, target: str) -> list[str]:
    layer = inputs["settings"]["scope"]["layer"]
    return sorted(
        site_no
        for site_no, info in inputs["sites"].items()
        if info["layer"] == layer and info["targets"].get(target)
    )


def headline_folds(inputs: dict, target: str) -> list[str]:
    sites = target_sites(inputs, target)
    groups = sorted({inputs["sites"][site_no][sp.CV_GROUP] for site_no in sites})
    expected = inputs["settings"]["targets"][target]["cv_groups"]
    if len(groups) != expected:
        raise PlanError(f"{target}: {len(groups)} cv_groups in sites.yaml, config says {expected}")
    return groups


def years(inputs: dict) -> list[str]:
    return [str(year) for year in sp.training_years(inputs["settings"])]


def fchl_folds(inputs: dict, target: str) -> dict[str, list[str]]:
    schemes = inputs["settings"]["splits"][target]["schemes"]
    unknown = sorted(set(schemes) - set(FCHL_SCHEME_COLUMNS))
    if unknown:
        raise PlanError(f"{target}: unknown schemes {unknown}")
    result = {}
    for scheme in schemes:
        if FCHL_SCHEME_COLUMNS[scheme] == sp.SITE:
            result[scheme] = sp.target_stations(inputs["sites"], inputs["settings"], target)
        else:
            result[scheme] = years(inputs)
    return result


def midpoint(space: dict) -> float:
    if space["distribution"] == UNIFORM:
        return (space["low"] + space["high"]) / 2
    if space["distribution"] == LOG_UNIFORM:
        return math.sqrt(space["low"] * space["high"])
    raise PlanError(f"unknown distribution {space['distribution']}")


def parameter_point(inputs: dict, learner: str) -> dict:
    space = inputs["models"]["search_spaces"][learner]
    if space is None:
        raise PlanError(f"{learner} has no registered search space")
    return {name: midpoint(entry) for name, entry in space.items()}


def size_of(inputs: dict, target: str, role: str) -> tuple[float, str]:
    proxy = inputs["runner"]["cost_proxy"]
    sizes = proxy["sizes"].get(target, {})
    if role in sizes:
        return float(sizes[role]["rows"]), sizes[role]["origin"]
    fallback = proxy["fallback_size"]
    if fallback not in sizes:
        raise PlanError(f"{target}: no size {role} and no fallback {fallback} in the cost proxy")
    return float(sizes[fallback]["rows"]), proxy["fallback_origin"]


def fit_seconds(inputs: dict, learner: str, rows: float, n_features: int) -> float:
    estimate = inputs["budget"][inputs["runner"]["cost_proxy"]["estimate_section"]]
    point = parameter_point(inputs, learner)
    return budget.single_fit_estimate(learner, point, int(round(rows)), n_features, estimate)


def feature_count(inputs: dict, name: str) -> int:
    if name not in inputs["registry"]:
        raise PlanError(f"feature set {name} is not in the registry")
    return len(inputs["registry"][name].features)


def model_unit(
    inputs: dict,
    kind: str,
    phase: str,
    target: str,
    learner: str,
    feature_set: str,
    scenario: str,
    fold: str,
    rule: str,
    hyperparameters_run: str,
    depends_on: str | None,
    inner_folds: int,
    size_role: str,
) -> Unit:
    rows, origin = size_of(inputs, target, size_role)
    n_features = feature_count(inputs, feature_set)
    fits = trials(inputs) * inner_folds if kind == BO else len(seeds(inputs))
    cost = fits * fit_seconds(inputs, learner, rows, n_features)
    return Unit(
        unit_id(kind, target, learner, feature_set, scenario, fold),
        kind,
        phase,
        target,
        learner,
        feature_set,
        scenario,
        fold,
        rule,
        hyperparameters_run,
        depends_on,
        inner_folds,
        fits,
        rows,
        size_role,
        origin,
        n_features,
        cost,
    )


def bo_with_refit(
    inputs: dict,
    target: str,
    learner: str,
    feature_set: str,
    scenario: str,
    fold: str,
    rule: str,
    inner_folds: int,
    inner_role: str,
    outer_role: str,
) -> list[Unit]:
    tuned = model_unit(
        inputs,
        BO,
        BO_HEADLINE,
        target,
        learner,
        feature_set,
        scenario,
        fold,
        rule,
        "own",
        None,
        inner_folds,
        inner_role,
    )
    refit = model_unit(
        inputs,
        REFIT,
        BO_HEADLINE,
        target,
        learner,
        feature_set,
        scenario,
        fold,
        REFIT,
        rule,
        tuned.unit_id,
        0,
        outer_role,
    )
    return [tuned, refit]


def headline_bo_units(inputs: dict, learner: str) -> list[Unit]:
    units = []
    for target in inputs["models"]["bo_runs"]["headline"]["targets"]:
        folds = headline_folds(inputs, target)
        for feature_set in bo_sets(inputs):
            for fold in folds:
                units += bo_with_refit(
                    inputs,
                    target,
                    learner,
                    feature_set,
                    HEADLINE,
                    fold,
                    BO_HEADLINE,
                    len(folds) - 1,
                    "inner",
                    "outer",
                )
    return units


def fchl_bo_units(inputs: dict, learner: str) -> list[Unit]:
    units = []
    for target in inputs["models"]["bo_runs"][FCHL_RUN]["targets"]:
        for scheme, folds in fchl_folds(inputs, target).items():
            for feature_set in bo_sets(inputs):
                for fold in folds:
                    units += bo_with_refit(
                        inputs,
                        target,
                        learner,
                        feature_set,
                        f"{target}_{scheme}",
                        fold,
                        "bo_fchl",
                        len(folds) - 1,
                        f"{scheme}_inner",
                        f"{scheme}_outer",
                    )
    return units


def frozen_inner_count(inputs: dict, target: str) -> int:
    rule = inputs["models"]["bo_runs"][FROZEN]["inner_folds"][target]
    if rule not in FROZEN_INNER_COLUMNS:
        raise PlanError(f"{target}: unknown frozen inner rule {rule}")
    if FROZEN_INNER_COLUMNS[rule] == sp.YEAR:
        return len(years(inputs))
    return len(headline_folds(inputs, target))


def frozen_bo_units(inputs: dict, learner: str) -> list[Unit]:
    fold = inputs["runner"]["frozen_bo_fold"]
    units = []
    for target in inputs["models"]["bo_runs"][FROZEN]["targets"]:
        for feature_set in bo_sets(inputs):
            units.append(
                model_unit(
                    inputs,
                    BO,
                    BO_FROZEN,
                    target,
                    learner,
                    feature_set,
                    FROZEN,
                    fold,
                    BO_FROZEN,
                    "own",
                    None,
                    frozen_inner_count(inputs, target),
                    "frozen_inner",
                )
            )
    return units


def headline_bo_id(target: str, learner: str, feature_set: str, fold: str) -> str:
    return unit_id(BO, target, learner, feature_set, HEADLINE, fold)


def frozen_bo_id(inputs: dict, target: str, learner: str, feature_set: str) -> str:
    return unit_id(BO, target, learner, feature_set, FROZEN, inputs["runner"]["frozen_bo_fold"])


def rule_targets(inputs: dict, rule: dict) -> list[str]:
    if "targets" in rule:
        return list(rule["targets"])
    return [
        target
        for target in inputs["models"]["bo_runs"]["headline"]["targets"]
        if target in sp.headline_targets(inputs["settings"])
    ]


def cv_group_of(inputs: dict, site_no: str) -> str:
    return inputs["sites"][site_no][sp.CV_GROUP]


def split_sensitivity_folds(inputs: dict, rule_name: str, target: str) -> list[tuple]:
    rules = inputs["settings"]["splits"]["sensitivities"]
    folds = headline_folds(inputs, target)
    sites = target_sites(inputs, target)
    if rule_name == "same_date_exclusion":
        return [("same_date_exclusion", fold, fold, "same_date_outer") for fold in folds]
    if rule_name == "training_weights":
        return [("training_weights", fold, fold, "outer") for fold in folds]
    if rule_name == "without_cv_groups":
        return [
            (f"without_cv_groups_{group}", fold, fold, "assumed")
            for group in rules["without_cv_groups"]
            for fold in folds
            if fold != str(group)
        ]
    if rule_name == "without_stations":
        result = []
        for station in rules["without_stations"]:
            kept = sorted({cv_group_of(inputs, site) for site in sites if site != str(station)})
            result += [(f"without_stations_{station}", fold, fold, "assumed") for fold in kept]
        return result
    if rule_name == "with_stations":
        result = []
        for station in rules["with_stations"]:
            added = cv_group_of(inputs, str(station))
            for fold in sorted(set(folds) | {added}):
                source = fold if fold in folds else None
                result.append((f"with_stations_{station}", fold, source, "assumed"))
        return result
    if rule_name == "groupings":
        result = []
        for grouping in rules["groupings"]:
            field = sp.GROUPING_FIELDS[grouping]
            labels = sorted({str(inputs["sites"][site][field]) for site in sites})
            for label in labels:
                parents = {
                    cv_group_of(inputs, site)
                    for site in sites
                    if str(inputs["sites"][site][field]) == label
                }
                if len(parents) != 1:
                    raise PlanError(f"{grouping} unit {label} spans cv_groups {sorted(parents)}")
                result.append((f"grouping_{grouping}", label, parents.pop(), "assumed"))
        return result
    raise PlanError(f"no handler for refit-only rule {rule_name}")


def refit_only_unit(
    inputs: dict,
    phase: str,
    rule_name: str,
    target: str,
    learner: str,
    feature_set: str,
    scenario: str,
    fold: str,
    depends_on: str,
    hyperparameters_run: str,
    size_role: str,
) -> Unit:
    return model_unit(
        inputs,
        REFIT_ONLY,
        phase,
        target,
        learner,
        feature_set,
        scenario,
        fold,
        rule_name,
        hyperparameters_run,
        depends_on,
        0,
        size_role,
    )


def split_sensitivity_units(inputs: dict, learner: str) -> list[Unit]:
    rules = inputs["models"]["refit_only"]["rules"]
    units = []
    for rule_name in SPLIT_SENSITIVITY_RULES:
        rule = rules[rule_name]
        for target in rule_targets(inputs, rule):
            for feature_set in bo_sets(inputs):
                for scenario, fold, source, role in split_sensitivity_folds(
                    inputs, rule_name, target
                ):
                    if source is None:
                        depends = frozen_bo_id(inputs, target, learner, feature_set)
                        run = rule["unit_outside_headline_uses"]
                    else:
                        depends = headline_bo_id(target, learner, feature_set, source)
                        run = rule["hyperparameters_run"]
                    units.append(
                        refit_only_unit(
                            inputs,
                            REFIT_ONLY_PHASE,
                            rule_name,
                            target,
                            learner,
                            feature_set,
                            scenario,
                            fold,
                            depends,
                            run,
                            role,
                        )
                    )
    return units


def ladder_folds(inputs: dict) -> list[tuple[str, str]]:
    ladder = inputs["settings"]["splits"][LADDER_RULE]
    result = []
    for scheme in ladder["schemes"]:
        name = f"{LADDER_RULE}_{scheme}"
        if scheme == LEAVE_YEAR_OUT:
            result += [(name, year) for year in years(inputs)]
            continue
        if scheme != f"random_{ladder['random_folds']}_fold":
            raise PlanError(f"unknown ladder scheme {scheme}")
        for seed in ladder["seeds"]:
            result += [
                (f"{name}_seed{seed}", f"fold_{number}") for number in range(ladder["random_folds"])
            ]
    return result


def ladder_units(inputs: dict, learner: str) -> list[Unit]:
    rule = inputs["models"]["refit_only"]["rules"][LADDER_RULE]
    units = []
    for target in rule_targets(inputs, rule):
        for feature_set in bo_sets(inputs):
            depends = frozen_bo_id(inputs, target, learner, feature_set)
            for scenario, fold in ladder_folds(inputs):
                units.append(
                    refit_only_unit(
                        inputs,
                        LADDER_AND_REST,
                        LADDER_RULE,
                        target,
                        learner,
                        feature_set,
                        scenario,
                        fold,
                        depends,
                        rule["hyperparameters_run"],
                        "assumed",
                    )
                )
    return units


def variant_sets(inputs: dict, rule_name: str) -> list[tuple[str, str]]:
    settings, amendments = inputs["settings"], inputs["amendments"]
    if rule_name == "sensitivity_r0":
        names = settings["features"]["sensitivity_r0"]["sets"]
        return [(ft.r0_name(settings, name), name) for name in names]
    if rule_name == "ablations":
        base = settings["features"]["ablations"]["base_set"]
        return [(item.name, base) for item in ft.ablation_sets(settings)]
    if rule_name == "added_feature_sensitivities":
        base = amendments["added_feature_sensitivities"]["base_set"]
        return [(item.name, base) for item in ft.added_feature_sets(settings, amendments)]
    raise PlanError(f"no handler for variant rule {rule_name}")


def variant_units(inputs: dict, learner: str) -> list[Unit]:
    rules = inputs["models"]["refit_only"]["rules"]
    units = []
    for rule_name in VARIANT_RULES:
        rule = rules[rule_name]
        for target in rule_targets(inputs, rule):
            for variant, base in variant_sets(inputs, rule_name):
                for fold in headline_folds(inputs, target):
                    units.append(
                        refit_only_unit(
                            inputs,
                            LADDER_AND_REST,
                            rule_name,
                            target,
                            learner,
                            variant,
                            rule_name,
                            fold,
                            headline_bo_id(target, learner, base, fold),
                            rule["hyperparameters_run"],
                            "assumed",
                        )
                    )
    return units


def floor_schemes(inputs: dict, target: str) -> dict[str, list[str]]:
    if target in inputs["models"]["bo_runs"]["headline"]["targets"]:
        return {HEADLINE: headline_folds(inputs, target)}
    if target in inputs["models"]["bo_runs"][FCHL_RUN]["targets"]:
        return {f"{target}_{scheme}": folds for scheme, folds in fchl_folds(inputs, target).items()}
    raise PlanError(f"{target} has no outer folds in the plan")


def floor_units(inputs: dict) -> list[Unit]:
    references = inputs["names"][inputs["models"]["floors"]["references_pointer"]]
    floors = inputs["runner"]["floors"]
    units = []
    for target in inputs["settings"]["targets"]:
        for reference in references:
            feature_set = floors["feature_sets"][reference]
            n_features = (
                0 if feature_set not in inputs["registry"] else feature_count(inputs, feature_set)
            )
            for scenario, folds in floor_schemes(inputs, target).items():
                for fold in folds:
                    units.append(
                        Unit(
                            unit_id(FLOOR, target, reference, feature_set, scenario, fold),
                            FLOOR,
                            FLOORS,
                            target,
                            reference,
                            feature_set,
                            scenario,
                            fold,
                            FLOOR,
                            "none",
                            None,
                            0,
                            1,
                            0.0,
                            "none",
                            floors["planned_cost_origin"],
                            n_features,
                            float(floors["planned_cost_seconds"]),
                        )
                    )
    return units


def dn_flag_record(inputs: dict) -> dict:
    rule = inputs["models"]["refit_only"]["rules"][DN_FLAG_RULE]
    targets = rule_targets(inputs, rule)
    folds = sum(len(headline_folds(inputs, target)) for target in targets)
    return {
        "rule": DN_FLAG_RULE,
        "status": "equal_to_headline",
        "may_equal_headline": bool(rule["may_equal_headline"]),
        "reason": "0 DN-flagged rows inside the Full common complete-case rows (report 07, D15)",
        "confirmed_by": "--check-data: dn_flag_rows_in_full_rows must be 0 for every target",
        "units_listed": 0,
        "units_if_flagged_rows_appear": folds * len(bo_sets(inputs)) * len(learners(inputs)),
        "targets": targets,
    }


def not_pre_registered(inputs: dict) -> list[str]:
    rules = inputs["models"]["refit_only"]["rules"]
    result = []
    for rule_name in (*SPLIT_SENSITIVITY_RULES, LADDER_RULE, *VARIANT_RULES):
        rule = rules[rule_name]
        if "targets" in rule:
            continue
        covered = rule_targets(inputs, rule)
        result += [
            f"{rule_name} for {target}"
            for target in inputs["settings"]["targets"]
            if target not in covered
        ]
    return result


def assumed_sizes(units: list[Unit]) -> list[dict]:
    assumed = [unit for unit in units if unit.size_origin == "assumed"]
    frame = pd.DataFrame([asdict(unit) for unit in assumed])
    if frame.empty:
        return []
    grouped = frame.groupby(["rule", "target", "scenario"], sort=True).agg(
        units=("unit_id", "size"), rows=("rows", "first")
    )
    return [
        {"rule": rule, "target": target, "scenario": scenario, "units": int(n), "rows": rows}
        for (rule, target, scenario), (n, rows) in grouped.iterrows()
    ]


def check_dependencies(units: list[Unit]) -> None:
    by_id = {unit.unit_id: unit for unit in units}
    if len(by_id) != len(units):
        raise PlanError("unit ids are not unique")
    for unit in units:
        if unit.kind in (REFIT, REFIT_ONLY):
            parent = by_id.get(unit.depends_on)
            if parent is None or parent.kind != BO:
                raise PlanError(f"{unit.unit_id} depends on {unit.depends_on}, not a BO unit")
            if parent.learner != unit.learner or parent.target != unit.target:
                raise PlanError(f"{unit.unit_id} depends on another learner or target")
        elif unit.depends_on is not None:
            raise PlanError(f"{unit.unit_id} must not depend on another unit")


def priority(unit: Unit, plan: Plan) -> tuple:
    learner_rank = (
        plan.learners.index(unit.learner) if unit.learner in plan.learners else len(plan.learners)
    )
    return (
        0 if unit.kind == REFIT else 1,
        learner_rank,
        plan.phases.index(unit.phase),
        plan.targets.index(unit.target),
        -unit.planned_cost,
        unit.unit_id,
    )


def ordered(units: list[Unit], plan: Plan) -> list[Unit]:
    return sorted(units, key=lambda unit: priority(unit, plan))


def build_plan(inputs: dict) -> Plan:
    runner = inputs["runner"]
    learner_names = learners(inputs)
    units = []
    for learner in learner_names:
        units += headline_bo_units(inputs, learner)
        units += fchl_bo_units(inputs, learner)
        units += frozen_bo_units(inputs, learner)
        units += split_sensitivity_units(inputs, learner)
        units += ladder_units(inputs, learner)
        units += variant_units(inputs, learner)
    units += floor_units(inputs)
    check_dependencies(units)
    records = {
        "dn_flag_exclusion": dn_flag_record(inputs),
        "not_pre_registered": not_pre_registered(inputs),
        "assumed_sizes": assumed_sizes(units),
        "floors": "run by the models job as floor units, last phase, no seeds",
        "frozen_bo": "hyperparameters only; no refit unit",
        "cost_proxy": {
            "source_report": runner["cost_proxy"]["source_report"],
            "estimate_file": runner["cost_proxy"]["estimate_file"],
            "parameter_point": {name: parameter_point(inputs, name) for name in learner_names},
        },
    }
    plan = Plan(
        units, records, learner_names, seeds(inputs), runner["phases"], runner["target_order"]
    )
    return Plan(ordered(units, plan), records, plan.learners, plan.seeds, plan.phases, plan.targets)


def select(plan: Plan, learner: str | None = None, target: str | None = None) -> list[Unit]:
    return [
        unit
        for unit in plan.units
        if (learner is None or unit.learner == learner)
        and (target is None or unit.target == target)
    ]


def plan_frame(units: list[Unit]) -> pd.DataFrame:
    frame = pd.DataFrame([asdict(unit) for unit in units])
    frame.insert(0, "priority", range(len(frame)))
    return frame


def count_frame(units: list[Unit]) -> pd.DataFrame:
    frame = plan_frame(units)
    grouped = frame.groupby(["target", "learner", "kind"], sort=False).agg(
        units=("unit_id", "size"),
        fits=("fits", "sum"),
        planned_cost_seconds=("planned_cost", "sum"),
        assumed_size_units=("size_origin", lambda origins: int((origins == "assumed").sum())),
    )
    return grouped.reset_index()


def plan_hash(units: list[Unit]) -> str:
    payload = [[u.unit_id, u.kind, u.depends_on, u.fits, u.inner_folds] for u in units]
    text = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_text(plan: Plan, units: list[Unit]) -> str:
    frame = plan_frame(units)
    counts = count_frame(units)
    phases = frame.groupby(["learner", "phase"], sort=False).agg(
        units=("unit_id", "size"), planned_cost_seconds=("planned_cost", "sum")
    )
    depends = frame[frame["kind"] == REFIT_ONLY].groupby(["hyperparameters_run"], sort=True).size()
    dn = plan.records["dn_flag_exclusion"]
    lines = [
        f"{len(units)} units, plan hash {plan_hash(units)[:12]}",
        "",
        counts.to_string(index=False),
        "",
        phases.reset_index().to_string(index=False),
        "",
        "refit-only units by hyperparameter source: "
        + ", ".join(f"{name} {count}" for name, count in depends.items()),
        f"{DN_FLAG_RULE}: {dn['status']} ({dn['reason']}); units listed {dn['units_listed']}",
        "not pre-registered: " + "; ".join(plan.records["not_pre_registered"]),
        f"floors: {plan.records['floors']}",
        "sizes labelled assumed (target headline outer median):",
    ]
    for entry in plan.records["assumed_sizes"]:
        lines.append(
            f"  assumed {entry['rows']:.1f} rows: {entry['rule']} {entry['target']} "
            f"{entry['scenario']} ({entry['units']} units)"
        )
    return "\n".join(lines)


def write_plan(plan: Plan, units: list[Unit], out_dir: Path, files: dict) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "plan": out_dir / files["plan"],
        "plan_counts": out_dir / files["plan_counts"],
        "plan_records": out_dir / files["plan_records"],
    }
    plan_frame(units).to_csv(paths["plan"], index=False)
    count_frame(units).to_csv(paths["plan_counts"], index=False)
    records = {**plan.records, "plan_hash": plan_hash(units), "units": len(units)}
    paths["plan_records"].write_text(json.dumps(records, indent=2), encoding="utf-8")
    return paths
