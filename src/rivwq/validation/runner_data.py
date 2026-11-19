from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import amendments as am
from rivwq.validation import features as ft
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import Unit

SEED_SUFFIX = re.compile(r"^(?P<base>.+)_seed(?P<seed>\d+)$")
HEADLINE_FOLD_SCENARIOS = ("headline", "training_weights", *rp.VARIANT_RULES)
BYTES_PER_MIB = 1024.0 * 1024.0


class CheckDataError(RuntimeError):
    pass


@dataclass(frozen=True)
class Sources:
    modelling_table: Path
    covariates_table: Path
    tidy_dir: Path
    splits_dir: Path
    band: dict
    expected_sha256_prefix: str | None
    expected_rows: int | None


def real_sources(repo_root: Path, splits_dir: Path, inputs: dict) -> Sources:
    settings = inputs["settings"]
    audit_settings = audit.load_config(repo_root / "config" / "gate_table_audit.yaml")
    modelling = sp.table_path(settings, audit_settings, repo_root)
    band = am.band_source_settings(inputs["amendments"], repo_root)
    return Sources(
        modelling,
        ft.covariates_path(modelling, settings),
        repo_root / band["tidy_dir"],
        splits_dir,
        band,
        audit_settings["expected_sha256_prefix"],
        audit_settings["expected_overpass_rows"],
    )


def split_name(scenario: str, target: str, settings: dict) -> str | None:
    if scenario == rp.FROZEN:
        return None
    if scenario in HEADLINE_FOLD_SCENARIOS:
        return f"headline_{settings['splits']['headline']['scheme']}__{target}.parquet"
    if target in sp.station_targets(settings):
        return f"{scenario}__{target}.parquet"
    if scenario.startswith(f"{rp.LADDER_RULE}_"):
        match = SEED_SUFFIX.match(scenario)
        if match:
            return f"{match['base']}__{target}__seed{match['seed']}.parquet"
        return f"{scenario}__{target}.parquet"
    return f"sensitivity_{scenario}__{target}.parquet"


def inner_name(target: str, settings: dict) -> str:
    return f"inner_{settings['splits']['inner']['scheme']}__{target}.parquet"


def frame_bytes(frame: pd.DataFrame) -> int:
    return int(frame.memory_usage(deep=True).sum())


def load_tables(sources: Sources, inputs: dict, extra_rows: np.ndarray | None = None) -> dict:
    settings = inputs["settings"]
    for path in (sources.modelling_table, sources.covariates_table, sources.tidy_dir):
        guards.assert_input_allowed(path, inputs["runner"]["forbidden_inputs"])
    if sources.expected_sha256_prefix is not None:
        audit.verify_table(sources.modelling_table, sources.expected_sha256_prefix)
    metadata = sp.read_metadata(sources.modelling_table, settings)
    if sources.expected_rows is not None and len(metadata) != sources.expected_rows:
        raise CheckDataError(f"modelling table has {len(metadata)} rows")
    universes = ft.universe_rows(metadata, settings, inputs["sites"])
    covariates, _ = ft.read_covariates(sources.covariates_table, settings)
    scope_index = pd.concat(universes.values())[sp.ROW_INDEX].unique()
    if extra_rows is not None:
        scope_index = np.union1d(scope_index, extra_rows)
    scoped = metadata[metadata[sp.ROW_INDEX].isin(scope_index)]
    sites = sorted(scoped[sp.SITE].unique())
    paths = ft.tidy_paths(sources.tidy_dir, sites, sources.band, settings)
    scenes, _ = ft.read_scene_bands(paths, sources.band, settings)
    joined = ft.join_inputs(scoped, covariates, scenes, settings)
    return {
        "metadata": metadata,
        "universes": universes,
        "covariates": covariates,
        "scenes": scenes,
        "joined": joined,
    }


def target_summary(target: str, universe: pd.DataFrame, tables: dict, inputs: dict, patterns):
    settings, amendments = inputs["settings"], inputs["amendments"]
    registry = list(inputs["registry"].values())
    rows = tables["joined"].loc[universe[sp.ROW_INDEX].to_numpy()]
    features, _ = ft.feature_table(rows, settings, amendments, patterns)
    common = ft.common_rows(features, registry, settings)
    flag = ft.dn_flag(rows, settings, amendments, patterns)
    summary = {
        "rows": int(len(universe)),
        "stations": int(universe[sp.SITE].nunique()),
        "cv_groups": int(universe[sp.CV_GROUP].nunique()),
        "complete_case_rows": {rule: int(len(index)) for rule, index in common.items()},
        "rows_per_feature_set": {
            item.name: int(len(ft.rows_for_set(item, common))) for item in registry
        },
        "missing_per_feature": {name: int(n) for name, n in features.isna().sum().items()},
        "dn_flag_rows": int(flag.sum()),
        "dn_flag_rows_in_full_rows": int(flag.loc[common[ft.FULL_RULE]].sum()),
        "memory_bytes_features": frame_bytes(features),
    }
    return summary, common


def fold_rows(split: pd.DataFrame, common: dict[str, pd.Index]) -> pd.DataFrame:
    records = []
    for (outer, fold, role), part in split.groupby(
        ["outer_fold", "fold", "role"], sort=True, dropna=False
    ):
        entry = {"outer_fold": outer, "fold": str(fold), "role": role, "all": int(len(part))}
        for rule, index in common.items():
            entry[rule] = int(part[sp.ROW_INDEX].isin(index).sum())
        records.append(entry)
    return pd.DataFrame(records)


def wide_counts(rows: pd.DataFrame, rules: list[str]) -> list[dict]:
    result = []
    for fold, part in rows.groupby("fold", sort=True):
        entry = {"fold": fold}
        for _, row in part.iterrows():
            for rule in ["all", *rules]:
                entry[f"{row['role']}_rows_{rule}"] = int(row[rule])
        result.append(entry)
    return result


def scenario_folds(units: list[Unit]) -> dict[tuple[str, str], set[str]]:
    result: dict[tuple[str, str], set[str]] = {}
    for unit in units:
        result.setdefault((unit.target, unit.scenario), set()).add(unit.fold)
    return result


def check_folds(units: list[Unit], sources: Sources, inputs: dict, commons: dict) -> dict:
    settings = inputs["settings"]
    folds, mismatches, inner = [], [], []
    expected = scenario_folds(units)
    for (target, scenario), names in sorted(expected.items()):
        name = split_name(scenario, target, settings)
        if name is None:
            continue
        split = ft.read_split(sources.splits_dir / name, settings)
        rows = fold_rows(split, commons[target])
        found = set(rows.loc[rows["role"] == sp.TEST, "fold"])
        if found != names:
            mismatches.append(
                {
                    "target": target,
                    "scenario": scenario,
                    "file": name,
                    "plan_only": sorted(names - found),
                    "file_only": sorted(found - names),
                }
            )
        for entry in wide_counts(rows, list(commons[target])):
            folds.append({"target": target, "scenario": scenario, "file": name, **entry})
    bo_inner = {
        (unit.target, unit.fold): unit.inner_folds
        for unit in units
        if unit.kind == rp.BO and unit.scenario == rp.HEADLINE
    }
    for target in sorted({target for target, _ in bo_inner}):
        split = ft.read_split(sources.splits_dir / inner_name(target, settings), settings)
        counts = split[split["role"] == sp.TEST].groupby("outer_fold")["fold"].nunique()
        for outer, count in counts.items():
            planned = bo_inner.get((target, str(outer)))
            entry = {"target": target, "outer_fold": str(outer), "file": int(count)}
            entry["plan"] = planned
            inner.append(entry)
            if planned != int(count):
                mismatches.append({"target": target, "inner_outer_fold": str(outer), **entry})
    return {"folds": folds, "inner_folds": inner, "mismatches": mismatches}


def unit_counts(units: list[Unit]) -> list[dict]:
    frame = rp.count_frame(units)
    return frame[["target", "learner", "kind", "units"]].to_dict(orient="records")


def check_data(units: list[Unit], sources: Sources, inputs: dict) -> dict:
    runner = inputs["runner"]
    patterns = sources.band["column_patterns"]
    with guards.ReadGuard(
        runner["forbidden_inputs"], runner["target_value_columns"], allow_target_values=False
    ) as guard:
        tables = load_tables(sources, inputs)
        targets, commons = {}, {}
        for target, universe in tables["universes"].items():
            targets[target], commons[target] = target_summary(
                target, universe, tables, inputs, patterns
            )
        fold_check = check_folds(units, sources, inputs, commons)
    memory = {name: frame_bytes(frame) for name, frame in tables.items() if name != "universes"}
    memory["features"] = sum(entry["memory_bytes_features"] for entry in targets.values())
    flagged = {target: entry["dn_flag_rows_in_full_rows"] for target, entry in targets.items()}
    target_columns = set(runner["target_value_columns"])
    return {
        "targets": targets,
        "folds": fold_check["folds"],
        "inner_folds": fold_check["inner_folds"],
        "fold_mismatches": fold_check["mismatches"],
        "dn_flag_rows_in_full_rows": flagged,
        "dn_flag_equals_headline": not any(flagged.values()),
        "memory_bytes": memory,
        "memory_total_mib": round(sum(memory.values()) / BYTES_PER_MIB, 2),
        "reads": guard.reads,
        "target_value_columns_read": sorted(
            {column for read in guard.reads for column in read["columns"]} & target_columns
        ),
        "units": unit_counts(units),
    }


def assert_check_passed(result: dict) -> None:
    problems = []
    if result["fold_mismatches"]:
        problems.append(f"fold names or counts differ from the plan: {result['fold_mismatches']}")
    if not result["dn_flag_equals_headline"]:
        problems.append(
            f"DN-flagged rows inside the Full rows {result['dn_flag_rows_in_full_rows']}: "
            "the DN-flag sensitivity no longer equals the headline; stop and ask"
        )
    if problems:
        raise CheckDataError("; ".join(problems))


def summary_text(result: dict) -> str:
    lines = []
    for target, entry in result["targets"].items():
        cases = ", ".join(f"{rule} {n}" for rule, n in entry["complete_case_rows"].items())
        missing = {name: n for name, n in entry["missing_per_feature"].items() if n}
        lines.append(
            f"{target}: {entry['rows']} rows, {entry['stations']} stations, "
            f"{entry['cv_groups']} cv_groups, complete case {cases}"
        )
        lines.append(f"  missing values per feature (non-zero): {missing}")
        lines.append(
            f"  DN-flagged rows {entry['dn_flag_rows']}, inside Full rows "
            f"{entry['dn_flag_rows_in_full_rows']}"
        )
    folds = pd.DataFrame(result["folds"])
    if not folds.empty:
        per_file = folds.groupby(["target", "scenario"], sort=True).size()
        lines.append("folds per target and scenario:")
        lines += [f"  {target} {scenario}: {n}" for (target, scenario), n in per_file.items()]
    lines.append(f"inner fold checks: {len(result['inner_folds'])}")
    lines.append(f"fold mismatches: {len(result['fold_mismatches'])}")
    lines.append(f"memory of the loaded frames: {result['memory_total_mib']} MiB")
    lines.append(f"target value columns read: {result['target_value_columns_read']}")
    return "\n".join(lines)
