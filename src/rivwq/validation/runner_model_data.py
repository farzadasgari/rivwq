from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import features as ft
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import metrics
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_jobs as jobs
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, FLOOR, Unit

SYSTEM_INDEX = "system_index"
ID_COLUMNS = [sp.SITE, sp.DATE, SYSTEM_INDEX, sp.TARGET, sp.CV_GROUP]
NO_FEATURES = "none"
VALUES_READ: dict[str, pd.Series] = {}


class TargetValueError(jobs.StopRunError):
    pass


class FoldError(RuntimeError):
    pass


class RealTablesError(jobs.StopRunError):
    pass


@dataclass(frozen=True)
class FoldRows:
    name: str
    train: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class UnitData:
    features: pd.DataFrame
    values: pd.Series
    ids: pd.DataFrame
    folds: list[FoldRows]
    rows: np.ndarray
    scale: str
    split_files: list[str]


def real_table_paths(repo_root: Path) -> tuple[Path, Path]:
    settings = sp.load_config(repo_root / "config" / "validation.yaml")
    audit_settings = audit.load_config(repo_root / "config" / "gate_table_audit.yaml")
    modelling = sp.table_path(settings, audit_settings, repo_root)
    covariates = modelling.with_name(f"{settings['scope']['covariates_table']}.parquet")
    return modelling, covariates


def real_tables_reason(sources: rd.Sources, repo_root: Path) -> str | None:
    modelling, covariates = real_table_paths(repo_root)
    if sources.modelling_table.resolve() == modelling.resolve():
        return f"{sources.modelling_table} is the real 2018-2024 modelling table"
    if sources.covariates_table.resolve() == covariates.resolve():
        return f"{sources.covariates_table} is the real 2018-2024 covariates table"
    if sources.expected_sha256_prefix is not None:
        return "the sources carry the checksum of the real modelling table"
    audit_settings = audit.load_config(repo_root / "config" / "gate_table_audit.yaml")
    digest = primary_module.file_sha256(sources.modelling_table)
    if digest.startswith(audit_settings["expected_sha256_prefix"]):
        return f"{sources.modelling_table} has the checksum of the real modelling table"
    return None


def assert_not_real_tables(sources: rd.Sources, repo_root: Path) -> None:
    reason = real_tables_reason(sources, repo_root)
    if reason is not None:
        raise RealTablesError(f"test-only overrides are refused on the real tables: {reason}")


def guarded_reads(inputs: dict) -> guards.ReadGuard:
    runner = inputs["runner"]
    return guards.ReadGuard(
        runner["forbidden_inputs"], runner["target_value_columns"], allow_target_values=False
    )


def assert_finite_values(values: np.ndarray) -> None:
    missing = int(np.isnan(values).sum())
    infinite = int(np.isinf(values).sum())
    if missing or infinite:
        raise TargetValueError(
            f"{missing + infinite} of {len(values)} rows of the 2018-2024 table have no finite "
            f"target value ({missing} missing or not numeric, {infinite} infinite)"
        )


def read_target_values(sources: rd.Sources, inputs: dict, metadata: pd.DataFrame) -> pd.Series:
    cache_key = str(sources.modelling_table.resolve())
    if cache_key in VALUES_READ:
        return VALUES_READ[cache_key]
    runner = inputs["runner"]
    keys = list(inputs["settings"]["scope"]["join_keys"])
    value_columns = list(runner["target_value_columns"])
    if len(value_columns) != 1:
        raise TargetValueError(f"expected one target value column, config lists {value_columns}")
    with guards.ReadGuard(runner["forbidden_inputs"], value_columns, allow_target_values=True):
        frame = pd.read_parquet(sources.modelling_table, columns=[*keys, *value_columns])
    read_keys = frame[keys].reset_index(drop=True)
    if len(frame) != len(metadata) or not read_keys.equals(metadata[keys].reset_index(drop=True)):
        raise TargetValueError("the row keys of the value read differ from the metadata read")
    values = pd.to_numeric(frame[value_columns[0]], errors="coerce").to_numpy(dtype=float)
    assert_finite_values(values)
    series = pd.Series(values, index=metadata[sp.ROW_INDEX].to_numpy(), name=value_columns[0])
    VALUES_READ[cache_key] = series
    return series


def frozen_split_name(target: str, inputs: dict) -> str:
    settings = inputs["settings"]
    rule = inputs["models"]["bo_runs"][rp.FROZEN]["inner_folds"][target]
    column = rp.FROZEN_INNER_COLUMNS[rule]
    if column == sp.CV_GROUP:
        return rd.split_name(rp.HEADLINE, target, settings)
    if target in sp.station_targets(settings):
        return f"{target}_{rp.LEAVE_YEAR_OUT}__{target}.parquet"
    return f"{rp.LADDER_RULE}_{rp.LEAVE_YEAR_OUT}__{target}.parquet"


def fchl_scheme(unit: Unit) -> str | None:
    prefix = f"{unit.target}_"
    scheme = unit.scenario.removeprefix(prefix)
    if unit.scenario.startswith(prefix) and scheme in rp.FCHL_SCHEME_COLUMNS:
        return scheme
    return None


def split_names(unit: Unit, inputs: dict) -> list[str]:
    settings = inputs["settings"]
    if unit.kind == BO and unit.scenario == rp.FROZEN:
        return [frozen_split_name(unit.target, inputs)]
    if unit.kind == BO and fchl_scheme(unit) is None:
        return [rd.inner_name(unit.target, settings)]
    return [rd.split_name(unit.scenario, unit.target, settings)]


def row_ids(split: pd.DataFrame) -> np.ndarray:
    return split[sp.ROW_INDEX].to_numpy(dtype="int64")


def fold_rows(split: pd.DataFrame, name: str) -> FoldRows:
    rows = split[split["fold"].astype(str) == str(name)]
    if rows.empty:
        raise FoldError(f"fold {name} is not in the split file")
    train = np.sort(rows.loc[rows["role"] == sp.TRAIN, sp.ROW_INDEX].to_numpy(dtype="int64"))
    test = np.sort(rows.loc[rows["role"] == sp.TEST, sp.ROW_INDEX].to_numpy(dtype="int64"))
    return FoldRows(str(name), train, test)


def every_fold(split: pd.DataFrame) -> list[FoldRows]:
    names = sorted(split["fold"].astype(str).unique())
    return [fold_rows(split, name) for name in names]


def inner_from_file(split: pd.DataFrame, outer: str) -> list[FoldRows]:
    inside = split[split["outer_fold"].astype(str) == str(outer)]
    if inside.empty:
        raise FoldError(f"no inner fold for outer fold {outer}")
    return every_fold(inside)


def inner_derived(universe: pd.DataFrame, outer: FoldRows, column: str) -> list[FoldRows]:
    outer_fold = sp.Fold(outer.name, outer.train, outer.test)
    built = sp.inner_folds(universe, [outer_fold], column)
    return [FoldRows(fold.name, fold.train, fold.test) for fold in built]


def unit_folds(unit: Unit, splits: dict[str, pd.DataFrame], universe: pd.DataFrame) -> list:
    (name,) = splits
    split = splits[name]
    if unit.kind != BO:
        return [fold_rows(split, unit.fold)]
    if unit.scenario == rp.FROZEN:
        return every_fold(split)
    scheme = fchl_scheme(unit)
    if scheme is None:
        return inner_from_file(split, unit.fold)
    return inner_derived(universe, fold_rows(split, unit.fold), rp.FCHL_SCHEME_COLUMNS[scheme])


def restrict(folds: list[FoldRows], rows: np.ndarray) -> list[FoldRows]:
    return [
        FoldRows(fold.name, np.intersect1d(fold.train, rows), np.intersect1d(fold.test, rows))
        for fold in folds
    ]


def assert_folds(unit: Unit, folds: list[FoldRows]) -> None:
    if unit.kind == BO and len(folds) != unit.inner_folds:
        planned = unit.inner_folds
        raise FoldError(f"{unit.unit_id}: {len(folds)} inner folds, the plan has {planned}")
    for fold in folds:
        if len(fold.train) == 0 or len(fold.test) == 0:
            raise FoldError(
                f"{unit.unit_id}: fold {fold.name} has {len(fold.train)} training and "
                f"{len(fold.test)} test rows after the complete-case rows"
            )
        if len(np.intersect1d(fold.train, fold.test)):
            raise FoldError(f"{unit.unit_id}: fold {fold.name} shares rows between train and test")


def feature_names(unit: Unit, inputs: dict) -> list[str]:
    if unit.feature_set == NO_FEATURES:
        return []
    return list(inputs["registry"][unit.feature_set].features)


def rows_rule(unit: Unit, inputs: dict) -> str:
    if unit.kind == FLOOR:
        return inputs["runner"]["floors"]["rows_rule"]
    return inputs["registry"][unit.feature_set].rows_rule


def load_unit_data(unit: Unit, sources: rd.Sources, inputs: dict) -> UnitData:
    settings, amendments = inputs["settings"], inputs["amendments"]
    names = split_names(unit, inputs)
    with guarded_reads(inputs):
        splits = {name: ft.read_split(sources.splits_dir / name, settings) for name in names}
        split_rows = np.unique(np.concatenate([row_ids(split) for split in splits.values()]))
        tables = rd.load_tables(sources, inputs, extra_rows=split_rows)
    values = read_target_values(sources, inputs, tables["metadata"])
    universe = tables["universes"][unit.target]
    scope = np.union1d(universe[sp.ROW_INDEX].to_numpy(dtype="int64"), split_rows)
    rows = tables["joined"].loc[scope]
    wrong_target = int((rows[sp.TARGET] != unit.target).sum())
    if wrong_target:
        raise FoldError(f"{unit.unit_id}: {wrong_target} split rows belong to another target")
    features, _ = ft.feature_table(rows, settings, amendments, sources.band["column_patterns"])
    common = ft.common_rows(features, list(inputs["registry"].values()), settings)
    used = np.sort(common[rows_rule(unit, inputs)].to_numpy(dtype="int64"))
    folds = restrict(unit_folds(unit, splits, universe), used)
    assert_folds(unit, folds)
    scaled = metrics.to_model_scale(values.loc[used].to_numpy(), unit.target, settings)
    return UnitData(
        features.loc[used, feature_names(unit, inputs)],
        pd.Series(scaled, index=used),
        rows.loc[used, ID_COLUMNS],
        folds,
        used,
        settings["targets"][unit.target]["scale"],
        names,
    )
