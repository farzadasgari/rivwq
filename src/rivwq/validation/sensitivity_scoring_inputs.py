from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import features as ft
from rivwq.validation import ladder_scoring_inputs as lsi
from rivwq.validation import metrics, scoring
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation import sensitivity_scoring as ss
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import FLOOR, Unit

ROW_INDEX = sp.ROW_INDEX
KEY = scoring.KEY


class SensitivityInputError(ValueError):
    pass


class RowLoader:
    def __init__(self, sources: rd.Sources, inputs: dict):
        self.sources = sources
        self.inputs = inputs
        self.raw: pd.Series | None = None
        self.sets: dict[tuple[str, str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
        self.read: list[Path] = []

    def raw_values(self) -> pd.Series:
        if self.raw is None:
            self.raw = sinp.target_values(self.sources, self.inputs)
        return self.raw

    def row_set(self, unit: Unit) -> tuple[pd.DataFrame, pd.DataFrame]:
        (name,) = md.split_names(unit, self.inputs)
        key = (name, unit.target, md.rows_rule(unit, self.inputs))
        if key not in self.sets:
            self.sets[key] = self.load(unit, name)
        return self.sets[key]

    def load(self, unit: Unit, name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        settings = self.inputs["settings"]
        data = md.load_unit_data(unit, self.sources, self.inputs)
        rows = data.ids.copy()
        rows[ss.OBSERVED] = data.values.loc[rows.index].to_numpy(dtype=float)
        rows[ss.OBSERVED_RAW] = self.raw_values().loc[rows.index].to_numpy(dtype=float)
        rescaled = metrics.to_model_scale(rows[ss.OBSERVED_RAW], unit.target, settings)
        if not np.array_equal(rescaled, rows[ss.OBSERVED].to_numpy()):
            raise SensitivityInputError(f"{unit.unit_id}: the loader's model-scale values differ")
        path = self.sources.splits_dir / name
        with md.guarded_reads(self.inputs):
            split = ft.read_split(path, settings)
        self.read.append(path)
        return rows, split

    def fold_rows(self, unit: Unit) -> pd.DataFrame:
        rows, split = self.row_set(unit)
        test = md.fold_rows(split, unit.fold).test
        chosen = rows.loc[np.intersect1d(test, rows.index.to_numpy())]
        return chosen.rename_axis(ROW_INDEX).reset_index()


def floor_problems(unit: Unit, predictions: pd.DataFrame, fold_rows: pd.DataFrame, summary, scale):
    problems = {
        **lsi.key_problems(predictions, fold_rows),
        "rows_with_a_seed": int(predictions[rm.SEED].notna().sum()),
        "duplicate_rows": int(predictions.duplicated(ROW_INDEX).sum()),
        "rows_of_another_target": int((predictions[sp.TARGET] != unit.target).sum()),
        "rows_of_another_fold": int((predictions[rm.FOLD].astype(str) != unit.fold).sum()),
        "rows_with_another_scale": int((predictions[rm.TARGET_SCALE] != scale).sum()),
        "non_finite_predictions": int((~np.isfinite(predictions[rm.PREDICTION])).sum()),
        "summary_test_rows_differ": int(summary.get("test_rows") != len(fold_rows)),
    }
    return {name: count for name, count in problems.items() if count}


def floor_piece(predictions: pd.DataFrame, fold_rows: pd.DataFrame) -> pd.Series:
    values = predictions.set_index(ROW_INDEX)[rm.PREDICTION]
    return values.reindex(fold_rows[ROW_INDEX].to_numpy())


def model_piece(predictions: pd.DataFrame, fold_rows: pd.DataFrame, seeds: list) -> pd.DataFrame:
    wide = lsi.by_seed(predictions, fold_rows, seeds)
    wide.index = fold_rows[ROW_INDEX].to_numpy()
    return wide


class Pieces:
    def __init__(self):
        self.folds: dict[str, pd.DataFrame] = {}
        self.models: dict[tuple[str, str], list] = {}
        self.floors: dict[str, list] = {}

    def add_fold(self, unit: Unit, fold_rows: pd.DataFrame) -> None:
        known = self.folds.get(unit.fold)
        if known is None:
            self.folds[unit.fold] = fold_rows
        elif not known[ROW_INDEX].equals(fold_rows[ROW_INDEX]):
            raise SensitivityInputError(f"{unit.unit_id}: fold rows differ between units")


def load_units(
    run_dir: Path,
    units: list[Unit],
    summaries: dict,
    loader: RowLoader,
    group_is_fold: bool,
    progress: scoring.Progress | None = None,
) -> tuple[Pieces, list[dict]]:
    inputs = loader.inputs
    settings = inputs["settings"]
    seeds = scoring.seeds(settings)
    pieces = Pieces()
    checks = []
    for unit in units:
        fold_rows = loader.fold_rows(unit)
        predictions = lsi.read_predictions(run_dir, unit, inputs)
        summary = summaries[unit.unit_id]
        scale = settings["targets"][unit.target]["scale"]
        if unit.kind == FLOOR:
            problems = floor_problems(unit, predictions, fold_rows, summary, scale)
            if not problems:
                pieces.floors.setdefault(unit.learner, []).append(
                    floor_piece(predictions, fold_rows)
                )
        else:
            context = {"seeds": seeds, "scale": scale, "group_is_fold": group_is_fold}
            problems = lsi.unit_problems(unit, predictions, fold_rows, summary, context)
            if not problems:
                key = (unit.learner, unit.feature_set)
                pieces.models.setdefault(key, []).append(model_piece(predictions, fold_rows, seeds))
        if problems:
            raise SensitivityInputError(f"{unit.unit_id}: {problems}")
        pieces.add_fold(unit, fold_rows)
        checks.append(
            {
                "unit_id": unit.unit_id,
                "expected_rows": len(fold_rows),
                "prediction_rows": len(predictions),
            }
        )
        if progress is not None:
            progress.step()
    return pieces, checks


def assembled_rows(pieces: Pieces, group_column: str) -> pd.DataFrame:
    parts = [rows.assign(**{ss.FOLD: name}) for name, rows in sorted(pieces.folds.items())]
    rows = pd.concat(parts, ignore_index=True)
    if rows[ROW_INDEX].duplicated().any():
        raise SensitivityInputError("a row is held out by more than one fold")
    rows = rows.sort_values(ROW_INDEX).reset_index(drop=True)
    if group_column != ss.GROUP:
        rows[group_column] = rows[ss.FOLD].astype(str)
    return rows


def aligned(parts: list, rows: pd.DataFrame, name: object):
    joined = pd.concat(parts)
    order = rows[ROW_INDEX].to_numpy()
    if not joined.index.is_unique or set(joined.index) != set(order):
        raise SensitivityInputError(
            f"{name}: rows are not held out exactly once "
            f"({len(joined)} prediction rows for {len(rows)} rows)"
        )
    result = joined.reindex(order)
    result.index = rows.index
    return result


def assemble(
    scenario: str,
    target: str,
    group_column: str,
    pieces: Pieces,
    frozen_groups: tuple[str, ...] = (),
) -> ss.ScenarioData:
    rows = assembled_rows(pieces, group_column)
    models = {key: aligned(parts, rows, key) for key, parts in pieces.models.items()}
    floors = {name: aligned(parts, rows, name) for name, parts in pieces.floors.items()}
    return ss.ScenarioData(scenario, target, rows, group_column, models, floors, frozen_groups)


def with_headline_models(
    data: ss.ScenarioData, headline: ss.ScenarioData, names: list[str]
) -> ss.ScenarioData:
    if not data.rows[ROW_INDEX].equals(headline.rows[ROW_INDEX]):
        raise SensitivityInputError(f"{data.scenario} {data.target}: rows differ from the headline")
    models = dict(data.models)
    for (learner, name), frame in headline.models.items():
        if name in names:
            models[(learner, name)] = frame
    return ss.ScenarioData(
        data.scenario,
        data.target,
        data.rows,
        data.group,
        models,
        data.floors,
        data.frozen_groups,
    )
