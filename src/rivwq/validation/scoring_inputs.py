from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import metrics, scoring
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import FLOOR, REFIT, Unit

KEY = scoring.KEY
GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
OBSERVED_RAW = scoring.OBSERVED_RAW
ROW_INDEX = sp.ROW_INDEX


class ScoringInputError(ValueError):
    pass


def scored_units(units: list[Unit], settings: dict) -> list[Unit]:
    targets = sp.headline_targets(settings)
    return [
        unit
        for unit in units
        if unit.scenario == rp.HEADLINE and unit.kind in (REFIT, FLOOR) and unit.target in targets
    ]


def units_by_fold(units: list[Unit]) -> dict[tuple[str, str], list[Unit]]:
    result: dict[tuple[str, str], list[Unit]] = {}
    for unit in units:
        result.setdefault((unit.target, unit.fold), []).append(unit)
    return result


def expected_rows_unit(units: list[Unit], settings: dict) -> Unit:
    name = scoring.floor_names(settings)[0]
    matches = [unit for unit in units if unit.kind == FLOOR and unit.learner == name]
    if len(matches) != 1:
        raise ScoringInputError(f"expected one {name} floor unit in the fold, found {len(matches)}")
    return matches[0]


def target_values(sources: rd.Sources, inputs: dict) -> pd.Series:
    with md.guarded_reads(inputs):
        metadata = sp.read_metadata(sources.modelling_table, inputs["settings"])
    return md.read_target_values(sources, inputs, metadata)


def expected_rows(unit: Unit, sources: rd.Sources, inputs: dict, raw: pd.Series) -> pd.DataFrame:
    data = md.load_unit_data(unit, sources, inputs)
    (fold,) = data.folds
    rows = data.ids.loc[fold.test].copy()
    rows[OBSERVED] = data.values.loc[fold.test].to_numpy(dtype=float)
    rows[OBSERVED_RAW] = raw.loc[fold.test].to_numpy(dtype=float)
    rescaled = metrics.to_model_scale(rows[OBSERVED_RAW], unit.target, inputs["settings"])
    if not np.array_equal(rescaled, rows[OBSERVED].to_numpy()):
        raise ScoringInputError(f"{unit.unit_id}: the loader's model-scale values differ")
    rows.index.name = ROW_INDEX
    return rows.reset_index()


def predictions_path(run_dir: Path, unit: Unit, runner: dict) -> Path:
    unit_dir = engine.unit_directory(run_dir, runner, unit.unit_id)
    return unit_dir / runner["models_job"]["predictions_file"]


def read_predictions(run_dir: Path, unit: Unit, inputs: dict) -> pd.DataFrame:
    with md.guarded_reads(inputs):
        return pd.read_parquet(
            predictions_path(run_dir, unit, inputs["runner"]), columns=rm.PREDICTION_COLUMNS
        )


def seed_tuple(values: pd.Series) -> tuple[int, ...]:
    return tuple(sorted(int(value) for value in values.dropna()))


def key_index(frame: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(frame[KEY])


def seed_problems(unit: Unit, predictions: pd.DataFrame, seeds: list[int]) -> dict:
    if unit.kind == FLOOR:
        return {
            "rows_with_a_seed": int(predictions[rm.SEED].notna().sum()),
            "duplicate_keys": int(predictions.duplicated(KEY).sum()),
        }
    seed_sets = predictions.groupby(KEY, sort=False)[rm.SEED].agg(seed_tuple)
    return {
        "keys_with_wrong_seeds": int((seed_sets != tuple(seeds)).sum()),
        "duplicate_key_seed_rows": int(predictions.duplicated([*KEY, rm.SEED]).sum()),
    }


def row_index_mismatches(predictions: pd.DataFrame, expected: pd.DataFrame) -> int:
    merged = predictions[[*KEY, ROW_INDEX]].merge(
        expected[[*KEY, ROW_INDEX]], on=KEY, suffixes=("", "_expected")
    )
    return int((merged[ROW_INDEX] != merged[f"{ROW_INDEX}_expected"]).sum())


def check_unit_rows(
    unit: Unit,
    predictions: pd.DataFrame,
    expected: pd.DataFrame,
    seeds: list[int],
    summary: dict,
    scale: str,
) -> dict:
    expected_keys = key_index(expected)
    found_keys = key_index(predictions)
    problems = {
        "missing_keys": int((~expected_keys.isin(found_keys)).sum()),
        "extra_rows": int((~found_keys.isin(expected_keys)).sum()),
        **seed_problems(unit, predictions, seeds),
        "row_index_mismatches": row_index_mismatches(predictions, expected),
        "rows_of_another_target": int((predictions[sp.TARGET] != unit.target).sum()),
        "rows_of_another_group": int((predictions[GROUP].astype(str) != unit.fold).sum()),
        "rows_of_another_fold": int((predictions[rm.FOLD].astype(str) != unit.fold).sum()),
        "rows_with_another_scale": int((predictions[rm.TARGET_SCALE] != scale).sum()),
        "non_finite_predictions": int((~np.isfinite(predictions[rm.PREDICTION])).sum()),
        "summary_test_rows_differ": int(summary.get("test_rows") != len(expected)),
    }
    found = {name: count for name, count in problems.items() if count}
    if found:
        raise ScoringInputError(f"{unit.unit_id}: {found}")
    return {
        "unit_id": unit.unit_id,
        "expected_rows": len(expected),
        "prediction_rows": len(predictions),
    }


def by_seed(predictions: pd.DataFrame, expected: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    wide = predictions.pivot(index=KEY, columns=rm.SEED, values=rm.PREDICTION)
    wide.columns = [int(seed) for seed in wide.columns]
    wide = wide.reindex(key_index(expected))[seeds]
    wide.index = expected.index
    return wide


def floor_prediction(predictions: pd.DataFrame, expected: pd.DataFrame) -> pd.Series:
    single = predictions.set_index(KEY)[rm.PREDICTION].reindex(key_index(expected))
    single.index = expected.index
    return single


def fold_pieces(
    units: list[Unit], expected: pd.DataFrame, frames: dict, seeds: list[int]
) -> tuple[dict, dict]:
    models, floors = {}, {}
    for unit in units:
        if unit.kind == REFIT:
            models[(unit.learner, unit.feature_set)] = by_seed(
                frames[unit.unit_id], expected, seeds
            )
        else:
            floors[unit.learner] = floor_prediction(frames[unit.unit_id], expected)
    return models, floors


def assemble(
    target: str, folds: list[tuple[pd.DataFrame, dict, dict]]
) -> scoring.TargetPredictions:
    rows = pd.concat([expected for expected, _, _ in folds], ignore_index=True)
    model_names = folds[0][1].keys()
    floor_names = folds[0][2].keys()
    models = {
        name: pd.concat([pieces[name] for _, pieces, _ in folds], ignore_index=True)
        for name in model_names
    }
    floors = {
        name: pd.concat([pieces[name] for _, _, pieces in folds], ignore_index=True)
        for name in floor_names
    }
    return scoring.TargetPredictions(target, rows, models, floors)


def load_targets(
    run_dir: Path, units: list[Unit], summaries: dict, sources: rd.Sources, inputs: dict
) -> tuple[list[scoring.TargetPredictions], list[dict]]:
    settings = inputs["settings"]
    seeds = scoring.seeds(settings)
    raw = target_values(sources, inputs)
    folds_by_target: dict[str, list] = {}
    checks = []
    folds = sorted(units_by_fold(units).items())
    with scoring.Progress("loading folds", len(folds)) as progress:
        for (target, _), fold_units in folds:
            scale = settings["targets"][target]["scale"]
            floor = expected_rows_unit(fold_units, settings)
            expected = expected_rows(floor, sources, inputs, raw)
            frames = {}
            for unit in fold_units:
                predictions = read_predictions(run_dir, unit, inputs)
                summary = summaries[unit.unit_id]
                checks.append(check_unit_rows(unit, predictions, expected, seeds, summary, scale))
                frames[unit.unit_id] = predictions
            models, floors = fold_pieces(fold_units, expected, frames, seeds)
            folds_by_target.setdefault(target, []).append((expected, models, floors))
            progress.step()
    datas = [assemble(target, folds) for target, folds in folds_by_target.items()]
    return datas, checks
