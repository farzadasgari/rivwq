from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import features as ft
from rivwq.validation import ladder_scoring as ls
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import Unit

KEY = scoring.KEY
ROW_INDEX = sp.ROW_INDEX
SHOWN = 5


class LadderInputError(ValueError):
    pass


def expected_rows(
    headline_units: list[Unit], sources: rd.Sources, inputs: dict, config: dict
) -> dict[str, pd.DataFrame]:
    settings = inputs["settings"]
    raw = sinp.target_values(sources, inputs)
    folds = sorted(sinp.units_by_fold(headline_units).items())
    parts: dict[str, list] = {}
    with scoring.Progress("expected rows", len(folds)) as progress:
        for (target, _), fold_units in folds:
            floor = sinp.expected_rows_unit(fold_units, settings)
            parts.setdefault(target, []).append(sinp.expected_rows(floor, sources, inputs, raw))
            progress.step()
    result = {}
    for target in config["targets"]:
        rows = pd.concat(parts[target], ignore_index=True)
        problems = []
        if rows.duplicated(KEY).any() or rows[ROW_INDEX].duplicated().any():
            problems.append("repeated keys")
        if len(rows) != config["expected_test_rows"][target]:
            problems.append(
                f"{len(rows)} rows, config expects {config['expected_test_rows'][target]}"
            )
        if problems:
            raise LadderInputError(f"{target}: expected rows: {'; '.join(problems)}")
        result[target] = rows
    return result


def split_scenario(unit: Unit, config: dict) -> str:
    scheme, _ = ls.scenario_map(config)[unit.scenario]
    if config["schemes"][scheme]["run"] == "rung":
        return rp.HEADLINE
    return unit.scenario


class SplitRows:
    def __init__(self, sources: rd.Sources, inputs: dict):
        self.sources = sources
        self.inputs = inputs
        self.splits: dict[tuple[str, str], pd.DataFrame] = {}
        self.read: list[Path] = []

    def split(self, scenario: str, target: str) -> pd.DataFrame:
        key = (scenario, target)
        if key not in self.splits:
            settings = self.inputs["settings"]
            path = self.sources.splits_dir / rd.split_name(scenario, target, settings)
            with md.guarded_reads(self.inputs):
                self.splits[key] = ft.read_split(path, settings)
            self.read.append(path)
        return self.splits[key]

    def test_rows(self, scenario: str, target: str, fold: str) -> np.ndarray:
        return md.fold_rows(self.split(scenario, target), fold).test


def read_predictions(run_dir: Path, unit: Unit, inputs: dict) -> pd.DataFrame:
    path = sinp.predictions_path(run_dir, unit, inputs["runner"])
    with md.guarded_reads(inputs):
        return pd.read_parquet(path, columns=rm.PREDICTION_COLUMNS)


def differing(left: pd.Series, right: pd.Series) -> np.ndarray:
    return left.astype(str).to_numpy() != right.astype(str).to_numpy()


def key_problems(predictions: pd.DataFrame, fold_rows: pd.DataFrame) -> dict:
    expected = fold_rows.set_index(ROW_INDEX)
    inside = predictions[ROW_INDEX].isin(expected.index)
    matched = predictions[inside]
    reference = expected.loc[matched[ROW_INDEX].to_numpy()]
    key_differs = np.zeros(len(matched), dtype=bool)
    for column in KEY:
        key_differs |= differing(matched[column], reference[column])
    return {
        "extra_rows": int((~inside).sum()),
        "missing_keys": int((~expected.index.isin(predictions[ROW_INDEX])).sum()),
        "key_and_row_index_mismatches": int(key_differs.sum()),
        "group_mismatches": int(differing(matched[ls.GROUP], reference[ls.GROUP]).sum()),
    }


def seed_problems(predictions: pd.DataFrame, seeds: list[int]) -> dict:
    frame = predictions[[ROW_INDEX, rm.SEED]].assign(unknown=~predictions[rm.SEED].isin(seeds))
    grouped = frame.groupby(ROW_INDEX, sort=False)
    wrong = (
        (grouped[rm.SEED].size() != len(seeds))
        | (grouped[rm.SEED].nunique() != len(seeds))
        | (grouped["unknown"].sum() > 0)
    )
    return {
        "rows_with_wrong_seeds": int(wrong.sum()),
        "duplicate_row_seed_rows": int(predictions.duplicated([ROW_INDEX, rm.SEED]).sum()),
    }


def unit_problems(
    unit: Unit,
    predictions: pd.DataFrame,
    fold_rows: pd.DataFrame,
    summary: dict,
    context: dict,
) -> dict:
    problems = {
        **key_problems(predictions, fold_rows),
        **seed_problems(predictions, context["seeds"]),
        "rows_of_another_target": int((predictions[sp.TARGET] != unit.target).sum()),
        "rows_of_another_fold": int((predictions[rm.FOLD].astype(str) != unit.fold).sum()),
        "rows_with_another_scale": int((predictions[rm.TARGET_SCALE] != context["scale"]).sum()),
        "non_finite_predictions": int((~np.isfinite(predictions[rm.PREDICTION])).sum()),
        "summary_test_rows_differ": int(summary.get("test_rows") != len(fold_rows)),
        "summary_seeds_differ": int(summary.get("seeds") != context["seeds"]),
    }
    if context["group_is_fold"]:
        problems["rows_of_another_group"] = int(
            (predictions[ls.GROUP].astype(str) != unit.fold).sum()
        )
    return {name: count for name, count in problems.items() if count}


def by_seed(predictions: pd.DataFrame, fold_rows: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    wide = predictions.pivot(index=ROW_INDEX, columns=rm.SEED, values=rm.PREDICTION)
    wide.columns = [int(seed) for seed in wide.columns]
    wide = wide.reindex(fold_rows[ROW_INDEX].to_numpy())[seeds]
    wide.index = fold_rows.index
    return wide


def fold_frame(rows: pd.DataFrame, test_rows: np.ndarray) -> pd.DataFrame:
    return rows[rows[ROW_INDEX].isin(test_rows)]


def load_scheme_units(
    run_dir: Path,
    units: list[Unit],
    summaries: dict,
    rows_by_target: dict,
    split_rows: SplitRows,
    inputs: dict,
    config: dict,
    pieces: dict,
) -> list[dict]:
    settings = inputs["settings"]
    seeds = scoring.seeds(settings)
    scenarios = ls.scenario_map(config)
    checks = []
    with scoring.Progress(f"loading {run_dir.name} units", len(units)) as progress:
        for unit in units:
            scheme, split_seed = scenarios[unit.scenario]
            rows = rows_by_target[unit.target]
            test_rows = split_rows.test_rows(split_scenario(unit, config), unit.target, unit.fold)
            fold_rows = fold_frame(rows, test_rows)
            predictions = read_predictions(run_dir, unit, inputs)
            context = {
                "seeds": seeds,
                "scale": settings["targets"][unit.target]["scale"],
                "group_is_fold": config["schemes"][scheme]["group_column"] == ls.GROUP
                and scheme in ("headline", "rung"),
            }
            problems = unit_problems(unit, predictions, fold_rows, summaries[unit.unit_id], context)
            if problems:
                raise LadderInputError(f"{unit.unit_id}: {problems}")
            wide = by_seed(predictions, fold_rows, seeds)
            key = (unit.target, (scheme, split_seed), (unit.learner, unit.feature_set))
            pieces.setdefault(key, []).append((wide, pd.Series(unit.fold, index=fold_rows.index)))
            checks.append(
                {
                    "unit_id": unit.unit_id,
                    "expected_rows": len(fold_rows),
                    "prediction_rows": len(predictions),
                }
            )
            progress.step()
    return checks


def assemble_target(target: str, rows: pd.DataFrame, pieces: dict, config: dict) -> ls.LadderTarget:
    schemes = {}
    for scheme_key in ls.all_scheme_keys(config):
        models, folds = {}, None
        for learner in config["learners"]:
            for name in ls.all_sets(config):
                parts = pieces.get((target, scheme_key, (learner, name)), [])
                if not parts:
                    raise LadderInputError(f"{target} {scheme_key} {learner} {name}: no units")
                wide = pd.concat([part for part, _ in parts])
                labels = pd.concat([label for _, label in parts])
                if not wide.index.is_unique or set(wide.index) != set(rows.index):
                    raise LadderInputError(
                        f"{target} {scheme_key} {learner} {name}: rows are not held out exactly "
                        f"once ({len(wide)} prediction rows for {len(rows)} rows)"
                    )
                models[(learner, name)] = wide.reindex(rows.index)
                labels = labels.reindex(rows.index)
                if folds is not None and not folds.equals(labels):
                    raise LadderInputError(f"{target} {scheme_key}: folds differ between units")
                folds = labels
        schemes[scheme_key] = ls.SchemePredictions(scheme_key[0], scheme_key[1], models, folds)
    return ls.LadderTarget(target, rows, schemes)


def best_objectives(
    run_dir: Path, units: list[Unit], inputs: dict, config: dict
) -> dict[tuple[str, str, str], dict]:
    runner = inputs["runner"]
    name = runner["files"]["bo_best_hyperparameters"]
    key = config["consistency"]["source_key"]
    result = {}
    for unit in units:
        if unit.target not in config["targets"]:
            continue
        path = engine.unit_directory(run_dir, runner, unit.unit_id) / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = payload.get(key)
        if not isinstance(value, int | float):
            raise LadderInputError(f"{unit.unit_id}: {name} holds no numeric {key}")
        result[(unit.target, unit.learner, unit.feature_set)] = {
            "unit_id": unit.unit_id,
            "best_objective": float(value),
        }
    return result
