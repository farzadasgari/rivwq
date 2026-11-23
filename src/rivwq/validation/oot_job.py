from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_learners as rl
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_jobs import JobRequest, JobResult, StopRunError
from rivwq.validation.runner_unit import FLOOR, REFIT_ONLY, Unit

OOT_JOB = "out_of_time"
PHASE = "out_of_time"
RULE = "out_of_time"
NO_FEATURES = md.NO_FEATURES
FINAL = "final"
REHEARSAL = "rehearsal"
RUN_MODE = "run_mode"
ID_SEPARATOR = rp.ID_SEPARATOR


class OotUnitError(StopRunError):
    pass


def unit_id(target: str, learner: str, feature_set: str) -> str:
    return ID_SEPARATOR.join([PHASE, target, learner, feature_set])


def data_set(feature_set: str) -> str:
    return "Full" if feature_set == NO_FEATURES else feature_set


def frozen_by_key(inputs: dict, config: dict) -> dict[tuple[str, str, str], Unit]:
    result = {}
    for learner in config["learners"]:
        for unit in rp.frozen_bo_units(inputs, learner):
            result[(unit.target, learner, unit.feature_set)] = unit
    return result


def plan_units(inputs: dict, config: dict) -> tuple[list[Unit], dict[str, Unit], dict[str, str]]:
    frozen = frozen_by_key(inputs, config)
    primary = config["tag_learner"]
    units, data_units, sources = [], {}, {}
    seeds = len(config["learner_seeds"])
    scenario, fold = config["units"]["scenario"], config["units"]["fold"]
    for target in config["targets"]:
        rows = float(config["frozen_bo"]["rows_used"][target])
        for learner in config["learners"]:
            for feature_set in config["feature_sets"]:
                source = frozen[(target, learner, feature_set)]
                identifier = unit_id(target, learner, feature_set)
                units.append(
                    Unit(
                        identifier,
                        REFIT_ONLY,
                        PHASE,
                        target,
                        learner,
                        feature_set,
                        scenario,
                        fold,
                        RULE,
                        rp.FROZEN,
                        None,
                        0,
                        seeds,
                        rows,
                        "train",
                        "config",
                        source.n_features,
                        float(seeds),
                    )
                )
                data_units[identifier] = source
                sources[identifier] = source.unit_id
        for reference, feature_set in config["floors"].items():
            identifier = unit_id(target, reference, feature_set)
            source = frozen[(target, primary, data_set(feature_set))]
            units.append(
                Unit(
                    identifier,
                    FLOOR,
                    PHASE,
                    target,
                    reference,
                    feature_set,
                    scenario,
                    fold,
                    RULE,
                    rp.FROZEN,
                    None,
                    0,
                    1,
                    rows,
                    "train",
                    "config",
                    0 if feature_set == NO_FEATURES else source.n_features,
                    1.0,
                )
            )
            data_units[identifier] = source
    return units, data_units, sources


def feature_names(unit: Unit, inputs: dict) -> list[str]:
    if unit.feature_set == NO_FEATURES:
        return []
    return list(inputs["registry"][unit.feature_set].features)


@dataclass(frozen=True)
class TrainTest:
    train_x: pd.DataFrame
    train_y: np.ndarray
    test_x: pd.DataFrame
    test_ids: pd.DataFrame
    scale: str
    split_files: list[str]


def year_rows(data: md.UnitData, first: int, last: int) -> np.ndarray:
    years = data.ids[sp.DATE].dt.year.to_numpy()
    return data.rows[(years >= first) & (years <= last)]


@dataclass(frozen=True)
class OotJob:
    sources: rd.Sources
    repo_root: Path
    mode: str
    data_units: dict[str, Unit]
    hyperparameter_sources: dict[str, str]
    frozen: dict[str, dict]
    training_years: tuple[int, int]
    test_rows_path: Path | None
    pseudo_test_year: int | None
    best_key: str
    predictions_name: str
    run_mode_text: str
    name: str = OOT_JOB
    kinds: frozenset[str] = frozenset({REFIT_ONLY, FLOOR})
    requires_clean_repo: bool = True
    reads_real_data: bool = True
    preload_modules: tuple[str, ...] = field(default=())

    def output_names(self, unit: Unit) -> tuple[str, ...]:
        return (self.predictions_name,)

    def train_test(self, unit: Unit, inputs: dict) -> TrainTest:
        data = md.load_unit_data(self.data_units[unit.unit_id], self.sources, inputs)
        names = feature_names(unit, inputs)
        first, last = self.training_years
        train = year_rows(data, first, last)
        if self.mode == REHEARSAL:
            test = year_rows(data, self.pseudo_test_year, self.pseudo_test_year)
            test_x = data.features.loc[test, names]
            ids = data.ids.loc[test].reset_index(drop=True)
            ids.insert(0, sp.ROW_INDEX, test)
        else:
            frame = pd.read_parquet(self.test_rows_path)
            frame = frame[frame[sp.TARGET] == unit.target].reset_index(drop=True)
            test_x = frame[names]
            ids = frame[[sp.ROW_INDEX, *md.ID_COLUMNS]]
        if len(np.intersect1d(train, ids[sp.ROW_INDEX].to_numpy())) and self.mode == REHEARSAL:
            raise OotUnitError(f"{unit.unit_id}: training and pseudo-test rows overlap")
        return TrainTest(
            data.features.loc[train, names],
            data.values.loc[train].to_numpy(),
            test_x,
            ids,
            data.scale,
            data.split_files,
        )

    def predictions(self, unit: Unit, request: JobRequest, parts: TrainTest, inputs: dict):
        if len(parts.test_ids) == 0:
            return [], {}
        if unit.kind == FLOOR:
            predicted = rl.floor_prediction(
                unit.learner, parts.train_x, parts.train_y, parts.test_x
            )
            return [(None, predicted)], {"reference": unit.learner}
        source = self.hyperparameter_sources[unit.unit_id]
        payload = lj.frozen_hyperparameters(self.frozen[source], self.best_key)
        params = payload[self.best_key]
        fixed = rm.fixed_parameters(inputs, unit.learner)
        result = []
        for seed in request.seeds:
            predicted = rl.fit_predict(
                unit.learner, fixed, params, int(seed), parts.train_x, parts.train_y, parts.test_x
            )
            result.append((int(seed), predicted))
        details = {
            "hyperparameters_from": source,
            "hyperparameters_file_sha256": self.frozen[source]["sha256"],
            "seeds": [int(seed) for seed in request.seeds],
        }
        return result, details

    def frame(self, unit: Unit, parts: TrainTest, predicted: list) -> pd.DataFrame:
        pieces = []
        for seed, values in predicted:
            piece = parts.test_ids.copy()
            piece[rm.FOLD] = unit.fold
            piece[rm.SEED] = pd.array([seed] * len(piece), dtype="Int64")
            piece[rm.PREDICTION] = np.asarray(values, dtype=float)
            piece[rm.TARGET_SCALE] = parts.scale
            pieces.append(piece)
        columns = [*rm.PREDICTION_COLUMNS, RUN_MODE]
        if not pieces:
            return pd.DataFrame(columns=columns)
        frame = pd.concat(pieces, ignore_index=True)
        frame[RUN_MODE] = self.run_mode_text
        return frame[columns]

    def run(self, request: JobRequest) -> JobResult:
        started = time.monotonic()
        unit = request.unit
        inputs = rp.load_inputs(self.repo_root)
        parts = self.train_test(unit, inputs)
        predicted, details = self.predictions(unit, request, parts, inputs)
        frame = self.frame(unit, parts, predicted)
        summary = {
            "unit_id": unit.unit_id,
            "kind": unit.kind,
            "mode": self.mode,
            "run_mode": self.run_mode_text,
            "train_rows": int(len(parts.train_x)),
            "test_rows": int(len(parts.test_ids)),
            "training_years": list(self.training_years),
            "data_unit": self.data_units[unit.unit_id].unit_id,
            "features": list(parts.test_x.columns),
            "target_scale": parts.scale,
            "split_files": parts.split_files,
            "prediction_columns": list(frame.columns),
            "duration_seconds": round(time.monotonic() - started, 3),
            "peak_resident_memory_mib": rm.peak_memory_mib(),
            **details,
        }
        return JobResult({self.predictions_name: rm.parquet_bytes(frame)}, summary)


def oot_job(
    sources: rd.Sources,
    repo_root: Path,
    mode: str,
    inputs: dict,
    config: dict,
    frozen: dict[str, dict],
    test_rows_path: Path | None,
    run_mode_text: str,
) -> OotJob:
    _, data_units, hyperparameter_sources = plan_units(inputs, config)
    runner = inputs["runner"]
    if mode == REHEARSAL:
        years = (
            config["rehearsal"]["training_first_year"],
            config["rehearsal"]["training_last_year"],
        )
        pseudo = config["rehearsal"]["pseudo_test_year"]
    else:
        years = (config["training"]["first_year"], config["training"]["last_year"])
        pseudo = None
    preload = (*runner["models_job"]["preload_modules"], __name__)
    return OotJob(
        sources,
        repo_root,
        mode,
        data_units,
        hyperparameter_sources,
        frozen,
        years,
        test_rows_path,
        pseudo,
        runner["bo_best_key"],
        config["outputs"]["unit_predictions"],
        run_mode_text,
        preload_modules=preload,
    )
