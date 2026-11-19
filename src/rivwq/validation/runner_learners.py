from __future__ import annotations

import math

import numpy as np
import pandas as pd
import threadpoolctl
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from rivwq.validation import metrics

RANDOM_FOREST = "random_forest"
HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"
ESTIMATORS = {
    RANDOM_FOREST: RandomForestRegressor,
    HIST_GRADIENT_BOOSTING: HistGradientBoostingRegressor,
}
LEARNER_SEED = "learner_seed"
THREAD_LIMIT = "thread_limit"
UNIFORM = "uniform"
LOG_UNIFORM = "log_uniform"
INTEGER = "integer"
FLOAT = "float"
TRAINING_MEAN = "training_mean"
HARMONIC = "linear_harmonic_regression_on_S"
INVERSE_GROUP_SIZE = "inverse_group_size"


class LearnerError(RuntimeError):
    pass


class EmptyFoldError(LearnerError):
    pass


def suggest_parameters(trial, space: dict) -> dict:
    params = {}
    for name, entry in space.items():
        log = entry["distribution"] == LOG_UNIFORM
        if entry["distribution"] not in (UNIFORM, LOG_UNIFORM):
            raise LearnerError(f"{name}: unknown distribution {entry['distribution']}")
        if entry["type"] == INTEGER:
            params[name] = trial.suggest_int(name, int(entry["low"]), int(entry["high"]), log=log)
        elif entry["type"] == FLOAT:
            params[name] = trial.suggest_float(
                name, float(entry["low"]), float(entry["high"]), log=log
            )
        else:
            raise LearnerError(f"{name}: unknown type {entry['type']}")
    return params


def estimator_settings(fixed: dict, params: dict, seed: int) -> tuple[dict, int | None]:
    settings = {}
    thread_limit = None
    for name, value in fixed.items():
        if name == THREAD_LIMIT:
            thread_limit = int(value)
        elif value == LEARNER_SEED:
            settings[name] = int(seed)
        else:
            settings[name] = value
    overlap = sorted(set(settings) & set(params))
    if overlap:
        raise LearnerError(f"tuned parameters {overlap} are also fixed")
    return {**settings, **params}, thread_limit


def build_estimator(learner: str, fixed: dict, params: dict, seed: int):
    if learner not in ESTIMATORS:
        raise LearnerError(f"no estimator for learner {learner}")
    settings, thread_limit = estimator_settings(fixed, params, seed)
    return ESTIMATORS[learner](**settings), thread_limit


def fit_predict(
    learner: str,
    fixed: dict,
    params: dict,
    seed: int,
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    if len(train_x) == 0 or len(test_x) == 0:
        raise EmptyFoldError(f"{len(train_x)} training rows and {len(test_x)} test rows")
    estimator, thread_limit = build_estimator(learner, fixed, params, seed)
    with threadpoolctl.threadpool_limits(limits=thread_limit):
        estimator.fit(train_x.to_numpy(), train_y, sample_weight=sample_weight)
        return estimator.predict(test_x.to_numpy())


def fold_mse(observed: np.ndarray, predicted: np.ndarray) -> float:
    return metrics.mse(observed, predicted)


def equal_weight_objective(fold_scores: list[float]) -> float:
    if not fold_scores:
        raise EmptyFoldError("no inner fold to score")
    return float(np.mean(fold_scores))


def best_trial(records: list[dict]) -> dict | None:
    finished = [
        record
        for record in records
        if record["state"] == "COMPLETE" and math.isfinite(record["objective"])
    ]
    if not finished:
        return None
    lowest = min(record["objective"] for record in finished)
    tied = [record for record in finished if record["objective"] == lowest]
    return min(tied, key=lambda record: record["number"])


def training_mean_prediction(train_y: np.ndarray, n_test: int) -> np.ndarray:
    if len(train_y) == 0 or n_test == 0:
        raise EmptyFoldError(f"{len(train_y)} training rows and {n_test} test rows")
    return np.full(n_test, float(np.mean(train_y)))


def with_intercept(frame: pd.DataFrame) -> np.ndarray:
    values = frame.to_numpy(dtype=float)
    return np.column_stack([np.ones(len(values)), values])


def harmonic_coefficients(train_x: pd.DataFrame, train_y: np.ndarray) -> np.ndarray:
    coefficients, _, _, _ = np.linalg.lstsq(with_intercept(train_x), train_y, rcond=None)
    return coefficients


def harmonic_prediction(
    train_x: pd.DataFrame, train_y: np.ndarray, test_x: pd.DataFrame
) -> np.ndarray:
    if len(train_x) == 0 or len(test_x) == 0:
        raise EmptyFoldError(f"{len(train_x)} training rows and {len(test_x)} test rows")
    return with_intercept(test_x) @ harmonic_coefficients(train_x, train_y)


def floor_prediction(
    reference: str,
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    test_x: pd.DataFrame,
) -> np.ndarray:
    if reference == TRAINING_MEAN:
        return training_mean_prediction(train_y, len(test_x))
    if reference == HARMONIC:
        return harmonic_prediction(train_x, train_y, test_x)
    raise LearnerError(f"unknown floor reference {reference}")


def inverse_group_weights(groups: pd.Series, rescaled_mean: float) -> np.ndarray:
    counts = groups.map(groups.value_counts())
    raw = 1.0 / counts.to_numpy(dtype=float)
    return raw * (rescaled_mean / raw.mean())
