from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import inference, scoring
from rivwq.validation import splits as sp
from tests import support_runner as support

RF = "random_forest"
HGB = "hist_gradient_boosting"
TURBIDITY = "turbidity"
DO = "dissolved_oxygen"
START = pd.Timestamp(2019, 1, 1)


def settings() -> dict:
    return support.inputs()["settings"]


def amendments() -> dict:
    return support.inputs()["amendments"]


def gate_settings() -> dict:
    return inference.gate_a_settings(amendments())


def runner() -> dict:
    return support.inputs()["runner"]


def synthetic_rows(groups: dict[str, int], target: str = DO, observed=None) -> pd.DataFrame:
    rows = []
    for group, count in groups.items():
        site = f"site_{group}"
        for day in range(count):
            date = START + pd.Timedelta(days=day)
            rows.append(
                {
                    sp.SITE: site,
                    sp.TARGET: target,
                    sp.DATE: date,
                    scoring.SYSTEM_INDEX: f"S2_{site}_{date:%Y%m%d}",
                    scoring.GROUP: group,
                }
            )
    frame = pd.DataFrame(rows)
    values = np.zeros(len(frame)) if observed is None else np.asarray(observed, dtype=float)
    frame[scoring.OBSERVED] = values
    raw = 10.0**values if target == TURBIDITY else values
    frame[scoring.OBSERVED_RAW] = raw
    return frame


def alternating(size: int, magnitude: float) -> np.ndarray:
    signs = np.where(np.arange(size) % 2 == 0, 1.0, -1.0)
    return magnitude * signs


def by_seed(rows: pd.DataFrame, errors: list[np.ndarray]) -> pd.DataFrame:
    columns = {
        seed: rows[scoring.OBSERVED].to_numpy() + np.asarray(error, dtype=float)
        for seed, error in zip(scoring.seeds(settings()), errors, strict=True)
    }
    return pd.DataFrame(columns, index=rows.index)


def target_data(
    rows: pd.DataFrame,
    errors: dict | None = None,
    floor_errors: dict | None = None,
    default: float = 1.0,
) -> scoring.TargetPredictions:
    errors = errors or {}
    floor_errors = floor_errors or {}
    seeds = scoring.seeds(settings())
    size = len(rows)
    models = {}
    for learner in scoring.learners(settings()):
        for name in scoring.feature_sets(settings()):
            seed_errors = errors.get((learner, name), [alternating(size, default)] * len(seeds))
            models[(learner, name)] = by_seed(rows, seed_errors)
    floors = {}
    for name in scoring.floor_names(settings()):
        error = floor_errors.get(name, alternating(size, default))
        floors[name] = rows[scoring.OBSERVED] + error
    target = rows[sp.TARGET].iloc[0]
    return scoring.TargetPredictions(target, rows, models, floors)


def same_for_both_learners(name: str, seed_errors: list[np.ndarray]) -> dict:
    return {(learner, name): seed_errors for learner in scoring.learners(settings())}


def random_data(target: str, groups: dict[str, int], seed: int = 0) -> scoring.TargetPredictions:
    rng = np.random.default_rng(seed)
    rows = synthetic_rows(groups, target, observed=rng.normal(1.0, 0.3, sum(groups.values())))
    size = len(rows)
    seeds = scoring.seeds(settings())
    errors = {
        (learner, name): [rng.normal(0.0, 0.5, size) for _ in seeds]
        for learner in scoring.learners(settings())
        for name in scoring.feature_sets(settings())
    }
    floor_errors = {name: rng.normal(0.0, 0.8, size) for name in scoring.floor_names(settings())}
    return target_data(rows, errors, floor_errors)
