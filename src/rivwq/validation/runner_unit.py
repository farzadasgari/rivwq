from __future__ import annotations

from dataclasses import dataclass

BO = "bo"
REFIT = "refit"
REFIT_ONLY = "refit_only"
FLOOR = "floor"
KINDS = (BO, REFIT, REFIT_ONLY, FLOOR)


@dataclass(frozen=True)
class Unit:
    unit_id: str
    kind: str
    phase: str
    target: str
    learner: str
    feature_set: str
    scenario: str
    fold: str
    rule: str
    hyperparameters_run: str
    depends_on: str | None
    inner_folds: int
    fits: int
    rows: float
    size_role: str
    size_origin: str
    n_features: int
    planned_cost: float
