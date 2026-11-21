from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import ladder_scoring as ls
from rivwq.validation import runner_learners as rl
from rivwq.validation import splits as sp

OBJECTIVE_CONSISTENCY = "objective_consistency"
RELATIVE = "relative"


class ConsistencyConfigError(ValueError):
    pass


def check_consistency_config(config: dict, models: dict) -> None:
    consistency = config["consistency"]
    tuning_seed = int(models["optimization"]["tuning_learner_seed"])
    problems = []
    if int(consistency["learner_seed"]) != tuning_seed:
        problems.append(f"learner_seed {consistency['learner_seed']} is not {tuning_seed}")
    if consistency["tolerance"]["kind"] != RELATIVE:
        problems.append(f"tolerance kind {consistency['tolerance']['kind']} is not {RELATIVE}")
    objective = models["optimization"]["objective"]
    if consistency["folds_weighted"] != objective["fold_weight"]:
        problems.append(f"folds_weighted must be {objective['fold_weight']}")
    aggregation = objective["aggregation"]
    if aggregation != "mean_over_inner_folds":
        problems.append(f"the registered objective aggregation is {aggregation}")
    if problems:
        raise ConsistencyConfigError("; ".join(problems))


def seed_objective(data: ls.LadderTarget, learner: str, model: str, config: dict) -> dict:
    consistency = config["consistency"]
    scheme = data.schemes[(consistency["scheme"], None)]
    seed = int(consistency["learner_seed"])
    prediction = scheme.models[(learner, model)][seed]
    frame = pd.DataFrame(
        {
            sp.ROW_INDEX: data.rows[sp.ROW_INDEX],
            "fold": scheme.folds.astype(str),
            "observed": data.rows[ls.OBSERVED],
            "prediction": prediction,
        }
    )
    scores = []
    for _, part in sorted(frame.groupby("fold", sort=True), key=lambda item: str(item[0])):
        ordered = part.sort_values(sp.ROW_INDEX)
        scores.append(rl.fold_mse(ordered["observed"].to_numpy(), ordered["prediction"].to_numpy()))
    return {"folds": len(scores), "objective": rl.equal_weight_objective(scores)}


def relative_difference(found: float, expected: float) -> float:
    if expected == 0:
        return 0.0 if found == 0 else float("inf")
    return abs(found - expected) / abs(expected)


def consistency_table(
    datas: list[ls.LadderTarget], best_objectives: dict[tuple[str, str, str], dict], config: dict
) -> tuple[pd.DataFrame, dict]:
    tolerance = float(config["consistency"]["tolerance"]["value"])
    rows = []
    for data in datas:
        for learner in config["learners"]:
            for model in ls.all_sets(config):
                source = best_objectives[(data.target, learner, model)]
                found = seed_objective(data, learner, model, config)
                expected = float(source["best_objective"])
                difference = relative_difference(found["objective"], expected)
                rows.append(
                    {
                        "target": data.target,
                        "learner": learner,
                        "model": model,
                        "bo_unit": source["unit_id"],
                        "best_objective": expected,
                        "rung_seed_objective": found["objective"],
                        "learner_seed": int(config["consistency"]["learner_seed"]),
                        "folds": found["folds"],
                        "difference": found["objective"] - expected,
                        "relative_difference": difference,
                        "tolerance_relative": tolerance,
                        "within_tolerance": bool(difference <= tolerance),
                    }
                )
    table = pd.DataFrame(rows)
    passed = bool(table["within_tolerance"].all()) if len(table) else False
    largest = float(np.max(table["relative_difference"])) if len(table) else float("nan")
    summary = {
        "rows": len(table),
        "rows_within_tolerance": int(table["within_tolerance"].sum()) if len(table) else 0,
        "all_within_tolerance": passed,
        "largest_relative_difference": largest,
        "tolerance_relative": tolerance,
        "role": config["consistency"]["role"],
    }
    table = table.assign(
        all_rows_within_tolerance=passed, status=config["consistency_status_label"]
    )
    return table, summary


def summary_line(summary: dict) -> str:
    verdict = "pass" if summary["all_within_tolerance"] else "fail"
    return (
        f"objective consistency ({summary['role']}): {verdict}, "
        f"{summary['rows_within_tolerance']} of {summary['rows']} rows within relative "
        f"tolerance {summary['tolerance_relative']:g}; largest relative difference "
        f"{summary['largest_relative_difference']:.3e}"
    )
