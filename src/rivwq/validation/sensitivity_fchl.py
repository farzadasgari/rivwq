from __future__ import annotations

import pandas as pd

from rivwq.validation import metrics, out_of_time, scoring
from rivwq.validation import sensitivity_scoring as ss

FCHL_RESULTS = "fchl_results"
FCHL_PER_STATION = "fchl_per_station"
FCHL_SKILL = "fchl_skill"
FLOOR_KIND = "floor"
LEARNER_KIND = "learner"


def scheme_of(data: ss.ScenarioData, config: dict) -> str:
    return ss.fchl_plan_scenarios(config)[data.scenario]


def check_fchl_data(data: ss.ScenarioData, context: dict) -> None:
    config = context["config"]
    ss.check_data(data, config["feature_sets"], config["learners"], config["learner_seeds"])
    floors = scoring.floor_names(context["settings"])
    if sorted(data.floors) != sorted(floors):
        raise ss.SensitivityAlignmentError(f"{data.scenario}: floors {sorted(data.floors)}")


def skill_rows(
    data: ss.ScenarioData, frame: pd.DataFrame, learner: str, scheme: str, context: dict
) -> list[dict]:
    config = context["config"]
    floors = scoring.floor_names(context["settings"])
    rows = []
    for model in [*config["feature_sets"], *floors]:
        for reference in ss.reference_names(config):
            if model == reference:
                continue
            summary = metrics.skill_summary(
                frame, model, reference, context["settings"], context["amendments"], data.group
            )
            scores = summary["group_scores"].iloc[0]
            rows.append(
                {
                    "scheme": scheme,
                    "target": data.target,
                    "learner": learner,
                    "model_kind": FLOOR_KIND if model in floors else LEARNER_KIND,
                    "mse_model": float(scores["mse_model"]),
                    "mse_reference": float(scores["mse_reference"]),
                    "floors_interval": config["fchl"]["floors_interval"],
                    **scoring.flat(summary),
                }
            )
    return rows


def scheme_tables(data: ss.ScenarioData, context: dict) -> dict[str, list]:
    config = context["config"]
    scheme = scheme_of(data, config)
    check_fchl_data(data, context)
    results, stations, skills = [], [], []
    for learner in config["learners"]:
        frame = ss.error_frame(data, learner, config["feature_sets"])
        result = out_of_time.fchl_scheme_result(
            frame, scheme, context["settings"], context["amendments"], data.group
        )
        results.append({"target": data.target, "learner": learner, **scoring.flat(result)})
        stations.append(result["per_station"].assign(scheme=scheme, learner=learner))
        skills += skill_rows(data, frame, learner, scheme, context)
    return {FCHL_RESULTS: results, FCHL_PER_STATION: stations, FCHL_SKILL: skills}


def fchl_tables(datas: list[ss.ScenarioData], context: dict) -> dict[str, pd.DataFrame]:
    collected: dict[str, list] = {FCHL_RESULTS: [], FCHL_PER_STATION: [], FCHL_SKILL: []}
    for data in datas:
        for name, parts in scheme_tables(data, context).items():
            collected[name] += parts
    return {name: ss.frame_of(parts) for name, parts in collected.items()}
