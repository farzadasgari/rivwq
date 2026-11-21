from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import partial
from typing import TextIO

import numpy as np
import pandas as pd
import tqdm

from rivwq.validation import amendments as am
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import inference, label, metrics
from rivwq.validation import splits as sp

GROUP = metrics.GROUP
OBSERVED = metrics.OBSERVED
OBSERVED_RAW = "observed_raw"
SYSTEM_INDEX = "system_index"
KEY = [sp.SITE, sp.TARGET, sp.DATE, SYSTEM_INDEX]
NO_LEARNER = "none"
RMSE = "rmse"
SEED_MEAN_METRICS = ["mae", "bias", "nse"]
RAW_METRICS = [RMSE, *SEED_MEAN_METRICS]
MIN_OVER_SEEDS = "min"
MAX_OVER_SEEDS = "max"
LIST_SEPARATOR = ";"
PROGRESS_EVERY_PERCENT = 10
PRIMARY_ROLE = "primary"
SECONDARY_ROLE = "secondary_no_label"
FOLD_SCORES = "fold_scores"
SKILL_SUMMARY = "skill_summary"
COMPARISONS = "comparisons"
JACKKNIFE = "jackknife"
MONTH_BLOCK_INTERVALS = "month_block_intervals"
LABELS = "labels"
SEED_SPREAD = "seed_spread"
N_EFF = "n_eff"
RAW_SCALE_TURBIDITY = "raw_scale_turbidity"
TABLES = [
    FOLD_SCORES,
    SKILL_SUMMARY,
    COMPARISONS,
    JACKKNIFE,
    MONTH_BLOCK_INTERVALS,
    LABELS,
    SEED_SPREAD,
    N_EFF,
    RAW_SCALE_TURBIDITY,
]


class AlignmentError(ValueError):
    pass


class NeffStationError(ValueError):
    pass


class Progress:
    def __init__(self, label: str, total: int, stream: TextIO | None = None):
        self.label = label
        self.total = total
        self.stream = sys.stderr if stream is None else stream
        self.done = 0
        self.next_percent = PROGRESS_EVERY_PERCENT
        self.bar = tqdm.tqdm(total=total, desc=label, file=self.stream, unit="step")

    def __enter__(self) -> Progress:
        return self

    def __exit__(self, *exc) -> None:
        self.bar.close()

    def percent(self) -> int:
        if self.total == 0:
            return 100
        return int(100 * self.done / self.total)

    def step(self) -> None:
        self.done += 1
        self.bar.update(1)
        percent = self.percent()
        if percent >= self.next_percent or self.done == self.total:
            self.bar.write(
                f"PROGRESS {self.label} {self.done}/{self.total} {percent}%", file=self.stream
            )
            self.next_percent = (percent // PROGRESS_EVERY_PERCENT + 1) * PROGRESS_EVERY_PERCENT


@dataclass(frozen=True)
class TargetPredictions:
    target: str
    rows: pd.DataFrame
    models: dict[tuple[str, str], pd.DataFrame]
    floors: dict[str, pd.Series]


def learners(settings: dict) -> list[str]:
    return [settings["learners"]["primary"], settings["learners"]["second"]]


def seeds(settings: dict) -> list[int]:
    return [int(seed) for seed in settings["learners"]["seeds"]]


def feature_sets(settings: dict) -> list[str]:
    return list(settings["features"]["sets"])


def floor_names(settings: dict) -> list[str]:
    return list(settings["learners"]["floor_references"])


def model_names(settings: dict) -> list[str]:
    return [*feature_sets(settings), *floor_names(settings)]


def references(settings: dict) -> list[str]:
    skill = settings["metrics"]["skill"]
    return [skill["reference_set"], skill["reference_set_absolute"]]


def primary_sets(settings: dict) -> tuple[str, str]:
    return inference.comparison_sets(settings["inference"]["comparisons"]["primary"])


def check_seed_registration(settings: dict) -> None:
    rules = settings["learners"]
    am.require(rules["seed_spread_reported_separately"], True, "seed_spread_reported_separately")
    am.require(rules["seed_spread_in_ci"], False, "learners.seed_spread_in_ci")


def check_raw_metric_names(settings: dict) -> None:
    am.require(settings["metrics"]["raw_scale"]["metrics"], RAW_METRICS, "raw_scale.metrics")


def check_alignment(data: TargetPredictions, settings: dict) -> None:
    index = data.rows.index
    if not index.is_unique:
        raise AlignmentError(f"{data.target}: held-out rows are not unique")
    expected_models = {
        (learner, name) for learner in learners(settings) for name in feature_sets(settings)
    }
    if set(data.models) != expected_models:
        raise AlignmentError(
            f"{data.target}: model sets {sorted(data.models)} differ from the plan"
        )
    if set(data.floors) != set(floor_names(settings)):
        raise AlignmentError(f"{data.target}: floors {sorted(data.floors)} differ from the config")
    for name, by_seed in data.models.items():
        if not by_seed.index.equals(index) or list(by_seed.columns) != seeds(settings):
            raise AlignmentError(f"{data.target} {name}: rows or seeds do not line up")
        if not np.isfinite(by_seed.to_numpy(dtype=float)).all():
            raise AlignmentError(f"{data.target} {name}: predictions are not all finite")
    for name, prediction in data.floors.items():
        if not prediction.index.equals(index):
            raise AlignmentError(f"{data.target} {name}: floor rows do not line up")
        if not np.isfinite(prediction.to_numpy(dtype=float)).all():
            raise AlignmentError(f"{data.target} {name}: floor predictions are not all finite")


def squared_errors(observed: pd.Series, by_seed: pd.DataFrame) -> pd.Series:
    return by_seed.sub(observed, axis=0).pow(2).mean(axis=1)


def equiv_pred_for_squared_error(observed: pd.Series, squared_error: pd.Series) -> pd.Series:
    return observed + np.sqrt(squared_error)


def base_columns(data: TargetPredictions) -> pd.DataFrame:
    return data.rows[[sp.SITE, sp.DATE, GROUP, OBSERVED]].copy()


def squared_error_frame(data: TargetPredictions, learner: str, settings: dict) -> pd.DataFrame:
    frame = base_columns(data)
    observed = data.rows[OBSERVED]
    for name in feature_sets(settings):
        errors = squared_errors(observed, data.models[(learner, name)])
        frame[name] = equiv_pred_for_squared_error(observed, errors)
    for name in floor_names(settings):
        errors = (data.floors[name] - observed) ** 2
        frame[name] = equiv_pred_for_squared_error(observed, errors)
    return frame


def seed_frame(data: TargetPredictions, learner: str, names: list[str], seed: int) -> pd.DataFrame:
    frame = base_columns(data)
    frame[OBSERVED_RAW] = data.rows[OBSERVED_RAW]
    for name in names:
        frame[name] = data.models[(learner, name)][seed]
    return frame


def joined(values: list) -> str:
    return LIST_SEPARATOR.join(str(value) for value in values)


def flat(record: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, pd.DataFrame | pd.Series):
            continue
        if isinstance(value, dict):
            result.update(flat(value, f"{name}_"))
        elif isinstance(value, list):
            result[name] = joined(value)
        else:
            result[name] = value
    return result


def model_reference_pairs(settings: dict) -> list[tuple[str, str]]:
    return [
        (model, reference)
        for model in model_names(settings)
        for reference in references(settings)
        if model != reference
    ]


def fold_scores(target: str, frames: dict, settings: dict, amendments: dict) -> pd.DataFrame:
    parts = []
    for learner, frame in frames.items():
        for model, reference in model_reference_pairs(settings):
            scores = metrics.group_scores(frame, model, reference, settings, amendments)
            parts.append(scores.assign(target=target, learner=learner))
    return pd.concat(parts, ignore_index=True)


def skill_summary(target: str, frames: dict, settings: dict, amendments: dict) -> pd.DataFrame:
    rows = []
    for learner, frame in frames.items():
        for model, reference in model_reference_pairs(settings):
            summary = metrics.skill_summary(frame, model, reference, settings, amendments)
            rows.append({"target": target, "learner": learner, **flat(summary)})
    return pd.DataFrame(rows)


def comparison_results(frames: dict, settings: dict, amendments: dict) -> list[dict]:
    results = []
    for learner, frame in frames.items():
        primary = inference.primary_comparison(frame, settings, amendments)
        results.append({"learner": learner, "role": PRIMARY_ROLE, "result": primary})
        for result in inference.secondary_comparisons(frame, settings, amendments).values():
            results.append({"learner": learner, "role": SECONDARY_ROLE, "result": result})
    return results


def comparison_table(target: str, results: list[dict]) -> pd.DataFrame:
    rows = [
        {"target": target, "learner": item["learner"], "role": item["role"], **flat(item["result"])}
        for item in results
    ]
    return pd.DataFrame(rows)


def jackknife_table(target: str, results: list[dict]) -> pd.DataFrame:
    parts = []
    for item in results:
        jackknife = item["result"]["jackknife"]
        parts.append(
            pd.DataFrame(
                {
                    "target": target,
                    "learner": item["learner"],
                    "comparison": item["result"]["comparison"],
                    GROUP: jackknife.index.to_numpy(),
                    jackknife.name: jackknife.to_numpy(),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def month_block_table(target: str, frames: dict, settings: dict, amendments: dict) -> pd.DataFrame:
    model, reference = primary_sets(settings)
    parts = []
    for learner, frame in frames.items():
        intervals = inference.month_block_intervals(frame, model, reference, settings, amendments)
        parts.append(
            intervals.assign(target=target, learner=learner, model=model, reference=reference)
        )
    return pd.concat(parts, ignore_index=True)


def label_table(target: str, frames: dict, settings: dict, amendments: dict) -> pd.DataFrame:
    primary, second = learners(settings)
    result = label.gate_b_label(target, frames[primary], frames[second], settings, amendments)
    return pd.DataFrame([flat(result)])


def seed_spread_table(data: TargetPredictions, settings: dict, amendments: dict) -> pd.DataFrame:
    model, reference = primary_sets(settings)
    parts = []
    for learner in learners(settings):
        rows = []
        for seed in seeds(settings):
            frame = seed_frame(data, learner, [model, reference], seed)
            summary = metrics.skill_summary(frame, model, reference, settings, amendments)
            comparison = inference.compare(frame, model, reference, settings, amendments)
            rows.append(
                {
                    "seed": seed,
                    "macro_skill": summary["macro_skill"],
                    "mean_delta": comparison["mean_delta"],
                }
            )
        per_seed = pd.DataFrame(rows)
        extremes = pd.DataFrame(
            [
                {"seed": MIN_OVER_SEEDS, **per_seed[["macro_skill", "mean_delta"]].min().to_dict()},
                {"seed": MAX_OVER_SEEDS, **per_seed[["macro_skill", "mean_delta"]].max().to_dict()},
            ]
        )
        table = pd.concat([per_seed.astype({"seed": object}), extremes], ignore_index=True)
        parts.append(
            table.assign(target=data.target, learner=learner, model=model, reference=reference)
        )
    return pd.concat(parts, ignore_index=True)


def combine_seed_raw_metrics(per_seed: list[dict]) -> dict:
    labels = [{k: v for k, v in item.items() if k not in RAW_METRICS} for item in per_seed]
    if any(entry != labels[0] for entry in labels):
        raise AlignmentError("raw-scale metric labels differ between seeds")
    combined = {RMSE: float(np.sqrt(np.mean([item[RMSE] ** 2 for item in per_seed])))}
    for name in SEED_MEAN_METRICS:
        combined[name] = float(np.mean([item[name] for item in per_seed]))
    return {**combined, **labels[0], "seeds_combined": len(per_seed)}


def raw_scale_row(
    target: str, learner: str, model: str, group: str, test_rows: int, per_seed: list[dict]
) -> dict:
    return {
        "target": target,
        "learner": learner,
        "model": model,
        GROUP: group,
        "test_rows": test_rows,
        **combine_seed_raw_metrics(per_seed),
    }


def raw_scale_table(data: TargetPredictions, settings: dict, amendments: dict) -> pd.DataFrame:
    check_raw_metric_names(settings)
    rows = []
    groups = data.rows.groupby(GROUP, sort=True).groups
    for learner in learners(settings):
        for name in feature_sets(settings):
            by_seed = data.models[(learner, name)]
            for group, index in groups.items():
                observed = data.rows.loc[index, OBSERVED_RAW]
                per_seed = [
                    metrics.raw_scale_metrics(
                        observed, by_seed.loc[index, seed], settings, amendments
                    )
                    for seed in seeds(settings)
                ]
                rows.append(raw_scale_row(data.target, learner, name, group, len(index), per_seed))
    for name in floor_names(settings):
        for group, index in groups.items():
            observed = data.rows.loc[index, OBSERVED_RAW]
            single = metrics.raw_scale_metrics(
                observed, data.floors[name].loc[index], settings, amendments
            )
            rows.append(raw_scale_row(data.target, NO_LEARNER, name, group, len(index), [single]))
    return pd.DataFrame(rows)


def mean_over_seeds(groups_by_seed: pd.DataFrame, settings: dict) -> pd.DataFrame:
    minimum = settings["metrics"]["n_eff_flag_below"]
    rows = []
    for name, part in groups_by_seed.groupby(GROUP, sort=True):
        if part["stations"].nunique() != 1 or part["stations_with_n_eff"].nunique() != 1:
            raise NeffStationError(f"{name}: station counts with n_eff differ between seeds")
        value = float(part["n_eff"].mean())
        defined = int(part["stations_with_n_eff"].iloc[0])
        status = audit.n_eff_status(value, defined, minimum)
        rows.append(
            {
                GROUP: name,
                "stations": int(part["stations"].iloc[0]),
                "stations_with_n_eff": defined,
                "n_eff": value,
                "n_eff_status": status,
                "flag_low_n_eff": status != audit.AT_OR_ABOVE,
                "seeds_averaged": len(part),
            }
        )
    return pd.DataFrame(rows)


def n_eff_table(data: TargetPredictions, settings: dict, gate_settings: dict) -> pd.DataFrame:
    reference = settings["metrics"]["skill"]["reference_set"]
    raw_version, residual_version = inference.N_EFF_VERSIONS
    raw_groups = None
    parts = []
    for learner in learners(settings):
        per_seed = []
        for seed in seeds(settings):
            frame = seed_frame(data, learner, [reference], seed)
            result = inference.n_eff_versions(frame, OBSERVED_RAW, settings, gate_settings)
            per_seed.append(result[residual_version]["groups"])
            if raw_groups is None:
                raw_groups = result[raw_version]["groups"].assign(seeds_averaged=None)
        averaged = mean_over_seeds(pd.concat(per_seed, ignore_index=True), settings)
        parts.append(
            averaged.assign(learner=learner, version=residual_version, reference=reference)
        )
    parts.insert(
        0, raw_groups.assign(learner=NO_LEARNER, version=raw_version, reference=NO_LEARNER)
    )
    bound = settings["inference"]["n_eff_is_upper_bound_if_stations_dependent"]
    table = pd.concat(parts, ignore_index=True)
    return table.assign(target=data.target, upper_bound_if_dependent=bound)


def table_names(data: TargetPredictions) -> list[str]:
    if data.target == metrics.TURBIDITY:
        return list(TABLES)
    return [name for name in TABLES if name != RAW_SCALE_TURBIDITY]


def score_target(
    data: TargetPredictions,
    settings: dict,
    amendments: dict,
    gate_settings: dict,
    progress: Progress | None = None,
) -> dict[str, pd.DataFrame]:
    check_seed_registration(settings)
    check_alignment(data, settings)
    frames = {
        learner: squared_error_frame(data, learner, settings) for learner in learners(settings)
    }
    results = comparison_results(frames, settings, amendments)
    builders = {
        FOLD_SCORES: partial(fold_scores, data.target, frames, settings, amendments),
        SKILL_SUMMARY: partial(skill_summary, data.target, frames, settings, amendments),
        COMPARISONS: partial(comparison_table, data.target, results),
        JACKKNIFE: partial(jackknife_table, data.target, results),
        MONTH_BLOCK_INTERVALS: partial(
            month_block_table, data.target, frames, settings, amendments
        ),
        LABELS: partial(label_table, data.target, frames, settings, amendments),
        SEED_SPREAD: partial(seed_spread_table, data, settings, amendments),
        N_EFF: partial(n_eff_table, data, settings, gate_settings),
        RAW_SCALE_TURBIDITY: partial(raw_scale_table, data, settings, amendments),
    }
    tables = {}
    for name in table_names(data):
        tables[name] = builders[name]()
        if progress is not None:
            progress.step()
    return tables


def score_targets(
    datas: list[TargetPredictions], settings: dict, amendments: dict, gate_settings: dict
) -> dict[str, pd.DataFrame]:
    total = sum(len(table_names(data)) for data in datas)
    with Progress("scoring tables", total) as progress:
        per_target = [
            score_target(data, settings, amendments, gate_settings, progress) for data in datas
        ]
    tables = {}
    for name in TABLES:
        parts = [scored[name] for scored in per_target if name in scored]
        tables[name] = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return tables
