from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rivwq.validation import inference, label, metrics, scoring
from rivwq.validation import out_of_time as oot
from rivwq.validation import out_of_time_scenarios as scen
from rivwq.validation import splits as sp

GROUP = metrics.GROUP
OBSERVED = metrics.OBSERVED
OBSERVED_RAW = scoring.OBSERVED_RAW
RATING_PREFIX = "rating_"
NO_INCLUDED_GROUP = "no included group, so no interval and no tag"
NO_TAG = "no tag"
SPACECRAFT_STATUS = "descriptive, no interval"
PER_STATION_STATUS = "supplement, point estimates without intervals"
RAW_SCALE_NOTE = "back-transformed per seed first; the back-transformed mean is biased low"
EMPTY_SCENARIO = "no rows in this scenario"


class MissingLabelError(ValueError):
    pass


class ScoringRowsError(ValueError):
    pass


class KeyOverlapError(ValueError):
    pass


@dataclass(frozen=True)
class ScoringInput:
    target: str
    data: scoring.TargetPredictions
    meta: pd.DataFrame
    ratings: pd.DataFrame


def rating_column(option: str) -> str:
    return f"{RATING_PREFIX}{option}"


def comparison_pairs(name: str) -> tuple[str, str]:
    return inference.comparison_sets(name)


def two_level_comparison(
    frame: pd.DataFrame, model: str, reference: str, settings: dict, amendments: dict
) -> dict:
    scores, group_deltas = oot.two_level_replicates(frame, model, reference, settings, amendments)
    counted = metrics.included(scores)
    level = inference.bootstrap_settings(settings)["confidence_level"]
    mean_delta = np.nan
    interval = (np.nan, np.nan)
    if not counted.empty:
        mean_delta = float(counted["delta"].mean())
        interval = inference.percentile_interval(group_deltas.mean(axis=1), level)
    return {
        "statistic": amendments["out_of_time"]["statistic"],
        "comparison": f"{model}{inference.COMPARISON_SEPARATOR}{reference}",
        "mean_delta": mean_delta,
        "gain": inference.gain(mean_delta),
        "interval_lower": interval[0],
        "interval_upper": interval[1],
        "confidence_level": level,
        "group_scores": scores,
        "test_rows": int(scores["test_rows"].sum()),
        "min_rows": metrics.min_rows(settings, amendments),
        "included_groups": counted[GROUP].tolist(),
        "excluded_groups": scores.loc[~scores["included"], GROUP].tolist(),
        "pooled_delta_secondary": oot.pooled_delta(frame, model, reference),
    }


def merged(first: dict, second: dict) -> dict:
    overlap = sorted(set(first) & set(second))
    if overlap:
        raise KeyOverlapError(f"keys {overlap} would be overwritten in the skill table")
    return {**first, **second}


def require_labels(items: list, labels: dict) -> None:
    missing = [
        item.target
        for item in items
        if item.target != label.FCHL and not item.meta.empty and not labels.get(item.target)
    ]
    if missing:
        raise MissingLabelError(
            f"labels.csv gives no headline label for {missing}; the agreement tag needs it"
        )


def scenario_index(meta: pd.DataFrame, scenarios_config: dict) -> dict[str, pd.Index]:
    parts = scen.scenario_rows(meta, scenarios_config)
    return {name: part.index for name, part in parts.items()}


def subset(data: scoring.TargetPredictions, index: pd.Index) -> scoring.TargetPredictions:
    return scoring.TargetPredictions(
        data.target,
        data.rows.loc[index],
        {key: frame.loc[index] for key, frame in data.models.items()},
        {key: series.loc[index] for key, series in data.floors.items()},
    )


def learner_frames(
    item: ScoringInput, settings: dict, options: list[str]
) -> dict[str, pd.DataFrame]:
    frames = {}
    for learner in scoring.learners(settings):
        frame = scoring.squared_error_frame(item.data, learner, settings)
        for option in options:
            chosen = item.ratings[item.ratings["option"] == option].set_index(sp.ROW_INDEX)
            frame[rating_column(option)] = (
                chosen["prediction"].reindex(frame.index).to_numpy(dtype=float)
            )
        frames[learner] = frame
    return frames


def labels_by_target(labels: pd.DataFrame | None, config: dict) -> dict[str, str | None]:
    if labels is None:
        return {}
    target_column, label_column = (
        config["labels"]["target_column"],
        config["labels"]["label_column"],
    )
    result = {}
    for row in labels.to_dict(orient="records"):
        value = row.get(label_column)
        result[str(row[target_column])] = None if pd.isna(value) or value == "" else str(value)
    return result


def scenario_columns(name: str, config: dict) -> dict:
    entry = config["scenarios"][name]
    return {
        "scenario": name,
        "code_name": entry["code_name"],
        "leads_the_text": entry["leads_the_text"],
    }


def flat_result(result: dict) -> dict:
    return {
        key: value
        for key, value in scoring.flat(result).items()
        if key not in ("scenario", "target")
    }


class Tables:
    def __init__(self):
        self.parts: dict[str, list] = {}

    def add(self, name: str, rows) -> None:
        self.parts.setdefault(name, [])
        if isinstance(rows, pd.DataFrame):
            self.parts[name].append(rows)
        else:
            self.parts[name].append(pd.DataFrame(rows))

    def frames(self, names: list[str], status: dict) -> dict[str, pd.DataFrame]:
        result = {}
        for name in names:
            parts = [part for part in self.parts.get(name, []) if not part.empty]
            frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            for key, value in status.items():
                frame[key] = value
            result[name] = frame
        return result


def agreement_rows(
    item: ScoringInput,
    results: dict,
    label_value: str | None,
    settings: dict,
    amendments: dict,
    config: dict,
) -> list[dict]:
    words = config["agreement_tag"]["words"]
    rows = []
    for scenario, result in results.items():
        base = {
            "target": item.target,
            "learner": config["agreement_tag"]["learner"],
            **scenario_columns(scenario, config),
        }
        numbers = {key: result[key] for key in oot.NUMBER_KEYS}
        if result["test_rows"] == 0:
            rows.append(
                {**base, "label": label_value, "tag": NO_TAG, **numbers, "note": EMPTY_SCENARIO}
            )
            continue
        if item.target == label.FCHL:
            rows.append(
                {
                    **base,
                    "label": None,
                    "tag": config["agreement_tag"]["fchl"],
                    **numbers,
                    "note": "",
                }
            )
            continue
        try:
            tag = oot.agreement_tag(label_value, result, settings, amendments)
        except oot.MissingOutOfTimeEvidenceError:
            rows.append(
                {**base, "label": label_value, "tag": NO_TAG, **numbers, "note": NO_INCLUDED_GROUP}
            )
            continue
        word = NO_TAG if tag is None else words[tag["tag"]]
        note = "" if tag is None else tag["disagreements"]
        rows.append({**base, "label": label_value, "tag": word, **numbers, "note": note})
    return rows


def empty_note(rows: int) -> dict:
    return {"note": EMPTY_SCENARIO} if rows == 0 else {}


def empty_n_eff_rows(target: str, columns: dict, settings: dict) -> list[dict]:
    raw_version, residual_version = inference.N_EFF_VERSIONS
    reference = settings["metrics"]["skill"]["reference_set"]
    rows = [(scoring.NO_LEARNER, raw_version, scoring.NO_LEARNER)]
    rows += [(learner, residual_version, reference) for learner in scoring.learners(settings)]
    return [
        {
            "target": target,
            **columns,
            "learner": learner,
            "version": version,
            "reference": chosen_reference,
            "n_eff": np.nan,
            "note": EMPTY_SCENARIO,
        }
        for learner, version, chosen_reference in rows
    ]


def empty_scenario_rows(part: pd.DataFrame, rows: dict, ctx: dict, tables: Tables) -> None:
    settings, amendments, config = ctx["settings"], ctx["amendments"], ctx["config"]
    note = {"note": EMPTY_SCENARIO}
    for model, reference in scoring.model_reference_pairs(settings):
        record = {
            **rows,
            "comparison": f"{model}{inference.COMPARISON_SEPARATOR}{reference}",
            "model": model,
            "reference": reference,
            "test_rows": 0,
            "macro_skill": np.nan,
            **note,
        }
        tables.add("skill", [record])
        if model in scoring.floor_names(settings):
            tables.add("floors", [record])
    for name in config["comparisons"]["secondary"]:
        model, reference = comparison_pairs(name)
        result = two_level_comparison(part, model, reference, settings, amendments)
        tables.add("secondary", [{**rows, **flat_result(result), "tag": NO_TAG, **note}])
    for option in config["rating"]["options"]:
        for name in config["comparisons"]["rating"]:
            tables.add(
                "rating",
                [
                    {
                        **rows,
                        "option": option,
                        "option_role": config["rating"]["options"][option],
                        "comparison_name": name,
                        "rows_scenario": 0,
                        "rows_with_rating": 0,
                        "rows_without_rating": 0,
                        "rating_wording": config["rating"]["wording"],
                        "tag": NO_TAG,
                        "mean_delta": np.nan,
                        "gain": np.nan,
                        "interval_lower": np.nan,
                        "interval_upper": np.nan,
                        **note,
                    }
                ],
            )
    tables.add(
        "per_station",
        [
            {
                **rows,
                sp.SITE: None,
                "test_rows": 0,
                "delta": np.nan,
                "status": PER_STATION_STATUS,
                **note,
            }
        ],
    )
    tables.add(
        "spacecraft",
        [
            {
                **rows,
                "spacecraft": None,
                "rows": 0,
                "pooled_delta": np.nan,
                "status": SPACECRAFT_STATUS,
                "training_note": "",
                **note,
            }
        ],
    )


def score_scenario(
    item: ScoringInput, frames: dict, scenario: str, index: pd.Index, ctx: dict, tables: Tables
) -> dict:
    settings, amendments, config = ctx["settings"], ctx["amendments"], ctx["config"]
    head = {"target": item.target, **scenario_columns(scenario, config)}
    results = {}
    for learner, frame in frames.items():
        part = frame.loc[index]
        rows = {"learner": learner, **head}
        if part.empty:
            empty_scenario_rows(part, rows, ctx, tables)
            results[learner] = part
            continue
        for model, reference in scoring.model_reference_pairs(settings):
            summary = metrics.skill_summary(part, model, reference, settings, amendments)
            record = merged(rows, scoring.flat(summary))
            tables.add("skill", [record])
            if model in scoring.floor_names(settings):
                tables.add("floors", [record])
        for name in config["comparisons"]["secondary"]:
            model, reference = comparison_pairs(name)
            result = two_level_comparison(part, model, reference, settings, amendments)
            tables.add("secondary", [{**rows, **flat_result(result), "tag": NO_TAG}])
        for option in config["rating"]["options"]:
            column = rating_column(option)
            rated = part[part[column].notna()]
            for name in config["comparisons"]["rating"]:
                model, _ = comparison_pairs(name)
                record = {
                    **rows,
                    "option": option,
                    "option_role": config["rating"]["options"][option],
                    "comparison_name": name,
                    "rows_scenario": int(len(part)),
                    "rows_with_rating": int(len(rated)),
                    "rows_without_rating": int(len(part) - len(rated)),
                    "rating_wording": config["rating"]["wording"],
                    "tag": NO_TAG,
                }
                if rated.empty:
                    tables.add("rating", [record])
                    continue
                result = two_level_comparison(rated, model, column, settings, amendments)
                tables.add("rating", [{**record, **flat_result(result)}])
                tables.add(
                    "group_scores",
                    result["group_scores"].assign(
                        learner=learner, comparison=result["comparison"], option=option, **head
                    ),
                )
        model, reference = scoring.primary_sets(settings)
        stations = oot.per_station_deltas(part, model, reference, settings, amendments)
        tables.add(
            "per_station", stations.assign(learner=learner, status=PER_STATION_STATUS, **head)
        )
        crafts = item.meta.loc[index, ctx["spacecraft"]]
        groups = list(part.groupby(crafts, sort=True, dropna=False))
        counted = sum(len(chosen) for _, chosen in groups)
        if counted != len(part):
            raise ScoringRowsError(
                f"{item.target} {scenario}: spacecraft groups hold {counted} of {len(part)} rows"
            )
        for craft, chosen in groups:
            tables.add(
                "spacecraft",
                [
                    {
                        **rows,
                        "spacecraft": craft,
                        "rows": int(len(chosen)),
                        "pooled_delta": oot.pooled_delta(chosen, model, reference),
                        "status": SPACECRAFT_STATUS,
                        "training_note": ctx["config"]["scoring"]["spacecraft_notes"].get(
                            craft, ""
                        ),
                    }
                ],
            )
        results[learner] = part
    return results


def empty_fchl_result(template: dict, scenario: str) -> dict:
    result = dict(template)
    for key in ("mean_delta", "gain", "interval_lower", "interval_upper"):
        result[key] = np.nan
    result.update(
        {
            "scenario": scenario,
            "blocks": 0,
            "test_rows": 0,
            "included": False,
            "flag_below_min_rows": True,
            "group": None,
            "group_scores": template["group_scores"].iloc[0:0],
            "per_station": template["per_station"].iloc[0:0],
        }
    )
    return result


def fchl_by_scenario(parts: dict, settings: dict, amendments: dict) -> dict:
    oot.check_out_of_time_registration(settings, amendments)
    scenarios = settings["out_of_time_scenarios"]
    if set(parts) != set(scenarios):
        raise oot.ScenarioError(f"scenarios {sorted(parts)} differ from the config {scenarios}")
    filled = {
        scenario: {
            "scenario": scenario,
            "target": label.FCHL,
            **oot.fchl_pooled_bootstrap(parts[scenario], settings, amendments),
        }
        for scenario in scenarios
        if not parts[scenario].empty
    }
    template = next(iter(filled.values()))
    return {
        scenario: filled[scenario] if scenario in filled else empty_fchl_result(template, scenario)
        for scenario in scenarios
    }


def results_by_scenario(parts: dict, target: str, settings: dict, amendments: dict) -> dict:
    if target == label.FCHL and any(part.empty for part in parts.values()):
        return fchl_by_scenario(parts, settings, amendments)
    return oot.out_of_time_by_scenario(parts, target, settings, amendments)


def score_target(item: ScoringInput, ctx: dict, tables: Tables) -> None:
    settings, amendments, config = ctx["settings"], ctx["amendments"], ctx["config"]
    scoring.check_seed_registration(settings)
    scoring.check_alignment(item.data, settings)
    options = list(config["rating"]["options"])
    frames = learner_frames(item, settings, options)
    indexes = scenario_index(item.meta, ctx["scenarios_config"])
    by_learner: dict[str, dict] = {learner: {} for learner in frames}
    for scenario, index in indexes.items():
        parts = score_scenario(item, frames, scenario, index, ctx, tables)
        for learner, part in parts.items():
            by_learner[learner][scenario] = part
        columns = scenario_columns(scenario, config)
        if len(index) == 0:
            tables.add("n_eff", empty_n_eff_rows(item.target, columns, settings))
            if item.target == metrics.TURBIDITY:
                tables.add(
                    "raw_scale_turbidity",
                    [{"target": item.target, **columns, "test_rows": 0, "note": EMPTY_SCENARIO}],
                )
        else:
            chosen = subset(item.data, index)
            tables.add(
                "n_eff",
                scoring.n_eff_table(chosen, settings, ctx["gate_settings"]).assign(**columns),
            )
            if item.target == metrics.TURBIDITY:
                raw = scoring.raw_scale_table(chosen, settings, amendments)
                tables.add("raw_scale_turbidity", raw.assign(note=RAW_SCALE_NOTE, **columns))
        tables.add("counts", count_rows(item, scenario, index, ctx))
    for learner, parts in by_learner.items():
        results = results_by_scenario(parts, item.target, settings, amendments)
        for scenario, result in results.items():
            head = {"target": item.target, "learner": learner, **scenario_columns(scenario, config)}
            record = {
                **head,
                **flat_result(result),
                "tag_learner": learner == config["tag_learner"],
                **empty_note(result["test_rows"]),
            }
            tables.add("results", [record])
            tables.add(
                "group_scores",
                result["group_scores"].assign(comparison=result["comparison"], option="", **head),
            )
        if learner == config["agreement_tag"]["learner"]:
            label_value = ctx["labels"].get(item.target)
            tables.add(
                "agreement",
                agreement_rows(item, results, label_value, settings, amendments, config),
            )


def count_rows(item: ScoringInput, scenario: str, index: pd.Index, ctx: dict) -> list[dict]:
    config, min_rows = ctx["config"], ctx["config"]["min_rows"]
    meta = item.meta.loc[index]
    sizes = meta.groupby(GROUP).size()
    missing = int(meta[ctx["scenarios_config"]["approval"]["column"]].isna().sum())
    record = {
        "target": item.target,
        **scenario_columns(scenario, config),
        "rows": int(len(meta)),
        "groups": int(len(sizes)),
        "groups_included": int((sizes >= min_rows).sum()),
        "groups_below_min_rows": ";".join(str(name) for name in sizes[sizes < min_rows].index),
        "missing_approval_rows": missing,
        **empty_note(len(meta)),
    }
    for year, count in meta[sp.YEAR].value_counts().sort_index().items():
        record[f"rows_{year}"] = int(count)
    return [record]


def rating_rows(item: ScoringInput, ctx: dict) -> list[dict]:
    config = ctx["config"]
    indexes = scenario_index(item.meta, ctx["scenarios_config"])
    rows = []
    for option in config["rating"]["options"]:
        chosen = item.ratings[item.ratings["option"] == option].set_index(sp.ROW_INDEX)
        for scenario, index in indexes.items():
            part = chosen.loc[chosen.index.intersection(index)]
            rated = part[part["rating_status"] == "rated"]
            for site_no, station in part.groupby(sp.SITE, sort=True):
                station_rated = station[station["rating_status"] == "rated"]
                rows.append(
                    {
                        "target": item.target,
                        "option": option,
                        **scenario_columns(scenario, config),
                        sp.SITE: site_no,
                        "rows": int(len(station)),
                        "rows_with_rating": int(len(station_rated)),
                        "rows_without_rating": int(len(station) - len(station_rated)),
                        "extrapolated_rows": int(station_rated["extrapolated"].astype(bool).sum()),
                        "extrapolated_share": float(
                            station_rated["extrapolated"].astype(bool).mean()
                        )
                        if len(station_rated)
                        else np.nan,
                        "rating_wording": config["rating"]["wording"],
                    }
                )
            rows.append(
                {
                    "target": item.target,
                    "option": option,
                    **scenario_columns(scenario, config),
                    sp.SITE: "all",
                    "rows": int(len(part)),
                    "rows_with_rating": int(len(rated)),
                    "rows_without_rating": int(len(part) - len(rated)),
                    "extrapolated_rows": int(rated["extrapolated"].astype(bool).sum()),
                    "extrapolated_share": float(rated["extrapolated"].astype(bool).mean())
                    if len(rated)
                    else np.nan,
                    "rating_wording": config["rating"]["wording"],
                    **empty_note(len(part)),
                }
            )
    return rows


def score_all(
    items: list[ScoringInput], ctx: dict, progress: scoring.Progress | None = None
) -> dict[str, pd.DataFrame]:
    require_labels(items, ctx["labels"])
    tables = Tables()
    for item in items:
        if item.meta.empty:
            tables.add(
                "counts", [{"target": item.target, "rows": 0, "note": "no out-of-time rows"}]
            )
        else:
            score_target(item, ctx, tables)
            tables.add("rating_rows", rating_rows(item, ctx))
        if progress is not None:
            progress.step()
    names = [
        name for name in ctx["config"]["scoring"]["outputs"] if name not in ("index", "provenance")
    ]
    return tables.frames(names, ctx["status"])


def index_table(config: dict, status: dict) -> pd.DataFrame:
    outputs = config["scoring"]["outputs"]
    rows = [
        {
            "reading_order": order,
            "file": outputs[entry["table"]],
            "answers": entry["answers"],
            **status,
        }
        for order, entry in enumerate(config["scoring"]["index"], start=1)
    ]
    return pd.DataFrame(rows)
