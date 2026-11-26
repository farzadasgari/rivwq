from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import ext_inputs as ei
from rivwq.validation import ext_oot_inputs as eo
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring

GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
OBSERVED_RAW = scoring.OBSERVED_RAW
AT_OR_ABOVE = "at_or_above"
BELOW = "below"
LOG10_RULE = "prediction_at_or_above_log10_threshold"
BELOW_RULE = "prediction_below_threshold"
METRICS = ("hit_rate", "false_alarm_ratio", "auc")
RATING_LEARNER = "none"
RATING_MODEL = "rating_A"
PACKAGE = "e3"
OUT_OF_TIME_PACKAGE = "e3_oot"
ROW_SET = "row_set"
SCENARIO_ROWS = "scenario_rows"
RATED_ROWS = "rows_with_rating"
EVENT_COLUMNS = [
    "target",
    "threshold",
    "unit",
    GROUP,
    "test_rows",
    "events",
    "non_events",
    "evaluable",
]
SCORE_COLUMNS = [
    "target",
    "threshold",
    "learner",
    "model",
    GROUP,
    "test_rows",
    "events",
    *[
        f"{metric}{suffix}"
        for metric in METRICS
        for suffix in ("", "_seeds_averaged", "_not_defined_seeds")
    ],
]
SUMMARY_COLUMNS = [
    "target",
    "threshold",
    "learner",
    "comparison",
    "first",
    "second",
    "metric",
    "evaluable_groups",
    "groups_used",
    "groups_not_defined",
    "macro_first",
    "macro_second",
    "difference",
    "groups_first_higher",
    "groups",
]
OOT_EVENT_COLUMNS = [ROW_SET, *EVENT_COLUMNS, "rows_without_rating"]
OOT_SCORE_COLUMNS = [ROW_SET, *SCORE_COLUMNS]
OOT_SUMMARY_COLUMNS = [ROW_SET, *SUMMARY_COLUMNS]


class EventRuleError(ValueError):
    pass


def thresholds(config: dict, target: str) -> list[float]:
    return [float(value) for value in config["e3"]["thresholds"][target]["values"]]


def observed_events(observed_raw, target: str, threshold: float, config: dict) -> np.ndarray:
    rule = config["e3"]["thresholds"][target]["observed_event"]
    values = np.asarray(observed_raw, dtype=float)
    if rule == AT_OR_ABOVE:
        return values >= threshold
    if rule == BELOW:
        return values < threshold
    raise EventRuleError(f"unknown observed event rule {rule}")


def predicted_events(prediction, target: str, threshold: float, config: dict, settings: dict):
    rule = config["e3"]["thresholds"][target]["prediction_event"]
    scale = settings["targets"][target]["scale"]
    values = np.asarray(prediction, dtype=float)
    if rule == LOG10_RULE and scale == "log10":
        return values >= np.log10(threshold)
    if rule == BELOW_RULE and scale == "raw":
        return values < threshold
    raise EventRuleError(f"rule {rule} does not fit the {scale} scale of {target}")


def event_score(prediction, target: str, config: dict) -> np.ndarray:
    values = np.asarray(prediction, dtype=float)
    if config["e3"]["thresholds"][target]["observed_event"] == BELOW:
        return -values
    return values


def confusion(observed: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    observed, predicted = np.asarray(observed, bool), np.asarray(predicted, bool)
    return {
        "tp": int(np.sum(observed & predicted)),
        "fp": int(np.sum(~observed & predicted)),
        "fn": int(np.sum(observed & ~predicted)),
        "tn": int(np.sum(~observed & ~predicted)),
    }


def hit_rate(counts: dict) -> float:
    found = counts["tp"] + counts["fn"]
    return counts["tp"] / found if found else float("nan")


def false_alarm_ratio(counts: dict) -> float:
    flagged = counts["tp"] + counts["fp"]
    return counts["fp"] / flagged if flagged else float("nan")


def auc_by_ranks(score, observed) -> float:
    observed = np.asarray(observed, bool)
    positives, negatives = int(observed.sum()), int((~observed).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = pd.Series(np.asarray(score, dtype=float)).rank(method="average").to_numpy()
    return float(
        (ranks[observed].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    )


def evaluable(rows: int, events: int, config: dict, min_rows: int) -> bool:
    e3 = config["e3"]
    return rows >= min_rows and events >= e3["min_events"] and rows - events >= e3["min_non_events"]


def seed_metrics(observed: np.ndarray, prediction, target, threshold, ctx) -> dict[str, float]:
    predicted = predicted_events(prediction, target, threshold, ctx.config, ctx.settings())
    counts = confusion(observed, predicted)
    return {
        "hit_rate": hit_rate(counts),
        "false_alarm_ratio": false_alarm_ratio(counts),
        "auc": auc_by_ranks(event_score(prediction, target, ctx.config), observed),
    }


def averaged(per_seed: list[dict]) -> dict:
    result = {}
    for metric in METRICS:
        values = np.array([item[metric] for item in per_seed], dtype=float)
        defined = values[~np.isnan(values)]
        result[metric] = float(defined.mean()) if len(defined) else float("nan")
        result[f"{metric}_seeds_averaged"] = int(len(defined))
        result[f"{metric}_not_defined_seeds"] = int(len(values) - len(defined))
    return result


def model_scores(observed, by_seed: pd.DataFrame, target, threshold, ctx) -> dict:
    per_seed = [
        seed_metrics(observed, by_seed[seed].to_numpy(), target, threshold, ctx)
        for seed in by_seed.columns
    ]
    return averaged(per_seed)


def events_rows(
    rows: pd.DataFrame, target: str, ctx: ei.Context, minimum: int, groups=None
) -> list[dict]:
    names = sorted(rows[GROUP].unique()) if groups is None else list(groups)
    found = []
    for threshold in thresholds(ctx.config, target):
        events = pd.Series(
            observed_events(rows[OBSERVED_RAW], target, threshold, ctx.config), index=rows.index
        )
        for group in names:
            chosen = events[rows[GROUP] == group]
            count, size = int(chosen.sum()), len(chosen)
            found.append(
                {
                    "target": target,
                    "threshold": threshold,
                    "unit": ctx.config["e3"]["thresholds"][target]["unit"],
                    GROUP: group,
                    "test_rows": size,
                    "events": count,
                    "non_events": size - count,
                    "evaluable": evaluable(size, count, ctx.config, minimum),
                }
            )
    return found


def score_rows(rows, models: dict, target: str, ctx, events: pd.DataFrame) -> list[dict]:
    found = []
    usable = events[events["evaluable"]]
    for _, entry in usable.iterrows():
        group, threshold = entry[GROUP], entry["threshold"]
        part = rows[rows[GROUP] == group]
        observed = observed_events(part[OBSERVED_RAW], target, threshold, ctx.config)
        for (learner, model), wide in models.items():
            scores = model_scores(observed, wide.loc[part.index], target, threshold, ctx)
            found.append(
                {
                    "target": target,
                    "threshold": threshold,
                    "learner": learner,
                    "model": model,
                    GROUP: group,
                    "test_rows": len(part),
                    "events": int(observed.sum()),
                    **scores,
                }
            )
    return found


def macro_values(defined: pd.DataFrame) -> dict[str, float]:
    if defined.empty:
        return {"macro_first": np.nan, "macro_second": np.nan, "difference": np.nan}
    return {
        "macro_first": float(defined["first"].mean()),
        "macro_second": float(defined["second"].mean()),
        "difference": float((defined["first"] - defined["second"]).mean()),
    }


def summary_rows(scores: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> list[dict]:
    found = []
    if scores.empty:
        return found
    for (target, threshold), part in scores.groupby(["target", "threshold"], sort=True):
        for learner, first, second in pairs:
            left = part[
                (part["model"] == first) & (part["learner"].isin([learner, RATING_LEARNER]))
            ]
            right = part[
                (part["model"] == second) & (part["learner"].isin([learner, RATING_LEARNER]))
            ]
            left, right = left.set_index(GROUP), right.set_index(GROUP)
            for metric in METRICS:
                joined = pd.concat([left[metric], right[metric]], axis=1, keys=["first", "second"])
                defined = joined.dropna()
                found.append(
                    {
                        "target": target,
                        "threshold": threshold,
                        "learner": learner,
                        "comparison": f"{first}_vs_{second}",
                        "first": first,
                        "second": second,
                        "metric": metric,
                        "evaluable_groups": int(len(joined)),
                        "groups_used": int(len(defined)),
                        "groups_not_defined": int(len(joined) - len(defined)),
                        **macro_values(defined),
                        "groups_first_higher": int((defined["first"] > defined["second"]).sum()),
                        "groups": scoring.joined(list(defined.index)),
                    }
                )
    return found


def target_models(ctx: ei.Context, target: str, progress) -> tuple[pd.DataFrame, dict]:
    raw = ei.raw_values(ctx)
    parts = []
    pieces: dict = {}
    for fold in ei.headline_folds(ctx, target):
        data = ei.load_fold(ctx, ei.fold_unit(ctx, rp.HEADLINE, target, fold))
        (rows,) = data.folds
        frame = ei.held_out_frame(data, rows.test, raw)
        for learner in ctx.learners():
            for name in ctx.config["e3"]["comparison"]:
                unit = ei.comparator_unit(ctx, rp.HEADLINE, target, learner, name, fold)
                wide = ei.unit_predictions(ctx, ctx.paths.models_run_dir, unit, frame, True)
                pieces.setdefault((learner, name), []).append(wide)
        parts.append(frame)
        progress.step()
    rows = pd.concat(parts, ignore_index=True)
    models = {key: pd.concat(values, ignore_index=True) for key, values in pieces.items()}
    return rows, models


def comparison_triples(ctx: ei.Context) -> list[tuple[str, str, str]]:
    first, second = ctx.config["e3"]["comparison"]
    return [(learner, first, second) for learner in ctx.learners()]


def tables_from(events, scores, summary, ctx: ei.Context, out_of_time: bool) -> dict:
    if out_of_time:
        columns = (OOT_EVENT_COLUMNS, OOT_SUMMARY_COLUMNS, OOT_SCORE_COLUMNS)
    else:
        columns = (EVENT_COLUMNS, SUMMARY_COLUMNS, SCORE_COLUMNS)
    tables = {
        "events": pd.DataFrame(events, columns=columns[0]),
        "summary": pd.DataFrame(summary, columns=columns[1]),
        "scores": pd.DataFrame(scores, columns=columns[2]),
    }
    return {name: ei.with_status(frame, ctx.config, out_of_time) for name, frame in tables.items()}


def e3_tables(ctx: ei.Context) -> dict[str, pd.DataFrame]:
    minimum = ctx.values["validation"]["min_rows"]
    found = {"events": [], "scores": []}
    total = sum(len(ei.headline_folds(ctx, target)) for target in ctx.config["e3"]["targets"])
    with scoring.Progress("e3 folds", total) as progress:
        for target in ctx.config["e3"]["targets"]:
            rows, models = target_models(ctx, target, progress)
            events = events_rows(rows, target, ctx, minimum)
            found["events"] += events
            found["scores"] += score_rows(rows, models, target, ctx, pd.DataFrame(events))
    scores = pd.DataFrame(found["scores"], columns=SCORE_COLUMNS)
    summary = summary_rows(scores, comparison_triples(ctx))
    return tables_from(found["events"], found["scores"], summary, ctx, False)


def oot_pairs(ctx: ei.Context) -> dict[str, list[tuple[str, str, str]]]:
    first, second = ctx.config["e3"]["comparison"]
    return {
        SCENARIO_ROWS: [(learner, first, second) for learner in ctx.learners()],
        RATED_ROWS: [
            (learner, name, RATING_MODEL) for learner in ctx.learners() for name in (first, second)
        ],
    }


def unrated_counts(rows: pd.DataFrame, rated: pd.DataFrame) -> dict[str, int]:
    total = rows.groupby(GROUP).size()
    with_rating = rated.groupby(GROUP).size().reindex(total.index, fill_value=0)
    return {str(group): int(count) for group, count in (total - with_rating).items()}


def oot_row_sets(ctx: ei.Context, target: str, rows: pd.DataFrame) -> dict:
    models = {
        (learner, name): eo.unit_predictions(ctx, OUT_OF_TIME_PACKAGE, target, learner, name, rows)
        for learner in ctx.learners()
        for name in ctx.config["e3"]["comparison"]
    }
    rating = eo.rating_predictions(ctx, OUT_OF_TIME_PACKAGE, target, rows)
    rated = rows[rating.notna()]
    with_rating = {key: wide.loc[rated.index] for key, wide in models.items()}
    with_rating[(RATING_LEARNER, RATING_MODEL)] = rating.loc[rated.index].to_frame(name=0)
    return {SCENARIO_ROWS: (rows, models), RATED_ROWS: (rated, with_rating)}


def oot_summary(scores: pd.DataFrame, ctx: ei.Context) -> list[dict]:
    found = []
    for row_set, pairs in oot_pairs(ctx).items():
        part = scores[scores[ROW_SET] == row_set]
        found += [{ROW_SET: row_set, **entry} for entry in summary_rows(part, pairs)]
    return found


def e3_oot_tables(ctx: ei.Context) -> dict[str, pd.DataFrame]:
    minimum = ctx.values["validation"]["min_rows"]
    rows_all = eo.scenario_rows(ctx, OUT_OF_TIME_PACKAGE)
    found = {"events": [], "scores": []}
    with scoring.Progress("e3 out-of-time targets", len(ctx.config["e3"]["targets"])) as progress:
        for target in ctx.config["e3"]["targets"]:
            rows = eo.target_rows(rows_all, target)
            row_sets = oot_row_sets(ctx, target, rows)
            unrated = unrated_counts(rows, row_sets[RATED_ROWS][0])
            groups = sorted(rows[GROUP].unique())
            for row_set, (part, models) in row_sets.items():
                events = events_rows(part, target, ctx, minimum, groups)
                for entry in events:
                    entry.update({ROW_SET: row_set, "rows_without_rating": unrated[entry[GROUP]]})
                scores = score_rows(part, models, target, ctx, pd.DataFrame(events))
                found["events"] += events
                found["scores"] += [{ROW_SET: row_set, **entry} for entry in scores]
            progress.step()
    scores = pd.DataFrame(found["scores"], columns=OOT_SCORE_COLUMNS)
    tables = tables_from(found["events"], found["scores"], oot_summary(scores, ctx), ctx, True)
    tables["events"]["scenario"] = ctx.config["e3"]["out_of_time"]["scenario"]
    return tables
