from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import ladder_scoring as ls
from rivwq.validation import metrics, scoring

CONVENTIONAL_METRICS = "conventional_metrics"
POOLED = "pooled"
ALL_GROUPS = "all"
LOG10 = metrics.LOG10
RAW = "raw"
METRIC_NAMES = ["rmse", "mae", "r_squared"]


class ConventionalConfigError(ValueError):
    pass


def check_conventional(config: dict, settings: dict) -> None:
    conventional = config["conventional"]
    problems = []
    if conventional["metrics"] != METRIC_NAMES:
        problems.append(f"metrics {conventional['metrics']} are not {METRIC_NAMES}")
    if conventional["levels"] != [POOLED, ls.GROUP]:
        problems.append(f"levels {conventional['levels']} are not {[POOLED, ls.GROUP]}")
    if not set(conventional["schemes"]) <= set(config["schemes"]):
        problems.append("conventional schemes must be configured schemes")
    if not set(conventional["sets"]) <= set(ls.all_sets(config)):
        problems.append("conventional sets must be configured sets")
    for target, scales in conventional["scales"].items():
        model_scale = settings["targets"][target]["scale"]
        if model_scale not in scales:
            problems.append(f"{target}: the model scale {model_scale} must be listed")
        if not set(scales) <= {LOG10, RAW}:
            problems.append(f"{target}: scales {scales} must be log10 or raw")
    if problems:
        raise ConventionalConfigError("; ".join(problems))


def observed_and_predicted(
    data: ls.LadderTarget, by_seed: pd.DataFrame, scale: str, settings: dict
) -> tuple[pd.Series, pd.DataFrame]:
    model_scale = settings["targets"][data.target]["scale"]
    if scale == model_scale:
        return data.rows[ls.OBSERVED], by_seed
    if scale == RAW and model_scale == LOG10:
        return data.rows[ls.OBSERVED_RAW], 10.0**by_seed
    raise ConventionalConfigError(f"{data.target}: no rule for scale {scale}")


def per_row_errors(observed: pd.Series, predicted: pd.DataFrame) -> pd.DataFrame:
    errors = predicted.sub(observed, axis=0)
    return pd.DataFrame(
        {
            "observed": observed,
            "squared_error": errors.pow(2).mean(axis=1),
            "absolute_error": errors.abs().mean(axis=1),
        }
    )


def summary_metrics(errors: pd.DataFrame, ddof: int) -> dict:
    mse = float(errors["squared_error"].mean())
    variance = float(np.var(errors["observed"].to_numpy(dtype=float), ddof=ddof))
    return {
        "test_rows": len(errors),
        "rmse": float(np.sqrt(mse)),
        "mae": float(errors["absolute_error"].mean()),
        "r_squared": float(1.0 - mse / variance) if variance > 0 else float("nan"),
        "variance_observed": variance,
    }


def level_rows(errors: pd.DataFrame, groups: pd.Series, ddof: int, min_rows: int) -> list[dict]:
    rows = [{"level": POOLED, ls.GROUP: ALL_GROUPS, **summary_metrics(errors, ddof)}]
    for name, part in errors.groupby(groups, sort=True):
        rows.append({"level": ls.GROUP, ls.GROUP: name, **summary_metrics(part, ddof)})
    for row in rows:
        row["flag_below_min_rows"] = row["test_rows"] < min_rows
    return rows


def scale_name(config: dict, target: str, scale: str) -> str:
    names = config["conventional"]["scale_names"]
    if scale == LOG10:
        return names[LOG10]
    return names[RAW][target]


def note(config: dict, target: str, scale: str, settings: dict) -> str:
    if scale == RAW and settings["targets"][target]["scale"] == LOG10:
        return config["conventional"]["raw_scale_note"]
    return ""


def seed_summary_rows(table: pd.DataFrame) -> pd.DataFrame:
    seeded = table[table["split_seed"].notna()]
    keys = ["target", "learner", "scheme", "model", "scale", "scale_name", "level", ls.GROUP]
    parts = []
    for values, part in seeded.groupby(keys, sort=True):
        entry = dict(zip(keys, values, strict=True))
        first = part.iloc[0]
        for name in (ls.MEAN, ls.MIN, ls.MAX):
            summary = getattr(part[METRIC_NAMES], name)()
            parts.append(
                {
                    **entry,
                    ls.SPLIT_SEED_SUMMARY: name,
                    "test_rows": int(first["test_rows"]),
                    **summary.to_dict(),
                    "flag_below_min_rows": bool(first["flag_below_min_rows"]),
                    "note": first["note"],
                }
            )
    return pd.DataFrame(parts)


def conventional_target(
    data: ls.LadderTarget, config: dict, settings: dict, amendments: dict
) -> pd.DataFrame:
    conventional = config["conventional"]
    ddof = int(conventional["variance_ddof"])
    min_rows = metrics.min_rows(settings, amendments)
    rows = []
    for scheme in conventional["schemes"]:
        for key in ls.scheme_keys(config, scheme):
            predictions = data.schemes[key]
            for learner in config["learners"]:
                for model in conventional["sets"]:
                    by_seed = predictions.models[(learner, model)]
                    for scale in conventional["scales"][data.target]:
                        observed, predicted = observed_and_predicted(data, by_seed, scale, settings)
                        errors = per_row_errors(observed, predicted)
                        common = {
                            **ls.row_labels(data.target, learner, key),
                            "model": model,
                            "scale": scale,
                            "scale_name": scale_name(config, data.target, scale),
                            "note": note(config, data.target, scale, settings),
                        }
                        summary = ls.SINGLE_SPLIT if key[1] is None else f"split_seed_{key[1]}"
                        for row in level_rows(errors, data.rows[ls.GROUP], ddof, min_rows):
                            rows.append({**common, ls.SPLIT_SEED_SUMMARY: summary, **row})
    table = pd.DataFrame(rows)
    return pd.concat([table, seed_summary_rows(table)], ignore_index=True)


def conventional_table(
    datas: list[ls.LadderTarget], config: dict, settings: dict, amendments: dict
) -> pd.DataFrame:
    check_conventional(config, settings)
    parts = []
    with scoring.Progress("conventional metrics", len(datas)) as progress:
        for data in datas:
            parts.append(conventional_target(data, config, settings, amendments))
            progress.step()
    return ls.labelled(pd.concat(parts, ignore_index=True), config)
