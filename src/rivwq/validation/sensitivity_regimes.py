from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import inference, metrics, scoring
from rivwq.validation import sensitivity_scoring as ss

LOG_ERROR = "log_error"
BIAS = "bias"
DELTA = "delta"
REPLICATE_STATISTICS = ["log_error_Full", "log_error_R", "delta", "bias_Full", "bias_R"]
SUMS = ["rows", "sse_model", "sse_reference", "signed_model", "signed_reference"]


def row_errors(data: ss.ScenarioData, learner: str, model: str, reference: str) -> pd.DataFrame:
    observed = data.rows[ss.OBSERVED]
    frame = pd.DataFrame(
        {
            ss.GROUP: data.rows[ss.GROUP].astype(str).to_numpy(),
            "observed_raw": data.rows[ss.OBSERVED_RAW].to_numpy(dtype=float),
        },
        index=data.rows.index,
    )
    for side, name in (("model", model), ("reference", reference)):
        by_seed = data.models[(learner, name)]
        frame[f"sse_{side}"] = scoring.squared_errors(observed, by_seed)
        frame[f"signed_{side}"] = by_seed.sub(observed, axis=0).mean(axis=1)
    frame["rows"] = 1
    return frame


def threshold_edges(threshold: float) -> np.ndarray:
    return np.array([-np.inf, float(threshold), np.inf])


def side_labels(observed_raw: pd.Series, config: dict) -> pd.Series:
    regimes = config["regimes"]
    numbers = metrics.assign_bins(observed_raw, threshold_edges(regimes["threshold_fnu"]))
    return pd.Series(np.asarray(regimes["sides"])[numbers], index=observed_raw.index)


def statistics_from_sums(sums: np.ndarray) -> dict[str, np.ndarray]:
    rows = sums[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        log_model = sums[..., 1] / rows
        log_reference = sums[..., 2] / rows
        return {
            "log_error_Full": log_model,
            "log_error_R": log_reference,
            "delta": metrics.log_mse_difference(log_model, log_reference),
            "bias_Full": sums[..., 3] / rows,
            "bias_R": sums[..., 4] / rows,
        }


def group_sums(part: pd.DataFrame, groups: list[str]) -> np.ndarray:
    sums = part.groupby(ss.GROUP, sort=True)[SUMS].sum()
    return sums.reindex(groups, fill_value=0.0).to_numpy(dtype=float)


def bootstrap_draws(groups: int, settings: dict) -> np.ndarray:
    boot = inference.bootstrap_settings(settings)
    rng = np.random.default_rng(boot["seed"])
    return rng.integers(0, groups, size=(boot["resamples"], groups))


def replicate_summary(per_group: np.ndarray, settings: dict) -> dict:
    draws = bootstrap_draws(len(per_group), settings)
    sums = per_group[draws].sum(axis=1)
    rows = sums[:, 0]
    keep = rows > 0
    values = statistics_from_sums(sums)
    level = inference.bootstrap_settings(settings)["confidence_level"]
    result = {
        "replicates": int(len(rows)),
        "dropped_replicates": int((~keep).sum()),
        "replicate_rows_minimum": int(rows.min()),
        "replicate_rows_5th_percentile": float(np.quantile(rows, 0.05)),
    }
    for name in REPLICATE_STATISTICS:
        lower, upper = (np.nan, np.nan)
        if keep.any():
            lower, upper = inference.percentile_interval(values[name][keep], level)
        result[f"{name}_interval_lower"] = lower
        result[f"{name}_interval_upper"] = upper
    return result


def point_values(part: pd.DataFrame) -> dict:
    total = part[SUMS].sum().to_numpy(dtype=float)
    values = statistics_from_sums(total)
    return {name: float(values[name]) for name in REPLICATE_STATISTICS}


def empty_values() -> dict:
    return dict.fromkeys(REPLICATE_STATISTICS, np.nan)


def side_rows(data: ss.ScenarioData, learner: str, context: dict) -> list[dict]:
    config, settings = context["config"], context["settings"]
    regimes = config["regimes"]
    model, reference = regimes["sets"]
    errors = row_errors(data, learner, model, reference)
    sides = side_labels(errors["observed_raw"], config)
    groups = sorted(errors[ss.GROUP].unique())
    minimum = regimes["min_rows_per_side"]
    rows = []
    for side in regimes["sides"]:
        part = errors[sides == side]
        included = len(part) >= minimum
        record = {
            "target": data.target,
            "learner": learner,
            "side": side,
            "threshold_fnu": regimes["threshold_fnu"],
            "at_threshold": regimes["at_threshold"],
            "model": model,
            "reference": reference,
            "rows": int(len(part)),
            "rows_at_threshold": int((part["observed_raw"] == regimes["threshold_fnu"]).sum()),
            "groups_with_rows": int(part[ss.GROUP].nunique()),
            "groups_resampled": len(groups),
            "min_rows": minimum,
            "included": included,
            "flag_below_min_rows": not included,
        }
        if included:
            record.update(point_values(part))
            record.update(replicate_summary(group_sums(part, groups), settings))
        else:
            record.update(empty_values())
        rows.append(record)
    return rows


def decile_rows(data: ss.ScenarioData, learner: str, context: dict) -> list[dict]:
    config, settings = context["config"], context["settings"]
    regimes = config["regimes"]
    model, reference = regimes["sets"]
    errors = row_errors(data, learner, model, reference)
    edges = metrics.decile_edges(errors["observed_raw"], settings)
    bins = metrics.assign_bins(errors["observed_raw"], edges)
    minimum = regimes["deciles"]["min_rows_per_bin"]
    rows = []
    for number in range(len(edges) - 1):
        part = errors[bins == number]
        included = len(part) >= minimum
        record = {
            "target": data.target,
            "learner": learner,
            "decile": number + 1,
            "edge_lower_fnu": float(edges[number]),
            "edge_upper_fnu": float(edges[number + 1]),
            "model": model,
            "reference": reference,
            "rows": int(len(part)),
            "min_rows": minimum,
            "included": included,
            "flag_below_min_rows": not included,
            "interval": regimes["deciles"]["interval"],
        }
        record.update(point_values(part) if included else empty_values())
        rows.append(record)
    return rows


def regime_tables(headlines: dict[str, ss.ScenarioData], context: dict) -> dict[str, pd.DataFrame]:
    config = context["config"]
    data = headlines[config["regimes"]["target"]]
    sides, deciles = [], []
    for learner in config["learners"]:
        sides += side_rows(data, learner, context)
        deciles += decile_rows(data, learner, context)
    return {"regimes": pd.DataFrame(sides), "regime_deciles": pd.DataFrame(deciles)}
