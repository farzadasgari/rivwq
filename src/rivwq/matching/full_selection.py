from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.matching import audits, full_funnel
from rivwq.usgs import qc_rules

STAGES = ["all_days", "overpass_days", "valid_scene_days", "matched_days"]


def daily_values(
    tidy: pd.DataFrame, qc_config: dict, level: str, code: str, rule: dict
) -> pd.Series:
    subset = tidy[tidy["parameter_code"] == code]
    if subset.empty:
        return pd.Series(dtype="float64")
    flags = qc_rules.apply_level(subset, qc_config, level)
    kept = subset[~flags["exclude"].to_numpy()]
    if kept.empty:
        return pd.Series(dtype="float64")
    daily = audits.daily_mean(kept["datetime_utc"], kept["value"]).sort_index()
    start = pd.Timestamp(rule["periods"]["gate_start"], tz="UTC")
    end = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    return daily[(daily.index >= start) & (daily.index < end)]


def discharge_class(discharge: pd.Series, edges: list[float]) -> pd.Series:
    if discharge.empty:
        return pd.Series(dtype="float64")
    percentile = discharge.rank(pct=True, method="average")
    return pd.Series(np.digitize(percentile.to_numpy(), edges, right=True), index=discharge.index)


def stage_dates(scenes: pd.DataFrame, matched_dates: pd.Series, rule: dict) -> dict[str, pd.Index]:
    start = pd.Timestamp(rule["periods"]["gate_start"], tz="UTC")
    end = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    in_gate = scenes[(scenes["time_utc"] >= start) & (scenes["time_utc"] < end)]
    overpass = in_gate["time_utc"].dt.floor("D")
    valid = in_gate.loc[in_gate["scene_status"] == full_funnel.VALID, "time_utc"].dt.floor("D")
    return {
        "overpass_days": pd.Index(overpass.drop_duplicates()),
        "valid_scene_days": pd.Index(valid.drop_duplicates()),
        "matched_days": pd.Index(matched_dates.drop_duplicates()),
    }


def standardized_difference(stage: pd.Series, reference: pd.Series) -> float:
    if len(stage) < 2 or len(reference) < 2:
        return np.nan
    pooled = np.sqrt((stage.var(ddof=1) + reference.var(ddof=1)) / 2.0)
    if pooled == 0 or np.isnan(pooled):
        return np.nan
    return float((stage.mean() - reference.mean()) / pooled)


def stage_frame(
    values: pd.Series, dates: pd.Index, classes: pd.Series, reference: pd.Series
) -> pd.DataFrame:
    chosen = values.reindex(dates)
    frame = pd.DataFrame({"value": chosen})
    frame["without_value"] = frame["value"].isna()
    frame["discharge_class"] = classes.reindex(frame.index)
    frame["month"] = frame.index.month
    spread = reference.std(ddof=1)
    frame["z"] = (frame["value"] - reference.mean()) / spread if spread else np.nan
    log_reference = np.log1p(reference.clip(lower=0))
    log_spread = log_reference.std(ddof=1)
    log_value = np.log1p(frame["value"].clip(lower=0))
    frame["log_z"] = (log_value - log_reference.mean()) / log_spread if log_spread else np.nan
    return frame


def stage_summary(
    frame: pd.DataFrame, reference_frame: pd.DataFrame, settings: dict, threshold: float | None
) -> dict:
    present = frame[~frame["without_value"]]
    row = {"days": len(present), "days_without_value": int(frame["without_value"].sum())}
    for level in settings["quantile_levels"]:
        key = f"q{int(round(level * 100)):02d}"
        row[key] = float(present["value"].quantile(level)) if len(present) else np.nan
    row["mean"] = float(present["value"].mean()) if len(present) else np.nan
    row["share_above_threshold"] = (
        float((present["value"] > threshold).mean())
        if threshold is not None and len(present)
        else np.nan
    )
    for season, months in settings["seasons"].items():
        row[f"season_{season}"] = (
            float(present["month"].isin(months).mean()) if len(present) else np.nan
        )
    classes = present["discharge_class"]
    edges = len(settings["discharge_class_edges"])
    for index in range(edges + 1):
        row[f"discharge_class_{index + 1}"] = (
            float((classes == index).sum() / len(present)) if len(present) else np.nan
        )
    row["discharge_class_missing"] = float(classes.isna().mean()) if len(present) else np.nan
    reference = reference_frame[~reference_frame["without_value"]]
    row["smd"] = standardized_difference(present["z"], reference["z"])
    row["smd_log"] = standardized_difference(present["log_z"], reference["log_z"])
    return row


def selection_rows(
    site: dict,
    target: str,
    values: pd.Series,
    discharge: pd.Series,
    dates_by_stage: dict[str, pd.Index],
    settings: dict,
    threshold: float | None,
) -> tuple[list[dict], dict[str, pd.DataFrame]]:
    classes = discharge_class(discharge, settings["discharge_class_edges"])
    all_dates = values.index
    frames = {"all_days": stage_frame(values, all_dates, classes, values)}
    for stage, dates in dates_by_stage.items():
        frames[stage] = stage_frame(values, dates, classes, values)
    rows = []
    for stage in STAGES:
        summary = stage_summary(frames[stage], frames["all_days"], settings, threshold)
        rows.append(
            {
                "site_no": site["site_no"],
                "site_layer": site["layer"],
                "cv_group": site["cv_group"],
                "target": target,
                "stage": stage,
                **summary,
            }
        )
    return rows, frames


def pooled_rows(
    frames_by_site: dict[str, dict[str, pd.DataFrame]],
    target: str,
    settings: dict,
    threshold: float | None,
) -> list[dict]:
    rows = []
    reference = pd.concat([frames["all_days"] for frames in frames_by_site.values()])
    for stage in STAGES:
        stacked = pd.concat([frames[stage] for frames in frames_by_site.values()])
        pooled = stacked.assign(value=stacked["z"])
        pooled_reference = reference.assign(value=reference["z"])
        summary = stage_summary(pooled, pooled_reference, settings, None)
        raw_values = _raw_values(frames_by_site, stage)
        raw_share = (
            float((raw_values > threshold).mean())
            if threshold is not None and len(raw_values)
            else np.nan
        )
        summary["share_above_threshold"] = raw_share
        rows.append(
            {
                "site_no": "pooled_core_zscore",
                "site_layer": "core",
                "cv_group": "all",
                "target": target,
                "stage": stage,
                **summary,
            }
        )
    return rows


def _raw_values(frames_by_site: dict[str, dict[str, pd.DataFrame]], stage: str) -> pd.Series:
    values = pd.concat([frames[stage]["value"] for frames in frames_by_site.values()])
    return values.dropna()


def pixel_loss_by_decile(
    scenes: pd.DataFrame, turbidity: pd.Series, bins: int, rule: dict
) -> pd.DataFrame:
    start = pd.Timestamp(rule["periods"]["gate_start"], tz="UTC")
    end = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    in_gate = scenes[(scenes["time_utc"] >= start) & (scenes["time_utc"] < end)].copy()
    in_gate["turbidity_day"] = turbidity.reindex(in_gate["time_utc"].dt.floor("D")).to_numpy()
    in_gate = in_gate.dropna(subset=["turbidity_day"])
    if in_gate.empty or turbidity.empty:
        return pd.DataFrame()
    edges = np.quantile(turbidity.to_numpy(), np.linspace(0.0, 1.0, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    in_gate["decile"] = (
        np.digitize(in_gate["turbidity_day"].to_numpy(), edges[1:-1], right=True) + 1
    )
    zero_valid = in_gate["valid_count"].fillna(0) == 0
    valid = in_gate["scene_status"] == full_funnel.VALID
    grouped = in_gate.assign(zero_valid=zero_valid, valid=valid).groupby("decile", sort=True)
    result = grouped.agg(
        scenes=("system_index", "size"),
        scenes_zero_valid_pixels=("zero_valid", "sum"),
        scenes_valid=("valid", "sum"),
        median_valid_fraction=("valid_fraction", "median"),
    ).reset_index()
    result["scenes_below_minimum_share"] = (
        result["scenes"] - result["scenes_zero_valid_pixels"] - result["scenes_valid"]
    )
    return result
