from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.matching import readings, windows
from rivwq.usgs import qc_rules

NO_QC = "none"
VALID = "valid"
NO_PRIMARY_ROW = "no_primary_roi_row"
NO_WATER = "no_water_pixels"
NO_CLOUD_SCORE = "no_cloud_score"
NO_VALID_PIXELS = "no_valid_pixels"
BELOW_SHARE = "below_minimum_valid_share"
NO_READING = "no_reading_in_window"
UNATTRIBUTED = "unattributed"
HEADLINE_COLUMNS = [
    "system_index",
    "total_count",
    "valid_count",
    "valid_fraction",
    "has_cloud_score",
]
PERIODS = ["gate", "sealed"]


def headline_scenes(gee: pd.DataFrame, primary: dict, valid_rule: dict) -> pd.DataFrame:
    scenes = gee.drop_duplicates("system_index")[["system_index", "time_utc"]]
    chosen = (
        (gee["roi"] == primary["roi"])
        & (gee["erosion_px"] == primary["erosion_px"])
        & (gee["cloud_variant"] == primary["cloud_variant"])
    )
    merged = scenes.merge(gee.loc[chosen, HEADLINE_COLUMNS], on="system_index", how="left")
    merged = merged.sort_values(["time_utc", "system_index"], kind="stable").reset_index(drop=True)
    merged["scene_status"] = scene_status(merged, valid_rule)
    return merged


def scene_status(scenes: pd.DataFrame, valid_rule: dict) -> pd.Series:
    valid = primary_module.valid_scene_mask(
        scenes.fillna({"valid_count": 0, "valid_fraction": 0}), valid_rule
    )
    conditions = [
        scenes["total_count"].isna(),
        valid,
        scenes["total_count"] == 0,
        ~scenes["has_cloud_score"].fillna(False).astype(bool),
        scenes["valid_count"] == 0,
    ]
    names = [NO_PRIMARY_ROW, VALID, NO_WATER, NO_CLOUD_SCORE, NO_VALID_PIXELS]
    return pd.Series(np.select(conditions, names, default=BELOW_SHARE), index=scenes.index)


def with_no_qc_level(qc_config: dict) -> dict:
    return {**qc_config, "levels": {**qc_config["levels"], NO_QC: []}}


def nearest_matches(
    tidy: pd.DataFrame, config: dict, qc_config: dict, level: str, code: str, scene_times: pd.Series
) -> pd.DataFrame:
    series = readings.build_series(tidy, config, qc_config, level, code)
    matched = windows.match_parameter(series, scene_times, config)
    nearest = matched[matched["variant"] == windows.NEAREST]
    return nearest.set_index("scene_pos").reindex(range(len(scene_times)))


def reading_reasons(tidy: pd.DataFrame, qc_config: dict, level: str, code: str) -> pd.DataFrame:
    selected = tidy[tidy["parameter_code"] == code]
    flags = qc_rules.apply_level(selected, qc_config, level)
    order = list(qc_config["levels"][level])
    rank = np.full(len(flags), len(order), dtype="int64")
    for position in reversed(range(len(order))):
        rank[flags[order[position]].to_numpy()] = position
    seconds = np.rint(
        readings.to_ns(selected["datetime_utc"]) / primary_module.NANOSECONDS_PER_SECOND
    )
    frame = pd.DataFrame(
        {
            "sensor_id": selected["sensor_id"].to_numpy(),
            "reading_second": seconds.astype("int64"),
            "rank": rank,
        }
    )
    best = frame.groupby(["sensor_id", "reading_second"], sort=False)["rank"].min().reset_index()
    names = np.array([*order, UNATTRIBUTED])
    best["reason"] = names[best["rank"].to_numpy()]
    return best[["sensor_id", "reading_second", "reason"]]


def lost_reasons(
    scenes: pd.DataFrame,
    pre: pd.DataFrame,
    lost: np.ndarray,
    reasons: pd.DataFrame,
    per_minute: int,
) -> pd.Series:
    result = pd.Series(UNATTRIBUTED, index=scenes.index, dtype="object")
    if not lost.any():
        return result
    probe = scenes.loc[lost, ["time_utc"]].copy()
    probe["dt_min"] = pre.loc[lost, "dt_min"].to_numpy()
    probe["sensor_id"] = pre.loc[lost, "sensor_id"].to_numpy()
    probe["reading_second"] = primary_module.reading_seconds(probe, per_minute)
    merged = probe.merge(reasons, how="left", on=["sensor_id", "reading_second"])
    result.loc[lost] = merged["reason"].fillna(UNATTRIBUTED).to_numpy()
    return result


def period_masks(scenes: pd.DataFrame, rule: dict) -> dict[str, np.ndarray]:
    sealed_start = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    sealed = (scenes["time_utc"] >= sealed_start).to_numpy()
    return {"gate": ~sealed, "sealed": sealed}


def target_funnel(
    scenes: pd.DataFrame,
    pre: pd.DataFrame,
    post: pd.DataFrame,
    reasons: pd.DataFrame,
    site: dict,
    target: str,
    config: dict,
    rule: dict,
) -> tuple[list[dict], list[dict]]:
    valid = (scenes["scene_status"] == VALID).to_numpy()
    has_reading = valid & (pre["n"].fillna(0) > 0).to_numpy()
    valid_target = (
        has_reading & (post["n"].fillna(0) > 0).to_numpy() & post["value"].notna().to_numpy()
    )
    lost_qc = has_reading & ~valid_target
    qc_reason = lost_reasons(scenes, pre, lost_qc, reasons, config["nanoseconds_per_minute"])
    summary, detail = [], []
    for period, mask in period_masks(scenes, rule).items():
        base = {
            "site_no": site["site_no"],
            "site_layer": site["layer"],
            "cv_group": site["cv_group"],
            "target": target,
            "period": period,
        }
        summary.append(
            {
                **base,
                "scenes_extraction": int(mask.sum()),
                "scenes_valid": int((valid & mask).sum()),
                "scenes_with_reading": int((has_reading & mask).sum()),
                "scenes_valid_target": int((valid_target & mask).sum()),
            }
        )
        detail.append(
            {
                **base,
                "step": "reading_in_window",
                "reason": NO_READING,
                "scenes": int((valid & ~has_reading & mask).sum()),
            }
        )
        counts = qc_reason[lost_qc & mask].value_counts()
        for reason, count in counts.items():
            detail.append({**base, "step": "qc", "reason": reason, "scenes": int(count)})
    return summary, detail


def scene_mask_reasons(scenes: pd.DataFrame, site: dict, rule: dict) -> list[dict]:
    rows = []
    for period, mask in period_masks(scenes, rule).items():
        counts = scenes.loc[mask, "scene_status"].value_counts()
        for reason, count in counts.items():
            if reason == VALID:
                continue
            rows.append(
                {
                    "site_no": site["site_no"],
                    "site_layer": site["layer"],
                    "cv_group": site["cv_group"],
                    "target": "all",
                    "period": period,
                    "step": "scene_mask",
                    "reason": reason,
                    "scenes": int(count),
                }
            )
    return rows


def reflectance_columns(settings: dict) -> list[str]:
    return [f"{band}_{reducer}" for band in settings["bands"] for reducer in settings["reducers"]]


def reflectance_flag(gee: pd.DataFrame, settings: dict) -> pd.Series:
    over = gee[reflectance_columns(settings)] > settings["threshold_dn"]
    return over.any(axis=1) & (gee["valid_count"] > 0)


def reflectance_flag_counts(
    gee: pd.DataFrame, settings: dict, primary_mask: pd.Series
) -> pd.DataFrame:
    has_pixels = gee["valid_count"] > 0
    rows = []
    for band in settings["bands"]:
        for reducer in settings["reducers"]:
            over = (gee[f"{band}_{reducer}"] > settings["threshold_dn"]) & has_pixels
            rows.append(
                {
                    "site_no": gee["site_no"].iloc[0],
                    "band": band,
                    "reducer": reducer,
                    "rows_with_valid_pixels": int(has_pixels.sum()),
                    "rows_flagged": int(over.sum()),
                    "primary_rows_with_valid_pixels": int((has_pixels & primary_mask).sum()),
                    "primary_rows_flagged": int((over & primary_mask).sum()),
                }
            )
    return pd.DataFrame(rows)


def flagged_scene_ids(gee: pd.DataFrame, settings: dict, primary_mask: pd.Series) -> set[str]:
    flag = reflectance_flag(gee, settings)
    return set(gee.loc[flag & primary_mask, "system_index"])


def flagged_n(rows: pd.DataFrame, flagged: set[str], period: str) -> pd.DataFrame:
    frame = rows.assign(flagged=rows["system_index"].isin(flagged))
    grouped = frame.groupby(["site_no", "site_layer", "cv_group", "target"], sort=True)["flagged"]
    result = grouped.agg(rows_total="size", rows_flagged="sum").reset_index()
    result["rows_flagged"] = result["rows_flagged"].astype(int)
    result["rows_without_flagged"] = result["rows_total"] - result["rows_flagged"]
    result.insert(4, "period", period)
    return result


def scene_months(scenes: pd.DataFrame) -> pd.DataFrame:
    frame = scenes.assign(year=scenes["time_utc"].dt.year, month=scenes["time_utc"].dt.month)
    rows = []
    for year, part in frame.groupby("year", sort=True):
        months = sorted(part["month"].unique())
        rows.append(
            {
                "year": int(year),
                "scenes": part["system_index"].nunique(),
                "months_covered": len(months),
                "months_list": "|".join(str(month) for month in months),
                "months_without_scenes": "|".join(
                    str(month) for month in range(1, 13) if month not in months
                ),
            }
        )
    return pd.DataFrame(rows)
