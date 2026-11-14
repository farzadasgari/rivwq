from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.matching import gate_a, overpass

SAME_DATATAKE = "same_datatake"
CROSS_DATATAKE = "cross_datatake"
REDUCERS = ["mean", "median"]
MICROSECONDS_PER_SECOND = 1_000_000
SECONDS_PER_MINUTE = 60


def scene_rows(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.drop_duplicates(["site_no", "system_index"])


def multi_scene_days(frame: pd.DataFrame) -> pd.Series:
    per_day = scene_rows(frame).groupby(["site_no", "utc_date"])["system_index"].nunique()
    return per_day[per_day > 1]


def station_counts(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    scenes = scene_rows(frame)
    rows = []
    for site_no, part in scenes.groupby("site_no", sort=True):
        per_day = part.groupby("utc_date")["system_index"].nunique()
        multi = per_day[per_day > 1]
        in_multi = part["utc_date"].isin(multi.index)
        target_rows = frame[frame["site_no"] == site_no]
        rows.append(
            {
                "file": label,
                "site_no": site_no,
                "site_layer": part["site_layer"].iloc[0],
                "target_rows": len(target_rows),
                "scene_rows": len(part),
                "station_days": len(per_day),
                "scene_rows_per_station_day": len(part) / len(per_day),
                "groups_multi_scene": len(multi),
                "scene_rows_in_multi_groups": int(in_multi.sum()),
                "share_scene_rows_in_multi": float(in_multi.mean()),
            }
        )
    return pd.DataFrame(rows)


def pooled_counts(frame: pd.DataFrame, label: str) -> dict:
    scenes = scene_rows(frame)
    per_day = scenes.groupby(["site_no", "utc_date"])["system_index"].nunique()
    multi = per_day[per_day > 1]
    keys = pd.MultiIndex.from_frame(scenes[["site_no", "utc_date"]])
    in_multi = keys.isin(multi.index)
    return {
        "file": label,
        "target_rows": len(frame),
        "scene_rows": len(scenes),
        "station_days": len(per_day),
        "scene_rows_per_station_day": len(scenes) / len(per_day),
        "groups_multi_scene": len(multi),
        "max_scenes_in_a_group": int(per_day.max()),
        "scene_rows_in_multi_groups": int(in_multi.sum()),
        "share_scene_rows_in_multi": float(in_multi.mean()),
    }


def target_group_counts(frame: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    parts = list(frame.groupby("target", sort=True)) + [("all", frame)]
    for target, part in parts:
        keys = ["site_no", "utc_date", "target"]
        sized = part.groupby(keys).size()
        multi = sized[sized > 1]
        in_multi = pd.MultiIndex.from_frame(part[keys]).isin(multi.index)
        rows.append(
            {
                "file": label,
                "target": target,
                "rows": len(part),
                "station_day_target_groups": len(sized),
                "groups_multi": len(multi),
                "rows_in_multi_groups": int(in_multi.sum()),
                "share_rows_in_multi_groups": float(in_multi.mean()),
                "extra_rows_beyond_one_per_group": int(len(part) - len(sized)),
            }
        )
    return rows


def read_scene_attributes(
    gee_dir: Path, primary: dict, unit: dict, bands: list[str]
) -> pd.DataFrame:
    columns = [*unit["diagnostics"]["tidy_columns"], *bands]
    parts = []
    for path in sorted((gee_dir / "tidy").glob("*/*.parquet")):
        frame = pd.read_parquet(path, columns=columns)
        chosen = (
            (frame["roi"] == primary["roi"])
            & (frame["erosion_px"] == primary["erosion_px"])
            & (frame["cloud_variant"] == primary["cloud_variant"])
        )
        parts.append(frame[chosen])
    scenes = pd.concat(parts, ignore_index=True)
    scenes[overpass.DATATAKE] = overpass.datatake_token(scenes["system_index"], unit)
    scenes["utc_date"] = scenes["time_utc"].dt.floor("D")
    return scenes.drop_duplicates(["site_no", "system_index"]).reset_index(drop=True)


def matched_scene_attributes(rows: pd.DataFrame, attributes: pd.DataFrame) -> pd.DataFrame:
    wanted = scene_rows(rows)[["site_no", "system_index"]]
    merged = wanted.merge(
        attributes, on=["site_no", "system_index"], how="left", validate="one_to_one"
    )
    return merged


def group_evidence(scenes: pd.DataFrame) -> pd.DataFrame:
    sized = scenes.groupby(["site_no", "utc_date"]).filter(lambda group: len(group) > 1)
    rows = []
    for (site_no, date), group in sized.groupby(["site_no", "utc_date"], sort=True):
        gap = (group["time_utc"].max() - group["time_utc"].min()).total_seconds()
        rows.append(
            {
                "site_no": site_no,
                "utc_date": date,
                "scenes": len(group),
                "orbits": group["relative_orbit"].nunique(),
                "datatakes": group[overpass.DATATAKE].nunique(),
                "tiles": group["mgrs_tile"].nunique(),
                "spacecraft": group["spacecraft"].nunique(),
                "gap_seconds": gap,
            }
        )
    return pd.DataFrame(rows)


def overpass_date_spans(scenes: pd.DataFrame) -> tuple[int, int]:
    ids = scenes.groupby(["site_no", "relative_orbit", overpass.DATATAKE])["utc_date"].nunique()
    return int((ids > 1).sum()), int(len(ids))


def evidence_summary(evidence: pd.DataFrame, scenes: pd.DataFrame) -> pd.DataFrame:
    spans, ids = overpass_date_spans(scenes)
    same = evidence[evidence["datatakes"] == 1]
    cross = evidence[evidence["datatakes"] > 1]
    row = {
        "groups": len(evidence),
        "groups_size2": int((evidence["scenes"] == 2).sum()),
        "groups_size3plus": int((evidence["scenes"] >= 3).sum()),
        "groups_same_orbit_and_datatake": int(
            ((evidence["orbits"] == 1) & (evidence["datatakes"] == 1)).sum()
        ),
        "groups_more_than_one_orbit": int((evidence["orbits"] > 1).sum()),
        "groups_more_than_one_datatake": int((evidence["datatakes"] > 1).sum()),
        "groups_more_than_one_spacecraft": int((evidence["spacecraft"] > 1).sum()),
        "groups_more_than_one_tile": int((evidence["tiles"] > 1).sum()),
        "groups_same_tile_twice": int((evidence["tiles"] < evidence["scenes"]).sum()),
        "gap_min": float(evidence["gap_seconds"].min()),
        "gap_median": float(evidence["gap_seconds"].median()),
        "gap_p90": float(evidence["gap_seconds"].quantile(0.9)),
        "gap_max": float(evidence["gap_seconds"].max()),
        "same_datatake_gap_median": float(same["gap_seconds"].median()),
        "same_datatake_gap_max": float(same["gap_seconds"].max()),
        "cross_datatake_gap_min": float(cross["gap_seconds"].min()) if len(cross) else np.nan,
        "cross_datatake_gap_median": float(cross["gap_seconds"].median()) if len(cross) else np.nan,
        "cross_datatake_gap_max": float(cross["gap_seconds"].max()) if len(cross) else np.nan,
        "overpass_ids": ids,
        "overpass_ids_spanning_more_than_one_utc_date": spans,
    }
    return pd.DataFrame([row])


def reading_seconds(frame: pd.DataFrame) -> pd.Series:
    scene = frame["time_utc"].astype("int64") / MICROSECONDS_PER_SECOND
    return np.rint(scene + np.rint(frame["dt_min"] * SECONDS_PER_MINUTE))


def classify_reading_group(group: pd.DataFrame) -> str:
    same_key = group[["sensor_id", "reading_second", "value"]].drop_duplicates().shape[0] == 1
    if same_key:
        return "identical"
    if group["value"].nunique() == 1:
        return "same_value_other_reading"
    return "different_value"


def same_reading_by_class(frame: pd.DataFrame, evidence: pd.DataFrame, label: str) -> pd.DataFrame:
    classes = evidence[["site_no", "utc_date", "datatakes"]].copy()
    classes["group_class"] = np.where(classes["datatakes"] == 1, SAME_DATATAKE, CROSS_DATATAKE)
    work = frame.assign(reading_second=reading_seconds(frame)).merge(
        classes[["site_no", "utc_date", "group_class"]], on=["site_no", "utc_date"], how="inner"
    )
    rows = []
    for (target, group_class), part in work.groupby(["target", "group_class"], sort=True):
        counts = {"identical": 0, "same_value_other_reading": 0, "different_value": 0}
        for _, group in part.groupby(["site_no", "utc_date"]):
            if len(group) > 1:
                counts[classify_reading_group(group)] += 1
        rows.append(
            {
                "file": label,
                "target": target,
                "group_class": group_class,
                "groups": sum(counts.values()),
                **counts,
            }
        )
    return pd.DataFrame(rows)


def pair_agreement(scenes: pd.DataFrame, bands: list[str]) -> pd.DataFrame:
    sized = scenes.groupby(["site_no", "utc_date"]).filter(lambda group: len(group) > 1)
    rows = []
    for (site_no, date), group in sized.groupby(["site_no", "utc_date"], sort=True):
        for first, second in itertools.combinations(group.to_dict("records"), 2):
            row = {"site_no": site_no, "utc_date": date}
            for band in bands:
                for reducer in REDUCERS:
                    column = f"{band}_{reducer}"
                    a, b = first[column], second[column]
                    row[column] = abs(a - b) / ((a + b) / 2.0) if a > 0 and b > 0 else np.nan
            larger_valid = max(first["valid_count"], second["valid_count"])
            row["valid_count_abs_diff"] = abs(first["valid_count"] - second["valid_count"])
            row["valid_count_rel_diff"] = (
                row["valid_count_abs_diff"] / larger_valid if larger_valid else np.nan
            )
            larger_total = max(first["total_count"], second["total_count"])
            row["total_count_ratio"] = (
                min(first["total_count"], second["total_count"]) / larger_total
                if larger_total
                else np.nan
            )
            rows.append(row)
    return pd.DataFrame(rows)


def agreement_summary(pairs: pd.DataFrame, bands: list[str], quantile: float) -> pd.DataFrame:
    rows = []
    for band in bands:
        for reducer in REDUCERS:
            valid = pairs[f"{band}_{reducer}"].dropna()
            rows.append(
                {
                    "band": band,
                    "reducer": reducer,
                    "pairs_used": len(valid),
                    "pairs_dropped_nonpositive": int(len(pairs) - len(valid)),
                    "median_abs_rel_diff": float(valid.median()),
                    f"q{int(round(quantile * 100)):02d}_abs_rel_diff": float(
                        valid.quantile(quantile)
                    ),
                }
            )
    return pd.DataFrame(rows)


def count_summary(pairs: pd.DataFrame, quantiles: list[float]) -> pd.DataFrame:
    rows = []
    for column in ["valid_count_abs_diff", "valid_count_rel_diff", "total_count_ratio"]:
        valid = pairs[column].dropna()
        row = {"quantity": column, "pairs": len(valid), "min": float(valid.min())}
        for level in quantiles:
            row[f"q{int(round(level * 100)):02d}"] = float(valid.quantile(level))
        row["max"] = float(valid.max())
        rows.append(row)
    return pd.DataFrame(rows)


def overlap_split(pairs: pd.DataFrame, bands: list[str], minimum_ratio: float) -> pd.DataFrame:
    mean_columns = [f"{band}_mean" for band in bands]
    work = pairs.assign(band_median=pairs[mean_columns].median(axis=1))
    at_least = f"ratio_at_least_{minimum_ratio}"
    below = f"ratio_below_{minimum_ratio}"
    work["overlap_class"] = np.where(work["total_count_ratio"] >= minimum_ratio, at_least, below)
    rows = []
    for name, part in [*work.groupby("overlap_class"), ("all", work)]:
        rows.append(
            {
                "overlap_class": name,
                "pairs": len(part),
                "share_of_pairs": len(part) / len(work),
                "median_over_pairs_of_median_band_reldiff": float(part["band_median"].median()),
                "median_valid_count_abs_diff": float(part["valid_count_abs_diff"].median()),
                "median_valid_count_rel_diff": float(part["valid_count_rel_diff"].median()),
            }
        )
    return pd.DataFrame(rows)


def effective_n_station(rows: pd.DataFrame, settings: dict) -> pd.DataFrame:
    result_rows = []
    for (site_no, target), part in rows.groupby(["site_no", "target"], sort=True):
        result = gate_a.effective_n(part["utc_date"], part["value"], settings)
        correlation = result["autocorrelation"]
        used = (
            float(min(max(correlation, 0.0), settings["autocorrelation_clip"]))
            if not np.isnan(correlation)
            else np.nan
        )
        result_rows.append(
            {
                "site_no": site_no,
                "site_layer": part["site_layer"].iloc[0],
                "cv_group": part["cv_group"].iloc[0],
                "target": target,
                "rows": len(part),
                "dates": result["dates"],
                "close_pairs": result["pairs"],
                "lag1_correlation": correlation,
                "lag1_correlation_used": used,
                "n_eff": result["n_eff"],
            }
        )
    return pd.DataFrame(result_rows)


def effective_n_target(stations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    scopes = {
        "core": stations["site_layer"] == "core",
        "all_layers": stations["site_layer"].notna(),
    }
    for target in sorted(stations["target"].unique()):
        for scope, mask in scopes.items():
            part = stations[(stations["target"] == target) & mask]
            defined = part[part["n_eff"].notna()]
            weights = defined["close_pairs"]
            rows.append(
                {
                    "target": target,
                    "scope": scope,
                    "stations": len(part),
                    "stations_with_n_eff": len(defined),
                    "rows": int(part["rows"].sum()),
                    "dates": int(part["dates"].sum()),
                    "lag1_correlation_min": float(defined["lag1_correlation"].min()),
                    "lag1_correlation_median": float(defined["lag1_correlation"].median()),
                    "lag1_correlation_max": float(defined["lag1_correlation"].max()),
                    "lag1_correlation_pair_weighted": float(
                        np.average(defined["lag1_correlation"], weights=weights)
                    ),
                    "lag1_correlation_used_pair_weighted": float(
                        np.average(defined["lag1_correlation_used"], weights=weights)
                    ),
                    "n_eff_sum": float(defined["n_eff"].sum()),
                }
            )
    return pd.DataFrame(rows)
