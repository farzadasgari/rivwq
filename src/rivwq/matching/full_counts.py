from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.matching import primary as primary_module

SEALED_COUNT_COLUMNS = [
    "site_no",
    "site_layer",
    "cv_group",
    "target",
    "system_index",
    "utc_date",
    "approval",
    "total_count",
    "valid_count",
    "valid_fraction",
]
GATE = "gate"
SEALED = "sealed"
SITE_KEYS = ["site_no", "site_layer", "cv_group", "target"]
PAIR_COLUMNS = ["site_no", "target", "system_index", "utc_date"]
APPROVED = "approved"
PROVISIONAL = "provisional"


def read_sealed_counts(path) -> pd.DataFrame:
    return pd.read_parquet(path, columns=SEALED_COUNT_COLUMNS)


def counts_by_year(rows: pd.DataFrame) -> pd.DataFrame:
    frame = rows.assign(year=rows["utc_date"].dt.year)
    grouped = frame.groupby([*SITE_KEYS, "year"], sort=True)
    result = grouped.agg(rows=("system_index", "size"), station_days=("utc_date", "nunique"))
    return result.reset_index()


def counts_by_station(
    gate: pd.DataFrame, sealed: pd.DataFrame, skeleton: pd.DataFrame
) -> pd.DataFrame:
    result = skeleton.copy()
    for label, rows in ((GATE, gate), (SEALED, sealed)):
        grouped = rows.groupby(SITE_KEYS, sort=True)
        part = grouped.agg(
            **{
                f"rows_{label}": ("system_index", "size"),
                f"station_days_{label}": ("utc_date", "nunique"),
            }
        ).reset_index()
        result = result.merge(part, on=SITE_KEYS, how="left")
    columns = [column for column in result.columns if column.startswith(("rows_", "station_days_"))]
    result[columns] = result[columns].fillna(0).astype(int)
    return result


def station_skeleton(sites: dict[str, dict], targets: list[str]) -> pd.DataFrame:
    rows = []
    for site_no, info in sorted(sites.items()):
        for target in targets:
            if info["targets"].get(target):
                rows.append(
                    {
                        "site_no": site_no,
                        "site_layer": info["layer"],
                        "cv_group": info["cv_group"],
                        "target": target,
                    }
                )
    return pd.DataFrame(rows)


def group_counts(gate: pd.DataFrame, rule: dict) -> pd.DataFrame:
    minimum = rule["evaluable_group_min_rows"]
    pooled = gate.groupby(["site_layer", "target"]).size().rename("layer_rows")
    grouped = gate.groupby(["site_layer", "target", "cv_group"], sort=True).size().rename("rows")
    result = grouped.reset_index().merge(pooled.reset_index(), on=["site_layer", "target"])
    result["share_of_layer_rows"] = result["rows"] / result["layer_rows"]
    result["evaluable"] = result["rows"] >= minimum
    return result.drop(columns="layer_rows")


def core_bearing_groups(sites: dict[str, dict], target: str) -> int:
    groups = {
        info["cv_group"]
        for info in sites.values()
        if info["layer"] == "core" and info["targets"].get(target)
    }
    return len(groups)


def pooled_counts(gate: pd.DataFrame, rule: dict) -> pd.DataFrame:
    rows = []
    minimum = rule["evaluable_group_min_rows"]
    for (layer, target), part in gate.groupby(["site_layer", "target"], sort=True):
        by_group = part.groupby("cv_group").size()
        rows.append(
            {
                "site_layer": layer,
                "target": target,
                "rows": len(part),
                "station_days": int(part.groupby(["site_no", "utc_date"]).ngroups),
                "stations": part["site_no"].nunique(),
                "groups": len(by_group),
                "evaluable_groups": int((by_group >= minimum).sum()),
                "largest_group": by_group.idxmax(),
                "largest_group_share": float(by_group.max() / len(part)),
            }
        )
    return pd.DataFrame(rows)


def estimated_versus_real(
    sites: dict[str, dict], gate: pd.DataFrame, sealed: pd.DataFrame, final_year: int
) -> pd.DataFrame:
    sealed_part = sealed[sealed["utc_date"].dt.year <= final_year]
    both = pd.concat([gate[PAIR_COLUMNS], sealed_part[PAIR_COLUMNS]], ignore_index=True)
    rows = []
    for site_no, info in sorted(sites.items()):
        part = both[both["site_no"] == site_no]
        scenes = part["system_index"].nunique()
        days = int(part["utc_date"].nunique())
        turbidity = int((part["target"] == "turbidity").sum())
        oxygen = int((part["target"] == "dissolved_oxygen").sum())
        estimate = float(info["est_scenes_matched"])
        rows.append(
            {
                "site_no": site_no,
                "site_layer": info["layer"],
                "est_scenes_matched": estimate,
                "real_scenes_any_target": scenes,
                "real_station_days_any_target": days,
                "real_turbidity_rows": turbidity,
                "real_dissolved_oxygen_rows": oxygen,
                "ratio_scenes_to_estimate": scenes / estimate if estimate else np.nan,
                "ratio_days_to_estimate": days / estimate if estimate else np.nan,
                "ratio_turbidity_to_estimate": turbidity / estimate if estimate else np.nan,
            }
        )
    frame = pd.DataFrame(rows)
    totals = frame.groupby("site_layer")[
        [
            "est_scenes_matched",
            "real_scenes_any_target",
            "real_station_days_any_target",
            "real_turbidity_rows",
            "real_dissolved_oxygen_rows",
        ]
    ].sum()
    totals["ratio_scenes_to_estimate"] = (
        totals["real_scenes_any_target"] / totals["est_scenes_matched"]
    )
    totals["ratio_days_to_estimate"] = (
        totals["real_station_days_any_target"] / totals["est_scenes_matched"]
    )
    totals["ratio_turbidity_to_estimate"] = (
        totals["real_turbidity_rows"] / totals["est_scenes_matched"]
    )
    totals = totals.reset_index()
    totals["site_no"] = "total_" + totals["site_layer"]
    return pd.concat([frame, totals], ignore_index=True)


def variant_specs(rule: dict, full: dict) -> list[dict]:
    base = rule["primary"]
    primary_valid = base["valid_fraction"]
    variants = full["variants"]
    specs = [
        {
            "factor": "window",
            "level": level,
            "primary": {**base, "matching_variant": level},
            "valid": primary_valid,
        }
        for level in variants["windows"]
    ]
    specs += [
        {
            "factor": "qc_level",
            "level": level,
            "primary": {**base, "qc_level": level},
            "valid": primary_valid,
        }
        for level in variants["qc_levels"]
    ]
    specs += [
        {
            "factor": "cloud",
            "level": level,
            "primary": {**base, "cloud_variant": level},
            "valid": primary_valid,
        }
        for level in variants["cloud"]
    ]
    specs += [
        {"factor": "roi", "level": level, "primary": {**base, "roi": level}, "valid": primary_valid}
        for level in variants["rois"]
    ]
    specs += [
        {
            "factor": "erosion_px",
            "level": str(level),
            "primary": {**base, "erosion_px": level},
            "valid": primary_valid,
        }
        for level in variants["erosion_px"]
    ]
    sensitivity = rule["sensitivity"]["valid_gt_0"]["valid_fraction"]
    specs.append(
        {
            "factor": "valid_share",
            "level": "above_0_sensitivity",
            "primary": base,
            "valid": sensitivity,
        }
    )
    specs.append(
        {
            "factor": "valid_share",
            "level": "at_least_0.5_primary",
            "primary": base,
            "valid": primary_valid,
        }
    )
    return specs


def variant_count_rows(
    frames: dict[str, pd.DataFrame],
    site_info: dict,
    specs: list[dict],
    targets: list[str],
    rule: dict,
) -> pd.DataFrame:
    sealed_start = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    rows = []
    for spec in specs:
        frame = frames[spec["primary"]["qc_level"]]
        chosen = primary_module.select_configuration(
            frame,
            spec["primary"]["matching_variant"],
            spec["primary"]["roi"],
            spec["primary"]["erosion_px"],
            spec["primary"]["cloud_variant"],
        )
        available = len(chosen) > 0
        long = primary_module.primary_rows(frame, spec["primary"], spec["valid"], targets)
        for target in targets:
            if not site_info["targets"].get(target):
                continue
            part = long[long["target"] == target] if not long.empty else long
            gate_part = part[part["time_utc"] < sealed_start] if len(part) else part
            sealed_part = part[part["time_utc"] >= sealed_start] if len(part) else part
            rows.append(
                {
                    "factor": spec["factor"],
                    "level": spec["level"],
                    "site_no": site_info["site_no"],
                    "site_layer": site_info["layer"],
                    "cv_group": site_info["cv_group"],
                    "target": target,
                    "available": available,
                    "rows_gate": len(gate_part),
                    "station_days_gate": int(gate_part["utc_date"].nunique())
                    if len(gate_part)
                    else 0,
                    "rows_sealed": len(sealed_part),
                    "station_days_sealed": int(sealed_part["utc_date"].nunique())
                    if len(sealed_part)
                    else 0,
                }
            )
    return pd.DataFrame(rows)


def variant_summary(counts: pd.DataFrame, rule: dict) -> pd.DataFrame:
    minimum = rule["evaluable_group_min_rows"]
    rows = []
    for (factor, level, layer, target), part in counts.groupby(
        ["factor", "level", "site_layer", "target"], sort=False
    ):
        by_group = part.groupby("cv_group")["rows_gate"].sum()
        pooled = int(by_group.sum())
        rows.append(
            {
                "factor": factor,
                "level": level,
                "site_layer": layer,
                "target": target,
                "rows_gate": pooled,
                "rows_sealed": int(part["rows_sealed"].sum()),
                "evaluable_groups": int((by_group >= minimum).sum()),
                "largest_group_share": float(by_group.max() / pooled) if pooled else np.nan,
            }
        )
    return pd.DataFrame(rows)


def window_differences(
    frame: pd.DataFrame, rule: dict, targets: list[str], windows: list[str]
) -> pd.DataFrame:
    base = rule["primary"]
    nearest = primary_module.primary_rows(frame, base, base["valid_fraction"], targets)
    sealed_start = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    rows = []
    for window in windows:
        if window == base["matching_variant"]:
            continue
        other = primary_module.primary_rows(
            frame, {**base, "matching_variant": window}, base["valid_fraction"], targets
        )
        if nearest.empty or other.empty:
            continue
        merged = nearest[["site_no", "system_index", "target", "time_utc", "value"]].merge(
            other[["site_no", "system_index", "target", "value"]],
            on=["site_no", "system_index", "target"],
            suffixes=("_nearest", "_window"),
        )
        merged = merged[merged["time_utc"] < sealed_start]
        for (site_no, target), part in merged.groupby(["site_no", "target"], sort=True):
            difference = (part["value_window"] - part["value_nearest"]).abs()
            rows.append(
                {
                    "site_no": site_no,
                    "target": target,
                    "window": window,
                    "pairs": len(part),
                    "median_abs_difference": float(difference.median()),
                    "share_identical": float((difference == 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def approval_scenarios(sealed: pd.DataFrame, rule: dict) -> pd.DataFrame:
    excluded = set(rule["out_of_time"]["scenario_c_excluded_sites"])
    scenarios = {
        "a_all_labelled": sealed,
        "b_approved_only": sealed[sealed["approval"] == APPROVED],
        "c_without_four_sites": sealed[~sealed["site_no"].isin(excluded)],
    }
    rows = []
    for name, rows_frame in scenarios.items():
        for (layer, target), part in rows_frame.groupby(["site_layer", "target"], sort=True):
            rows.append(
                {
                    "scenario": name,
                    "site_layer": layer,
                    "target": target,
                    "rows": len(part),
                    "stations": part["site_no"].nunique(),
                    "station_days": int(part.groupby(["site_no", "utc_date"]).ngroups),
                }
            )
    return pd.DataFrame(rows)


def provisional_matched(sealed: pd.DataFrame) -> pd.DataFrame:
    flags = sealed.assign(
        is_provisional=sealed["approval"] == PROVISIONAL, year=sealed["utc_date"].dt.year
    )
    grouped = flags.groupby([*SITE_KEYS, "year"], sort=True)
    result = grouped.agg(
        rows_sealed=("system_index", "size"), provisional_rows=("is_provisional", "sum")
    ).reset_index()
    result["provisional_share_rows"] = result["provisional_rows"] / result["rows_sealed"]
    return result


def valid_pixel_distribution(rows: pd.DataFrame, levels: list[float]) -> pd.DataFrame:
    result = []
    for (site_no, target), part in rows.groupby(["site_no", "target"], sort=True):
        row = {"site_no": site_no, "target": target, "rows": len(part)}
        for column in ("valid_count", "total_count", "valid_fraction"):
            quantiles = part[column].quantile(levels)
            for level, value in quantiles.items():
                row[f"{column}_q{int(round(level * 100)):02d}"] = float(value)
        result.append(row)
    return pd.DataFrame(result)
