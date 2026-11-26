from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_inputs as ei
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import splits as sp

GROUP = scoring.GROUP
FOLD_SCORE_COLUMNS = [
    GROUP,
    "test_rows",
    "skill",
    "delta",
    "included",
    "model",
    "reference",
    "target",
    "learner",
]
SPLIT_COLUMNS = ["fold", "role", sp.SITE, sp.ROW_INDEX]
ALL_INCLUDED = "all included groups"
WITHOUT_PREFIX = "without "


class StationError(ei.ExtensionInputError):
    pass


def haversine_km(lat1, lon1, lat2, lon2, radius_km: float) -> np.ndarray:
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    half_dphi = (phi2 - phi1) / 2.0
    half_dlambda = (np.radians(lon2) - np.radians(lon1)) / 2.0
    inner = np.sin(half_dphi) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(half_dlambda) ** 2
    return 2.0 * radius_km * np.arcsin(np.sqrt(np.clip(inner, 0.0, 1.0)))


def gauge_points(path: Path, id_property: str) -> dict[str, tuple[float, float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    points = {}
    for feature in data["features"]:
        lon, lat = feature["geometry"]["coordinates"][:2]
        points[str(feature["properties"][id_property])] = (float(lat), float(lon))
    return points


def read_columns(ctx: ei.Context, path: Path, columns: list[str]) -> pd.DataFrame:
    rules = ctx.runner()["forbidden_inputs"]
    with eg.ExtensionReadGuard(ctx.config, rules, ctx.paths.repo_root):
        if Path(path).suffix == ".csv":
            return pd.read_csv(path, usecols=columns)
        return pd.read_parquet(path, columns=columns)


def fold_stations(ctx: ei.Context, target: str) -> pd.DataFrame:
    split_path = ctx.paths.splits_dir / rd.split_name(rp.HEADLINE, target, ctx.settings())
    cc_name = ech.complete_case_names(ctx.config)[target]
    split = read_columns(ctx, split_path, SPLIT_COLUMNS)
    used = read_columns(ctx, ctx.paths.features_dir / cc_name, [sp.ROW_INDEX])[sp.ROW_INDEX]
    rows = split[split[sp.ROW_INDEX].isin(used)]
    stations = rows[["fold", "role", sp.SITE]].drop_duplicates()
    stations[sp.SITE] = stations[sp.SITE].astype(str)
    return stations.sort_values(["fold", "role", sp.SITE]).reset_index(drop=True)


def group_distances(stations: pd.DataFrame, points: dict, radius_km: float) -> pd.DataFrame:
    missing = sorted(set(stations[sp.SITE]) - set(points))
    if missing:
        raise StationError(f"stations without a gauge point: {missing}")
    rows = []
    for fold, part in stations.groupby("fold", sort=True):
        held = sorted(part.loc[part["role"] == sp.TEST, sp.SITE])
        training = sorted(part.loc[part["role"] == sp.TRAIN, sp.SITE])
        if not held or not training or set(held) & set(training):
            raise StationError(f"fold {fold}: held-out {held}, training {training}")
        best = (np.inf, "", "")
        for site in held:
            for other in training:
                distance = float(haversine_km(*points[site], *points[other], radius_km))
                if distance < best[0]:
                    best = (distance, site, other)
        rows.append(
            {
                GROUP: fold,
                "distance_km": best[0],
                "held_out_station": best[1],
                "nearest_training_station": best[2],
                "held_out_stations": len(held),
                "training_stations": len(training),
                "held_out_station_list": scoring.joined(held),
            }
        )
    return pd.DataFrame(rows)


def statistic_rows(scores: pd.DataFrame, target: str, learner: str, entry: dict) -> pd.DataFrame:
    chosen = scores[
        (scores["target"] == target)
        & (scores["learner"] == learner)
        & (scores["model"] == entry["model"])
        & (scores["reference"] == entry["reference"])
    ]
    if chosen[GROUP].duplicated().any():
        raise StationError(f"{target} {learner} {entry}: a group appears twice in fold_scores.csv")
    return chosen.set_index(GROUP)


def plot_rows(scores: pd.DataFrame, distances: pd.DataFrame, target: str, ctx) -> list[dict]:
    rows = []
    entries = ctx.config["e5"]["rows"]
    for learner in ctx.learners():
        found = {
            name: statistic_rows(scores, target, learner, entry) for name, entry in entries.items()
        }
        for _, group in distances.iterrows():
            name = group[GROUP]
            row = {"target": target, "learner": learner, GROUP: name}
            row.update(
                {
                    key: group[key]
                    for key in ("distance_km", "held_out_stations", "training_stations")
                }
            )
            included = set()
            for key, entry in entries.items():
                if name not in found[key].index:
                    raise StationError(
                        f"fold_scores.csv has no {key} row for {target} {learner} {name}"
                    )
                row[key] = float(found[key].loc[name, entry["statistic"]])
                included.add(bool(found[key].loc[name, "included"]))
            if len(included) != 1:
                raise StationError(f"{target} {learner} {name}: included flags differ between rows")
            row["included"] = included.pop()
            rows.append(row)
    return rows


def spearman(first: np.ndarray, second: np.ndarray) -> float:
    left = pd.Series(np.asarray(first, dtype=float)).rank(method="average").to_numpy()
    right = pd.Series(np.asarray(second, dtype=float)).rank(method="average").to_numpy()
    if len(left) < 2 or np.std(left) == 0 or np.std(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def spearman_rows(plot: pd.DataFrame, config: dict) -> list[dict]:
    without = list(config["e5"]["second_correlation_without"])
    rows = []
    for (target, learner), part in plot.groupby(["target", "learner"], sort=True):
        used = part[part["included"]]
        present = [name for name in without if name in set(used[GROUP])]
        versions = [
            (ALL_INCLUDED, used, []),
            (WITHOUT_PREFIX + " and ".join(without), used[~used[GROUP].isin(without)], present),
        ]
        for statistic in config["e5"]["rows"]:
            for version, chosen, excluded in versions:
                rows.append(
                    {
                        "target": target,
                        "learner": learner,
                        "statistic": statistic,
                        "version": version,
                        "n": int(len(chosen)),
                        "groups_used": scoring.joined(sorted(chosen[GROUP])),
                        "excluded_groups": scoring.joined(excluded),
                        "spearman": spearman(chosen["distance_km"], chosen[statistic]),
                    }
                )
    return rows


def e5_tables(ctx: ei.Context) -> dict[str, pd.DataFrame]:
    config = ctx.config
    radius = float(config["e5"]["earth_radius_km"])
    points = gauge_points(ctx.paths.gauges, config["inputs"]["gauge_id_property"])
    scores = read_columns(ctx, ctx.paths.fold_scores, FOLD_SCORE_COLUMNS)
    distances, plot = [], []
    for target in config["e5"]["targets"]:
        found = group_distances(fold_stations(ctx, target), points, radius)
        distances.append(found.assign(target=target))
        plot += plot_rows(scores, found, target, ctx)
    plot_frame = pd.DataFrame(plot)
    return {
        "distance": ei.with_status(pd.concat(distances, ignore_index=True), config),
        "spearman": ei.with_status(pd.DataFrame(spearman_rows(plot_frame, config)), config),
        "plot_data": ei.with_status(plot_frame, config),
    }
