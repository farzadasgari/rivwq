from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from matplotlib.transforms import blended_transform_factory

from rivwq.viz import frames, rows, style

SOURCE = "figure_inputs"
SITE = "site_no"
MET = "met"
WEAK = "weak"
NOT_MET = "not_met"


def audit(guard, name: str) -> pd.DataFrame:
    content = guard.verified_bytes(SOURCE, f"audit/{name}")
    return pd.read_csv(io.BytesIO(content), dtype={SITE: str})


def bound_diagnostic(guard, name: str) -> pd.DataFrame:
    content = guard.verified_bytes(SOURCE, f"bound_diagnostic/{name}")
    return pd.read_csv(io.BytesIO(content))


def roi_geometry(guard, site: str) -> dict:
    return json.loads(guard.verified_bytes(SOURCE, f"roi_geometries/{site}.json"))


def rule_config(guard, name: str) -> dict:
    return yaml.safe_load(guard.verified_bytes("rule_configs", name))


def feature_checks(guard) -> dict:
    return json.loads(guard.verified_bytes("features", "manifest_features.json"))["checks"]


def spec(config: dict) -> dict:
    return config["methods"]


def stations(guard, config: dict) -> pd.DataFrame:
    sites = yaml.safe_load(guard.verified_bytes("sites", "sites.yaml"))
    names = spec(config)["river_names"]
    records = []
    for layer, entries in sites["layers"].items():
        for entry in entries:
            site = str(entry[SITE])
            if site not in names:
                raise frames.FrameError(f"no short river name for station {site}")
            records.append(
                {
                    SITE: site,
                    "layer": layer,
                    "cv_group": entry["cv_group"],
                    "river": names[site],
                    **{
                        target: bool(entry["targets"].get(target, False))
                        for target in targets(config)
                    },
                }
            )
    return ordered(pd.DataFrame(records), config)


def ordered(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    order = {
        group: index for index, group in enumerate(frames.group_order(config, frame["cv_group"]))
    }
    keyed = frame.assign(group_rank=frame["cv_group"].map(order))
    return keyed.sort_values(["group_rank", SITE]).drop(columns="group_rank").reset_index(drop=True)


def targets(config: dict) -> list[str]:
    return spec(config)["targets"]


def target_name(config: dict, target: str) -> str:
    return frames.display(config, "targets", target)


def target_marker(config: dict, target: str, size_key: str = "summary", filled: bool = True):
    look = spec(config)["target_styles"][target]
    face = look["colour"] if filled else config["palette"]["surface"]
    return {
        "marker": look["marker"],
        "markersize": config["markers_pt"][size_key],
        "markerfacecolor": face,
        "markeredgecolor": look["colour"],
        "markeredgewidth": config["markers_pt"]["edge"],
        "linestyle": "none",
    }


@dataclass
class StationRows:
    layout: rows.RowLayout
    positions: dict = field(default_factory=dict)
    groups: list = field(default_factory=list)


def station_rows(
    frame: pd.DataFrame, config: dict, extra: list | None = None, extra_label: str = ""
) -> StationRows:
    blocks = []
    labels = []
    for group in frames.group_order(config, frame["cv_group"]):
        members = frame[frame["cv_group"] == group]
        blocks.append(("", [(row.site_no, row.site_no) for row in members.itertuples()]))
        labels.append(frames.display(config, "groups", group))
    if extra:
        blocks.append(("", list(extra)))
        labels.append(extra_label)
    layout = rows.block_layout(blocks, config["rows"]["block_gap"])
    found = StationRows(layout)
    for label, (_, members) in zip(labels, blocks, strict=True):
        for key, _ in members:
            found.positions[key] = layout.positions[("", key)]
        found.groups.append((layout.positions[("", members[0][0])], label))
    return found


def station_position(station_list: StationRows, site: str) -> float:
    if site not in station_list.positions:
        raise frames.FrameError(f"station {site} is not in the station list")
    return station_list.positions[site]


def group_labels(ax, station_list: StationRows, x_mm: float, config: dict) -> None:
    width_mm, _ = style.figure_mm(ax.figure)
    transform = blended_transform_factory(ax.figure.transFigure, ax.transData)
    for y, label in station_list.groups:
        ax.text(
            x_mm / width_mm,
            y,
            label,
            transform=transform,
            ha="left",
            va="center",
            color=config["palette"]["ink"],
        )


def group_separators(ax, station_list: StationRows, config: dict) -> None:
    gap = station_list.layout.gap
    for y, _ in station_list.groups[1:]:
        ax.axhline(
            y - 0.5 - gap / 2,
            color=config["palette"]["separator"],
            linewidth=config["lines_pt"]["minimum"],
            zorder=0,
        )


def clipped_correlation(values, low: float, high: float) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), low, high)


def effective_ratio(correlation) -> np.ndarray:
    value = np.asarray(correlation, dtype=float)
    return (1 - value) / (1 + value)


def share(part, whole) -> float:
    whole = float(whole)
    if whole <= 0:
        raise frames.FrameError("a share needs a positive denominator")
    value = float(part) / whole
    if not 0 <= value <= 1:
        raise frames.FrameError("a share is outside 0 to 1")
    return value


def percent_text(value: float) -> str:
    return f"{round(100 * value)}%"


def required_groups(core_groups: int, rules: dict) -> int:
    share_needed = math.ceil(rules["go_groups_share_of_core_groups"] * core_groups)
    return max(rules["go_groups_floor"], share_needed)


def pooled_rows_outcome(rows_count: int, rules: dict) -> str:
    if rows_count < rules["no_go_pooled_below_rows"]:
        return NOT_MET
    if rows_count >= rules["go_pooled_min_rows"]:
        return MET
    return WEAK


def groups_outcome(evaluable: int, required: int, rules: dict) -> str:
    if evaluable < rules["no_go_groups_below"]:
        return NOT_MET
    if evaluable >= required:
        return MET
    return WEAK


def largest_share_outcome(largest: float, rules: dict) -> str:
    return MET if largest <= rules["max_group_share"] else WEAK


def fchl_rows_outcome(rows_count: int, rules: dict) -> str:
    return MET if rows_count >= rules["go_pooled_min_rows"] else NOT_MET


def fchl_stations_outcome(stations_count: int, rules: dict) -> str:
    return MET if stations_count >= rules["go_min_stations"] else NOT_MET


def overall_outcome(outcomes) -> str:
    found = list(outcomes)
    if NOT_MET in found:
        return NOT_MET
    if WEAK in found:
        return WEAK
    return MET


def verdict_outcome(verdict: str, config: dict) -> str:
    mapping = spec(config)["verdict_outcomes"]
    if verdict not in mapping:
        raise frames.FrameError(f"unknown sample-sufficiency outcome {verdict!r}")
    return mapping[verdict]


def caveat_sentence(stations: pd.DataFrame, config: dict) -> str:
    methods = spec(config)
    caveats = stations.loc[stations["layer"] == methods["caveat_layer"], SITE]
    if sorted(caveats) != sorted(methods["caveat_stations"]):
        raise frames.FrameError("the caveat stations differ from the configured sentence")
    return methods["caveat_sentence"].format(n_stations=len(stations))


def figure_for(config: dict, key: str, height_mm: float):
    if height_mm > config["sizes_mm"]["max_height"]:
        raise frames.FrameError(f"{key}: the layout needs more than the page height")
    return style.new_figure(config, config[key]["width"], height_mm)
