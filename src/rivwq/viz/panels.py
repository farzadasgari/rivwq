from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass, field

import matplotlib.ticker as ticker
import numpy as np
from matplotlib.transforms import blended_transform_factory

from rivwq.viz import frames, style, text

GROUP_SPREAD = 0.24
POINT_MM = 25.4 / 72
CHAR_WIDTH_EM = 0.56
LINE_SPACING = 1.3
LIMIT_PAD = 1.25
RATIO_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]


@dataclass
class ForestRow:
    y: float
    set_name: str
    learner: str
    mean_delta: float
    gain: float | None = None
    lower: float | None = None
    upper: float | None = None
    seed_min: float | None = None
    seed_max: float | None = None
    groups: dict[str, float] = field(default_factory=dict)
    not_included: set = field(default_factory=set)
    key: dict = field(default_factory=dict)


def tick_text(value: float) -> str:
    if value >= 1:
        return f"{value:g}"
    return f"{value:.2f}".rstrip("0")


def ratio_limits(values) -> tuple[float, float]:
    finite = [value for value in values if value is not None and np.isfinite(value)]
    low = min([*finite, 1.0]) / LIMIT_PAD
    high = max([*finite, 1.0]) * LIMIT_PAD
    return low, high


def set_ratio_axis(ax, limits: tuple[float, float], config: dict, label: str) -> None:
    ax.set_xscale("log")
    ax.set_xlim(*limits)
    ticks = [tick for tick in RATIO_TICKS if limits[0] <= tick <= limits[1]]
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.FixedFormatter([tick_text(tick) for tick in ticks]))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel(label)
    ax.axvline(
        1.0,
        color=config["palette"]["reference_line"],
        linewidth=config["lines_pt"]["reference"],
        zorder=1,
    )
    ax.grid(axis="x", which="major")
    ax.set_axisbelow(True)


def group_offsets(config: dict, groups) -> dict[str, float]:
    ordered = frames.group_order(config, groups)
    if len(ordered) == 1:
        return {ordered[0]: 0.0}
    step = 2 * GROUP_SPREAD / (len(ordered) - 1)
    return {group: -GROUP_SPREAD + index * step for index, group in enumerate(ordered)}


def row_values(row: ForestRow) -> list[float]:
    values = [math.exp(row.mean_delta), *[math.exp(delta) for delta in row.groups.values()]]
    for bound in (row.lower, row.upper, row.seed_min, row.seed_max):
        if bound is not None:
            values.append(math.exp(bound))
    return values


def draw_forest_row(ax, row: ForestRow, config: dict, offsets: dict, height: float) -> None:
    colour = style.set_spec(config, row.set_name)["colour"]
    if row.seed_min is not None:
        ax.plot(
            [math.exp(row.seed_min), math.exp(row.seed_max)],
            [row.y, row.y],
            color=config["palette"]["ink_secondary"],
            linewidth=config["lines_pt"]["interval"] * 3,
            alpha=0.35,
            solid_capstyle="butt",
            zorder=2,
        )
    if row.lower is not None:
        ax.plot(
            [math.exp(row.lower), math.exp(row.upper)],
            [row.y, row.y],
            color=colour,
            linewidth=config["lines_pt"]["interval"],
            linestyle=style.line_style(config, row.set_name),
            zorder=3,
        )
    for group, delta in row.groups.items():
        marks = style.marker_style(config, row.set_name, row.learner, "group_point")
        if group in row.not_included:
            marks["marker"] = config["palette"]["not_included_marker"]
            marks["markeredgecolor"] = colour
        ax.plot(
            math.exp(delta),
            row.y + offsets[group] * height,
            alpha=config["palette"]["group_point_alpha"],
            zorder=2,
            **marks,
        )
    ax.plot(
        math.exp(row.mean_delta),
        row.y,
        zorder=4,
        **style.marker_style(config, row.set_name, row.learner, "summary"),
    )


def gain_label(ax, row: ForestRow, config: dict, prefix: str = "gain ") -> None:
    if row.gain is None:
        return
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(
        1.01,
        row.y,
        prefix + text.number(row.gain, "gain", config),
        transform=transform,
        fontsize=config["type"]["sizes_pt"]["direct_label"],
        va="center",
        ha="left",
        color=config["palette"]["ink"],
    )


def draw_forest(
    ax, rows: list[ForestRow], config: dict, height: float = 1.0, gain_prefix: str = "gain "
) -> list[dict]:
    groups = {group for row in rows for group in row.groups}
    offsets = group_offsets(config, groups) if groups else {}
    records = []
    for row in rows:
        draw_forest_row(ax, row, config, offsets, height)
        gain_label(ax, row, config, gain_prefix)
        records.extend(forest_records(row))
    return records


def forest_records(row: ForestRow) -> list[dict]:
    base = {**row.key, "learner": row.learner, "set_colour": row.set_name}
    summary = {
        **base,
        "row_kind": "summary",
        "cv_group": "",
        "delta": row.mean_delta,
        "ratio": math.exp(row.mean_delta),
        "gain": row.gain,
        "interval_lower_ratio": None if row.lower is None else math.exp(row.lower),
        "interval_upper_ratio": None if row.upper is None else math.exp(row.upper),
        "seed_min_ratio": None if row.seed_min is None else math.exp(row.seed_min),
        "seed_max_ratio": None if row.seed_max is None else math.exp(row.seed_max),
    }
    groups = [
        {
            **base,
            "row_kind": "group",
            "cv_group": group,
            "included": group not in row.not_included,
            "delta": delta,
            "ratio": math.exp(delta),
        }
        for group, delta in sorted(row.groups.items())
    ]
    return [summary, *groups]


def wrap_lines(lines: list[str], width_mm: float, size_pt: float) -> list[str]:
    characters = int(width_mm / (size_pt * POINT_MM * CHAR_WIDTH_EM))
    wrapped = []
    for line in lines:
        wrapped.extend(textwrap.wrap(line, characters))
    return wrapped


def text_height_mm(line_count: int, size_pt: float) -> float:
    return line_count * size_pt * POINT_MM * LINE_SPACING


def takeaway_lines(lines: list[str], config: dict, width_mm: float) -> list[str]:
    return wrap_lines(lines, width_mm - 4, config["type"]["sizes_pt"]["takeaway"])


def takeaway_height_mm(lines: list[str], config: dict, width_mm: float) -> float:
    wrapped = takeaway_lines(lines, config, width_mm)
    return text_height_mm(len(wrapped), config["type"]["sizes_pt"]["takeaway"]) + 3


def takeaway(fig, lines: list[str], config: dict, top: float = 0.995) -> None:
    width_mm = fig.get_size_inches()[0] * 25.4
    fig.text(
        0.01,
        top,
        "\n".join(takeaway_lines(lines, config, width_mm)),
        fontsize=config["type"]["sizes_pt"]["takeaway"],
        ha="left",
        va="top",
        color=config["palette"]["ink"],
        wrap=False,
    )


def row_labels(ax, positions: list[float], labels: list[str], config: dict) -> None:
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=config["type"]["sizes_pt"]["tick_label"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
