from __future__ import annotations

import math
from dataclasses import dataclass, field

import matplotlib.ticker as ticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path
from matplotlib.transforms import blended_transform_factory

from rivwq.viz import checks, colour, frames, style, text

GROUP_SPREAD = 0.28
LIMIT_PAD = 1.2
RATIO_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
LABEL_LINESPACING = 1.05
OUTLINED_GID = "pooled_marker"


@dataclass
class ForestRow:
    y: float
    set_name: str
    learner: str
    mean_delta: float
    gain: float | None = None
    lower: float | None = None
    upper: float | None = None
    seeds: list[float] = field(default_factory=list)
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
    values += [math.exp(delta) for delta in row.seeds]
    for bound in (row.lower, row.upper):
        if bound is not None:
            values.append(math.exp(bound))
    return values


def draw_forest_row(ax, row: ForestRow, config: dict, offsets: dict, height: float) -> None:
    spec = style.set_spec(config, row.set_name)
    for group, delta in row.groups.items():
        marks = style.group_point_style(config, row.set_name, row.learner)
        if group in row.not_included:
            marks = {
                "marker": config["palette"]["not_included_marker"],
                "markersize": config["markers_pt"]["seed_tick"],
                "markeredgecolor": spec["tint"],
                "markeredgewidth": config["markers_pt"]["edge"],
                "linestyle": "none",
            }
        ax.plot(math.exp(delta), row.y + offsets[group] * height, zorder=2, **marks)
    for delta in row.seeds:
        ax.plot(
            math.exp(delta),
            row.y,
            marker="|",
            markersize=config["markers_pt"]["seed_tick_tall"],
            markeredgecolor=spec["colour"],
            markeredgewidth=config["markers_pt"]["edge"],
            linestyle="none",
            zorder=5,
        )
    if row.lower is not None:
        ax.plot(
            [math.exp(row.lower), math.exp(row.upper)],
            [row.y, row.y],
            color=spec["colour"],
            linewidth=config["lines_pt"]["interval"],
            linestyle=style.line_style(config, row.set_name),
            solid_capstyle="butt",
            zorder=3,
        )
    ax.plot(
        math.exp(row.mean_delta),
        row.y,
        zorder=4,
        **style.marker_style(config, row.set_name, row.learner, "summary"),
    )


def gain_label(ax, row: ForestRow, config: dict, x: float = 1.02, prefix: str = "") -> None:
    if row.gain is None:
        return
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(
        x,
        row.y,
        prefix + text.number(row.gain, "gain", config),
        transform=transform,
        va="center",
        ha="left",
        color=config["palette"]["ink"],
    )


def draw_forest(
    ax, rows: list[ForestRow], config: dict, height: float = 1.0, gains: bool = True
) -> list[dict]:
    groups = {group for row in rows for group in row.groups}
    offsets = group_offsets(config, groups) if groups else {}
    records = []
    for row in rows:
        draw_forest_row(ax, row, config, offsets, height)
        if gains:
            gain_label(ax, row, config)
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
    }
    seeds = [
        {
            **base,
            "row_kind": "split_seed",
            "cv_group": "",
            "split_seed": index,
            "delta": delta,
            "ratio": math.exp(delta),
        }
        for index, delta in enumerate(row.seeds)
    ]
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
    return [summary, *seeds, *groups]


def row_labels(ax, positions: list[float], labels: list[str], config: dict) -> None:
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def symmetric_log_limit(values, config: dict) -> float:
    step = config["colormaps"]["ratio_limit_step_ln"]
    largest = max(abs(math.log(value)) for value in values)
    return step * math.ceil(largest / step)


def text_width_mm(fig, artist) -> float:
    renderer = fig.canvas.get_renderer()
    return artist.get_window_extent(renderer).width / fig.dpi * style.MM_PER_INCH


def marker_key(fig, x_mm: float, top_mm: float, entries: list[tuple[dict, str]], config: dict):
    width_mm, height_mm = style.figure_mm(fig)
    layout = config["layout_mm"]
    marker_mm = style.points_to_mm(config["markers_pt"]["summary"])
    centre_mm = top_mm + style.points_to_mm(config["type"]["size_pt"]) / 2 + 0.4
    x = x_mm
    for marks, label in entries:
        sample_mm = layout["key_line"] if is_line(marks) else marker_mm
        xs = [x, x + sample_mm] if is_line(marks) else [x + marker_mm / 2]
        fig.add_artist(
            Line2D(
                [value / width_mm for value in xs],
                [1 - centre_mm / height_mm] * len(xs),
                transform=fig.transFigure,
                gid="key",
                **marks,
            )
        )
        shown = fig.text(
            (x + sample_mm + layout["text_gap"]) / width_mm,
            1 - top_mm / height_mm,
            label,
            ha="left",
            va="top",
            color=config["palette"]["ink"],
            gid=checks.KEY_LABEL_GID,
        )
        x += sample_mm + layout["text_gap"] + text_width_mm(fig, shown) + layout["key_gap"]
    return x


def is_line(marks: dict) -> bool:
    return marks.get("linestyle", "none") not in ("none", "None", "")


def learner_key(fig, x_mm: float, top_mm: float, config: dict, set_name: str = "Full"):
    entries = [
        (
            style.marker_style(config, set_name, learner, "summary"),
            frames.display(config, "learners", learner),
        )
        for learner in config["learners"]["order"]
    ]
    return marker_key(fig, x_mm, top_mm, entries, config)


def plain_ticks(ax, axis: str, values) -> None:
    labels = [text.tick(value) for value in values]
    if axis == "x":
        ax.set_xticks(values)
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(values)
        ax.set_yticklabels(labels)


def wrap_tokens(label: str) -> list[str]:
    tokens = []
    for word in label.split():
        parts = word.split("-")
        tokens += [part + "-" for part in parts[:-1]] + [parts[-1]]
    return tokens


def joined(current: str, token: str) -> str:
    if not current:
        return token
    if current.endswith("-"):
        return current + token
    return f"{current} {token}"


def wrap_measured(fig, label: str, width_mm: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for token in wrap_tokens(label):
        trial = joined(current, token)
        probe = fig.text(0, 0, trial)
        fits = text_width_mm(fig, probe) <= width_mm
        probe.remove()
        if fits or not current:
            current = trial
        else:
            lines.append(current)
            current = token
    if current:
        lines.append(current)
    return lines


def box_entry(start, end, box) -> float:
    entry = 0.0
    for low, high, origin, step in (
        (box.x0, box.x1, start[0], end[0] - start[0]),
        (box.y0, box.y1, start[1], end[1] - start[1]),
    ):
        if step == 0:
            continue
        entry = max(entry, min((low - origin) / step, (high - origin) / step))
    return min(max(entry, 0.0), 1.0)


def leader_end(ax, point, shown, config: dict):
    ax.apply_aspect()
    renderer = ax.figure.canvas.get_renderer()
    gap = config["layout_mm"]["leader_gap_pt"] * ax.figure.dpi / style.POINTS_PER_INCH
    box = shown.get_window_extent(renderer).padded(gap)
    start = ax.transData.transform(point)
    end = ax.transData.transform(shown.get_position())
    entry = box_entry(start, end, box)
    return ax.transData.inverted().transform(start + entry * (end - start))


def callout(ax, point, place, label: str, config: dict, ha: str = "left", va: str = "center"):
    shown = ax.text(*place, label, ha=ha, va=va, color=config["palette"]["ink"], zorder=7)
    shown.set_gid("callout")
    end = leader_end(ax, point, shown, config)
    ax.add_line(
        Line2D(
            [point[0], end[0]],
            [point[1], end[1]],
            color=config["palette"]["ink_secondary"],
            linewidth=config["lines_pt"]["minimum"],
            gid="leader",
            zorder=6,
        )
    )
    return shown


def change_arrow(ax, start, end, config: dict, colour: str | None = None, zorder: float = 2):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=config["arrows"]["head"],
        color=colour or config["arrows"]["colour"],
        linewidth=config["arrows"]["width_pt"],
        shrinkA=config["arrows"]["shrink_pt"],
        shrinkB=config["arrows"]["shrink_pt"],
        zorder=zorder,
    )
    ax.add_patch(arrow)
    return arrow


def outlined_marker(ax, point, set_name: str, learner: str, config: dict, zorder: float) -> None:
    spec = style.set_spec(config, set_name)
    sizes = config["markers_pt"]
    outline = sizes["edge"]
    filled = config["palette"]["learners"][learner]["fill"] == "filled"
    face = spec["colour"] if filled else config["palette"]["surface"]
    ax.plot(
        *point,
        marker=spec["marker"],
        markersize=sizes["pooled_outlined"],
        markerfacecolor=face,
        markeredgecolor=config["palette"]["ink"],
        markeredgewidth=outline,
        linestyle="none",
        gid=OUTLINED_GID,
        zorder=zorder,
    )
    if filled:
        return
    ring = sizes["pooled_ring"]
    ax.plot(
        *point,
        marker=spec["marker"],
        markersize=sizes["pooled_outlined"] - outline - ring,
        markerfacecolor=config["palette"]["surface"],
        markeredgecolor=spec["colour"],
        markeredgewidth=ring,
        linestyle="none",
        gid=OUTLINED_GID,
        zorder=zorder,
    )


def marker_circles(ax) -> list[tuple[float, float, float]]:
    fig = ax.figure
    circles = []
    for line in ax.get_lines():
        if line.get_marker() in (None, "None", "none", "", " ") or not line.get_visible():
            continue
        radius = line.get_markersize() / 2 * fig.dpi / style.POINTS_PER_INCH
        for x, y in line.get_transform().transform(np.asarray(line.get_xydata(), dtype=float)):
            if np.isfinite([x, y]).all():
                circles.append((x, y, radius))
    return circles


def stroke_paths(ax) -> list:
    found = []
    for line in ax.get_lines():
        if line.get_linestyle() in ("None", "none", "", " ") or not line.get_visible():
            continue
        if line.get_gid() in ("map_leader", "key"):
            continue
        found.append(line.get_transform().transform_path(line.get_path()))
    return found


def box_hits_circle(box, circle) -> bool:
    x, y, radius = circle
    nearest_x = min(max(x, box.x0), box.x1)
    nearest_y = min(max(y, box.y0), box.y1)
    return (nearest_x - x) ** 2 + (nearest_y - y) ** 2 < radius**2


def boxes_touch(first, second) -> bool:
    return (
        first.x0 < second.x1
        and second.x0 < first.x1
        and first.y0 < second.y1
        and second.y0 < first.y1
    )


def place_label(ax, x: float, y: float, label: str, candidates: list, colour: str, placed: list):
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    circles = marker_circles(ax)
    strokes = stroke_paths(ax)
    axes_box = ax.get_window_extent(renderer)
    first = None
    for dx, dy, align in candidates:
        shown = ax.text(x + dx, y + dy, label, ha=align, va="center", color=colour, zorder=5)
        box = shown.get_window_extent(renderer)
        inside = (
            box.x0 >= axes_box.x0
            and box.x1 <= axes_box.x1
            and box.y0 >= axes_box.y0
            and box.y1 <= axes_box.y1
        )
        clear = inside and not any(box_hits_circle(box, circle) for circle in circles)
        clear = clear and not any(boxes_touch(box, other) for other in placed)
        clear = clear and not any(path.intersects_bbox(box, filled=False) for path in strokes)
        if clear:
            placed.append(box)
            if first is not None:
                first.remove()
            return shown
        if first is None:
            first = shown
        else:
            shown.remove()
    placed.append(first.get_window_extent(renderer))
    return first


def classed_bar(fig, box_mm, label: str, config: dict):
    edges = config["classed_ratio"]["edges"]
    colours = colour.classed_colours(config)
    ax = style.axes_top_mm(fig, *box_mm)
    for index, rgb in enumerate(colours):
        ax.add_patch(
            Rectangle((index, 0), 1, 1, facecolor=rgb, edgecolor=config["palette"]["surface"])
        )
    ax.set_xlim(0, len(colours))
    ax.set_ylim(0, 1)
    plain_ticks(ax, "x", list(range(1, len(edges) + 1)))
    ax.set_xticklabels([text.tick(edge) for edge in edges])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(label)
    return ax


def classed_edges_text(config: dict) -> str:
    shown = [text.tick(edge) for edge in config["classed_ratio"]["edges"]]
    return ", ".join(shown[:-1]) + " and " + shown[-1]


def ring_candidates(radii: list[float], angles: list[float]) -> list[tuple[float, float, str]]:
    found = []
    for radius in radii:
        for angle in angles:
            dx = radius * math.cos(math.radians(angle))
            dy = radius * math.sin(math.radians(angle))
            align = "center" if abs(dx) < radius * 0.3 else ("left" if dx > 0 else "right")
            found.append((dx, dy, align))
    return found


def segment_hits_circle(start, end, circle) -> bool:
    x, y, radius = circle
    point = np.array([x, y], dtype=float)
    first, second = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    step = second - first
    length = float(step @ step)
    share = 0.0 if length == 0 else float(np.clip((point - first) @ step / length, 0, 1))
    nearest = first + share * step
    return float(np.hypot(*(nearest - point))) < radius


def segments_cross(first, second) -> bool:
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    a, b = first
    c, d = second
    return turn(a, b, c) * turn(a, b, d) < 0 and turn(c, d, a) * turn(c, d, b) < 0


def leader_hits_markers(start, end, allowed, circles, radius: float = 0.0) -> bool:
    others = [
        circle
        for circle in circles
        if all(np.hypot(circle[0] - x, circle[1] - y) > 1 for x, y in allowed)
    ]
    start = np.asarray(start, dtype=float)
    step = np.asarray(end, dtype=float) - start
    length = float(np.hypot(*step))
    if length <= radius:
        return False
    unit = step / length
    exit_point = start + radius * unit
    for circle in others:
        if segment_hits_circle(exit_point, end, circle):
            return True
        centre = np.array(circle[:2], dtype=float)
        if segment_hits_circle(start, end, circle) and float(unit @ (start - centre)) <= 0:
            return True
    return False


def box_to_circle(box, circle) -> float:
    x, y, radius = circle
    nearest_x = min(max(x, box.x0), box.x1)
    nearest_y = min(max(y, box.y0), box.y1)
    return float(np.hypot(nearest_x - x, nearest_y - y)) - radius


def fits_placed(option: dict, boxes: list, leaders: list) -> bool:
    box, start, end = option["box"], option["start"], option["end"]
    if any(boxes_touch(option["spaced"], other) for other in boxes):
        return False
    path = Path([start, end])
    if any(path.intersects_bbox(other, filled=True) for other in boxes):
        return False
    if any(Path(list(leader)).intersects_bbox(box, filled=True) for leader in leaders):
        return False
    return not any(segments_cross((start, end), leader) for leader in leaders)


def label_options(ax, item, candidates, config: dict, scene: dict) -> list[dict]:
    x, y, label, partners, _ = item
    renderer = ax.figure.canvas.get_renderer()
    dpi = ax.figure.dpi
    per_mm = dpi / style.MM_PER_INCH
    gap = config["layout_mm"]["leader_gap_pt"] * dpi / style.POINTS_PER_INCH
    longest = config["layout_mm"]["leader_max_mm"] * per_mm
    shortest = config["layout_mm"]["leader_min_mm"] * per_mm
    clear = config["layout_mm"]["label_clear_mm"] * per_mm
    own = ax.transData.transform((x, y))
    group_points = [own, *ax.transData.transform(partners)] if partners else [own]
    radius = next(
        circle[2]
        for circle in scene["circles"]
        if np.hypot(circle[0] - own[0], circle[1] - own[1]) <= 1
    )
    room = scene["axes"].padded(-clear)
    spacing = config["layout_mm"]["label_gap_mm"] * per_mm
    anchor = ax.transAxes.inverted().transform(own)
    options = []
    for dx, dy, align in candidates:
        probe = ax.text(
            anchor[0] + dx,
            anchor[1] + dy,
            label,
            transform=ax.transAxes,
            ha=align,
            va="center",
            linespacing=LABEL_LINESPACING,
        )
        box = probe.get_window_extent(renderer)
        probe.remove()
        padded = box.padded(gap)
        centre = padded.get_points().mean(axis=0)
        end = own + box_entry(own, centre, padded) * (centre - own)
        inside = box.x0 >= room.x0 and box.x1 <= room.x1 and box.y0 >= room.y0 and box.y1 <= room.y1
        if not inside:
            continue
        if any(box_to_circle(box, circle) < clear for circle in scene["circles"]):
            continue
        if any(path.intersects_bbox(box, filled=False) for path in scene["strokes"]):
            continue
        length = float(np.hypot(*(end - own)))
        if length > longest or length - radius < shortest:
            continue
        if leader_hits_markers(own, end, group_points, scene["circles"], radius):
            continue
        position = (anchor[0] + dx, anchor[1] + dy)
        options.append(
            {
                "box": box,
                "spaced": box.padded(spacing),
                "start": own,
                "end": end,
                "position": position,
                "align": align,
            }
        )
    return options


def ranked_options(index: int, fitting: dict, boxes: list, leaders: list) -> list[dict]:
    scored = []
    for rank, option in enumerate(fitting[index]):
        trial_boxes = [*boxes, option["box"]]
        trial_leaders = [*leaders, (option["start"], option["end"])]
        left = [
            sum(fits_placed(other, trial_boxes, trial_leaders) for other in found)
            for key, found in fitting.items()
            if key != index
        ]
        scored.append((min(left, default=1) == 0, rank, option))
    return [option for _, _, option in sorted(scored, key=lambda item: item[:2])]


def place_all(options: list, chosen: dict, budget: list) -> dict | None:
    if len(chosen) == len(options):
        return chosen
    budget[0] -= 1
    if budget[0] < 0:
        return None
    boxes = [option["box"] for option in chosen.values()]
    leaders = [(option["start"], option["end"]) for option in chosen.values()]
    fitting = {
        index: [option for option in found if fits_placed(option, boxes, leaders)]
        for index, found in enumerate(options)
        if index not in chosen
    }
    index = min(fitting, key=lambda key: (len(fitting[key]), key))
    for option in ranked_options(index, fitting, boxes, leaders):
        found = place_all(options, {**chosen, index: option}, budget)
        if found is not None:
            return found
    return None


def raise_overlapped_targets(ax, zorder: float) -> None:
    fig = ax.figure
    spots = []
    for line in ax.get_lines():
        group = checks.tagged_group(line)
        if group is None or line.get_marker() in (None, "None", "none", "", " "):
            continue
        spots += [(group, line, circle) for circle in checks.circle_of(line, fig)]
    for group, line, (x, y, radius) in spots:
        if line.get_gid() != checks.LABEL_TARGET_GID:
            continue
        if any(
            owner != group and np.hypot(cx - x, cy - y) < radius + other_radius
            for owner, _, (cx, cy, other_radius) in spots
        ):
            line.set_zorder(zorder)


def leader_labels(ax, items: list, candidates: list, config: dict) -> list:
    renderer = ax.figure.canvas.get_renderer()
    scene = {
        "axes": ax.get_window_extent(renderer),
        "circles": marker_circles(ax),
        "strokes": stroke_paths(ax),
    }
    options = [label_options(ax, item, candidates, config, scene) for item in items]
    chosen = place_all(options, {}, [config["layout_mm"]["label_search_budget"]])
    if chosen is None:
        raise frames.FrameError("no clear place for every label of the panel")
    shown = []
    for index, (x, y, label, _, group) in enumerate(items):
        option = chosen[index]
        data_end = ax.transData.inverted().transform(option["end"])
        ax.add_line(
            Line2D(
                [data_end[0], x],
                [data_end[1], y],
                color=config["palette"]["ink_secondary"],
                linewidth=config["lines_pt"]["minimum"],
                gid="leader",
                label=checks.group_tag(group),
                zorder=2,
            )
        )
        label_text = ax.text(
            *option["position"],
            label,
            transform=ax.transAxes,
            ha=option["align"],
            va="center",
            color=config["palette"]["ink"],
            linespacing=LABEL_LINESPACING,
            zorder=6,
        )
        label_text.set_gid(checks.LEADER_LABEL_GID)
        label_text.set_label(checks.group_tag(group))
        shown.append(label_text)
    return shown


def padded(values, include_zero: bool = True) -> tuple[float, float]:
    finite = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    low, high = finite.min(), finite.max()
    if include_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    pad = 0.06 * (high - low)
    return low - pad, high + pad


def set_linear_x(ax, limits: tuple[float, float], config: dict) -> None:
    ax.set_xlim(*limits)
    locator = ticker.MaxNLocator(config["supplement"]["x_tick_count"])
    ticks = [value for value in locator.tick_values(*limits) if limits[0] <= value <= limits[1]]
    plain_ticks(ax, "x", ticks)


def zero_line(ax, config: dict) -> None:
    ax.axvline(
        0,
        color=config["palette"]["reference_line"],
        linewidth=config["lines_pt"]["reference"],
        zorder=1,
    )
    ax.grid(axis="x")
    ax.set_axisbelow(True)
