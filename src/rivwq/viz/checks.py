from __future__ import annotations

import re
import subprocess
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from matplotlib.collections import Collection
from matplotlib.colors import to_rgba_array
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from shapely.geometry import LineString, Point
from shapely.geometry import box as shapely_box

from rivwq.viz import colour, fonts, style, text

SENTENCE_BREAK = re.compile(r"(?<!U\.S)[.!?]\s+[A-Z(]")
EXEMPT_GIDS = ("key", "map_leader")
LEADER_GIDS = ("map_leader", "leader")
FRAME_GID = "inset_frame"
GROUP_PREFIX = "group:"
LEADER_LABEL_GID = "leader_label"
LABEL_TARGET_GID = "label_target"
KEY_GID = "key"
KEY_LABEL_GID = "key_label"
TOKEN = re.compile(r"[A-Za-z0-9]+")
FRACTION_PERCENT = re.compile(
    r"(?<![0-9])0\.[0-9]+\s?%\s+(?:interval|level|confidence|coverage|nominal)\b"
)
PDFFONTS_TAIL = 5
EPS_NEEDED_FONTS = "%%DocumentNeededResources: font"
EPS_EMBEDDED_FONT = "/FontType 42"


class BuildCheckError(ValueError):
    pass


@contextmanager
def recorded_text_draws(drawn: set):
    original = Text.draw

    def recording(artist, renderer):
        drawn.add(id(artist))
        return original(artist, renderer)

    Text.draw = recording
    try:
        yield drawn
    finally:
        Text.draw = original


def drawn_text_ids(fig) -> set:
    drawn: set = set()
    with recorded_text_draws(drawn):
        fig.canvas.draw()
    return drawn


def visible_text_artists(fig) -> list[Text]:
    drawn = drawn_text_ids(fig)
    return [
        artist
        for artist in fig.findobj(Text)
        if id(artist) in drawn and artist.get_visible() and artist.get_text().strip()
    ]


def visible_texts(fig) -> list[str]:
    return [artist.get_text() for artist in visible_text_artists(fig)]


def check_size(fig, width_key: str, config: dict) -> None:
    width_mm, height_mm = style.figure_mm(fig)
    wanted = config["sizes_mm"][width_key]
    if abs(width_mm - wanted) > config["sizes_mm"]["width_tolerance"]:
        raise BuildCheckError(f"figure width {width_mm:.1f} mm is not {wanted} mm")
    if height_mm > config["sizes_mm"]["max_height"] + config["sizes_mm"]["width_tolerance"]:
        raise BuildCheckError(f"figure height {height_mm:.1f} mm is above the maximum")


def masked(label: str) -> str:
    return repr(re.sub("[0-9]", "#", label))


def font_problems(fig, font: fonts.ResolvedFont, config: dict) -> list[str]:
    wanted = config["type"]["size_pt"]
    allowed = {str(path) for path in font.files()}
    problems = []
    for artist in visible_text_artists(fig):
        label = masked(artist.get_text())
        if abs(artist.get_fontsize() - wanted) > 1e-9:
            problems.append(f"{label} at {artist.get_fontsize()} pt")
        path = Path(font_manager.findfont(artist.get_fontproperties(), fallback_to_default=False))
        if str(path) not in allowed:
            problems.append(f"{label} uses {path.name}")
    return problems


def check_fonts(fig, font: fonts.ResolvedFont, config: dict) -> None:
    problems = font_problems(fig, font, config)
    if problems:
        raise BuildCheckError(
            "text not in the resolved font at the one size: " + "; ".join(problems)
        )


def plain_characters(value: str, config: dict) -> str:
    for marker in config["text_rules"]["mathtext_markers"]:
        value = value.replace(marker, " ")
    return value


def check_glyphs(fig, font: fonts.ResolvedFont, config: dict) -> None:
    missing = set()
    for artist in visible_text_artists(fig):
        path = Path(font_manager.findfont(artist.get_fontproperties()))
        missing |= set(fonts.missing_glyphs(plain_characters(artist.get_text(), config), path))
    if missing:
        raise BuildCheckError(f"characters without a glyph in the font: {sorted(missing)}")


def visible_rgba(colours) -> np.ndarray:
    if colours is None:
        return np.zeros((0, 4))
    if isinstance(colours, str) and colours == "none":
        return np.zeros((0, 4))
    array = to_rgba_array(colours)
    return array[array[:, 3] > 0]


def line_problems(fig, config: dict) -> list[str]:
    minimum = config["lines_pt"]["minimum"] - 1e-9
    problems = []
    for artist in fig.findobj(Line2D):
        if not artist.get_visible():
            continue
        if artist.get_linestyle() not in ("None", "none", "", " ") and artist.get_linewidth() > 0:
            if len(visible_rgba(artist.get_color())) and artist.get_linewidth() < minimum:
                problems.append(f"line {artist.get_label()!r} {artist.get_linewidth()} pt")
        marker = artist.get_marker()
        edge = artist.get_markeredgewidth()
        if marker not in (None, "None", "none", "", " ") and edge > 0:
            if len(visible_rgba(artist.get_markeredgecolor())) and edge < minimum:
                problems.append(f"marker edge {artist.get_label()!r} {edge} pt")
    for artist in fig.findobj(Patch):
        if not artist.get_visible() or artist.get_linewidth() <= 0:
            continue
        if len(visible_rgba(artist.get_edgecolor())) and artist.get_linewidth() < minimum:
            problems.append(f"patch edge {type(artist).__name__} {artist.get_linewidth()} pt")
        if artist.get_hatch() and artist.get_hatch_linewidth() < minimum:
            problems.append(f"hatch {type(artist).__name__} {artist.get_hatch_linewidth()} pt")
    for artist in fig.findobj(Collection):
        if not artist.get_visible() or not len(artist.get_paths()):
            continue
        widths = np.atleast_1d(artist.get_linewidths())
        edges = visible_rgba(artist.get_edgecolors())
        if len(edges) and len(widths) and ((widths > 0) & (widths < minimum)).any():
            problems.append(f"collection {type(artist).__name__} {widths.min()} pt")
    return problems


def check_line_widths(fig, config: dict) -> None:
    problems = line_problems(fig, config)
    if problems:
        raise BuildCheckError("lines thinner than the minimum: " + "; ".join(problems[:10]))


def alpha_problems(fig) -> list[str]:
    problems = []
    for artist in fig.findobj():
        alpha = artist.get_alpha() if hasattr(artist, "get_alpha") else None
        if alpha is not None and 0 < alpha < 1:
            problems.append(f"{type(artist).__name__} alpha {alpha}")
    for artist in fig.findobj(Collection):
        for colours in (artist.get_facecolors(), artist.get_edgecolors()):
            array = visible_rgba(colours)
            if len(array) and ((array[:, 3] > 0) & (array[:, 3] < 1)).any():
                problems.append(f"{type(artist).__name__} with a partly transparent colour")
    for artist in fig.findobj(Patch):
        for colour_value in (artist.get_facecolor(), artist.get_edgecolor()):
            if 0 < colour_value[3] < 1:
                problems.append(f"{type(artist).__name__} with a partly transparent colour")
    return problems


def check_no_transparency(fig) -> None:
    problems = alpha_problems(fig)
    if problems:
        raise BuildCheckError("partial transparency is not allowed: " + "; ".join(problems[:10]))


def text_boxes(fig) -> list[tuple[str, object]]:
    artists = visible_text_artists(fig)
    renderer = fig.canvas.get_renderer()
    return [(artist.get_text(), artist.get_window_extent(renderer)) for artist in artists]


def boxes_overlap(first, second, tolerance: float) -> bool:
    return (
        first.x0 + tolerance < second.x1
        and second.x0 + tolerance < first.x1
        and first.y0 + tolerance < second.y1
        and second.y0 + tolerance < first.y1
    )


def layout_problems(fig, config: dict) -> list[str]:
    boxes = text_boxes(fig)
    dpi = fig.dpi
    tolerance = config["layout_mm"]["overlap_tolerance_pt"] * dpi / style.POINTS_PER_INCH
    margin = config["layout_mm"]["bounds_tolerance_pt"] * dpi / style.POINTS_PER_INCH
    width, height = fig.bbox.width, fig.bbox.height
    problems = []
    for label, box in boxes:
        if (
            box.x0 < -margin
            or box.y0 < -margin
            or box.x1 > width + margin
            or box.y1 > height + margin
        ):
            problems.append(f"{masked(label)} reaches outside the figure")
    for (first_label, first), (second_label, second) in combinations(boxes, 2):
        if boxes_overlap(first, second, tolerance):
            problems.append(f"{masked(first_label)} overlaps {masked(second_label)}")
    return problems


def exempt_line_ids(fig) -> set:
    found = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            found |= {id(line) for line in axis.get_gridlines()}
            found |= {id(line) for line in axis.get_ticklines(minor=False)}
            found |= {id(line) for line in axis.get_ticklines(minor=True)}
    return found


def checked_lines(fig) -> list[Line2D]:
    exempt = exempt_line_ids(fig)
    return [
        line
        for line in fig.findobj(Line2D)
        if line.get_visible()
        and id(line) not in exempt
        and line.get_gid() not in EXEMPT_GIDS
        and len(line.get_xydata())
    ]


def display_points(line: Line2D) -> np.ndarray:
    return line.get_transform().transform(np.asarray(line.get_xydata(), dtype=float))


def clip_region(line: Line2D):
    clip = line.get_clip_box() if line.get_clip_on() else None
    if clip is None:
        return None
    return shapely_box(clip.x0, clip.y0, clip.x1, clip.y1)


def shrunk(box, margin: float):
    return shapely_box(box.x0 + margin, box.y0 + margin, box.x1 - margin, box.y1 - margin)


def has_marker(line: Line2D) -> bool:
    return line.get_marker() not in (None, "None", "none", "", " ")


def has_stroke(line: Line2D) -> bool:
    return line.get_linestyle() not in ("None", "none", "", " ") and line.get_linewidth() > 0


def mark_problems(fig, boxes, config: dict) -> list[str]:
    margin = config["layout_mm"]["mark_tolerance_pt"] * fig.dpi / style.POINTS_PER_INCH
    regions = [(label, shrunk(box, margin)) for label, box in boxes]
    problems = []
    for line in checked_lines(fig):
        points = display_points(line)
        clip = clip_region(line)
        if has_marker(line):
            radius = line.get_markersize() / 2 * fig.dpi / style.POINTS_PER_INCH
            for x, y in points:
                if not np.isfinite([x, y]).all():
                    continue
                dot = Point(x, y)
                if clip is not None and not clip.buffer(radius).contains(dot):
                    continue
                spot = dot.buffer(radius)
                problems += [
                    f"{masked(label)} covers a marker"
                    for label, region in regions
                    if region.intersects(spot)
                ]
        if has_stroke(line) and len(points) > 1:
            finite = points[np.isfinite(points).all(axis=1)]
            if len(finite) < 2:
                continue
            path = LineString(finite)
            if clip is not None:
                path = path.intersection(clip)
            problems += [
                f"{masked(label)} crosses a line"
                for label, region in regions
                if region.intersects(path)
            ]
    return sorted(set(problems))


def key_shape(line: Line2D, fig):
    points = display_points(line)
    points = points[np.isfinite(points).all(axis=1)]
    radius = line.get_markersize() / 2 if has_marker(line) else line.get_linewidth() / 2
    radius *= fig.dpi / style.POINTS_PER_INCH
    if len(points) > 1 and has_stroke(line):
        return LineString(points).buffer(radius)
    return Point(points[0]).buffer(radius)


def key_problems(fig, boxes, config: dict) -> list[str]:
    margin = config["layout_mm"]["mark_tolerance_pt"] * fig.dpi / style.POINTS_PER_INCH
    regions = [(label, shrunk(box, margin)) for label, box in boxes]
    problems = []
    for line in fig.findobj(Line2D):
        if line.get_gid() != "key" or not line.get_visible() or not len(line.get_xydata()):
            continue
        shape = key_shape(line, fig)
        problems += [
            f"{masked(label)} touches a key sample"
            for label, region in regions
            if region.intersects(shape)
        ]
    return sorted(set(problems))


def rotated_key_problems(fig, config: dict) -> list[str]:
    clear = style.inches(config["layout_mm"]["key_clear_mm"]) * fig.dpi
    renderer = fig.canvas.get_renderer()
    artists = visible_text_artists(fig)
    rotated = [artist for artist in artists if artist.get_rotation() % 180 != 0]
    keys = [
        (artist.get_text(), box_shape(artist.get_window_extent(renderer)))
        for artist in artists
        if artist.get_gid() == KEY_LABEL_GID
    ]
    keys += [
        ("key sample", key_shape(line, fig))
        for line in fig.findobj(Line2D)
        if line.get_gid() == KEY_GID and line.get_visible() and len(line.get_xydata())
    ]
    problems = []
    for artist in rotated:
        box = box_shape(artist.get_window_extent(renderer))
        problems += [
            f"{masked(artist.get_text())} is closer than the limit to {masked(label)}"
            for label, shape in keys
            if box.distance(shape) < clear
        ]
    return sorted(set(problems))


def box_shape(box):
    return shapely_box(box.x0, box.y0, box.x1, box.y1)


def leader_paths(ax) -> list[LineString]:
    found = []
    for line in ax.get_lines():
        if line.get_gid() not in LEADER_GIDS or not line.get_visible():
            continue
        points = display_points(line)
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) > 1:
            found.append(LineString(points))
    return found


def crossing_problems(fig) -> list[str]:
    problems = []
    for index, ax in enumerate(fig.axes):
        for first, second in combinations(leader_paths(ax), 2):
            if first.crosses(second):
                problems.append(f"two leader lines cross in axes {index}")
    return problems


def group_tag(group: str) -> str:
    return f"{GROUP_PREFIX}{group}"


def tagged_group(artist) -> str | None:
    label = str(artist.get_label())
    if label.startswith(GROUP_PREFIX):
        return label[len(GROUP_PREFIX) :]
    return None


def group_markers(ax, fig) -> list[tuple[str, object]]:
    found = []
    for line in ax.get_lines():
        group = tagged_group(line)
        if group is None or not line.get_visible() or not has_marker(line):
            continue
        if line.get_gid() in LEADER_GIDS:
            continue
        radius = line.get_markersize() / 2 * fig.dpi / style.POINTS_PER_INCH
        for x, y in display_points(line):
            if np.isfinite([x, y]).all():
                found.append((group, Point(x, y).buffer(radius)))
    return found


def frame_regions(ax) -> list:
    regions = []
    for patch in ax.patches:
        if patch.get_gid() != FRAME_GID or not patch.get_visible():
            continue
        corners = patch.get_transform().transform(patch.get_path().vertices)
        x0, y0 = corners.min(axis=0)
        x1, y1 = corners.max(axis=0)
        regions.append(shapely_box(x0, y0, x1, y1))
    return regions


def leader_end_problems(fig, config: dict) -> list[str]:
    tolerance = config["layout_mm"]["bounds_tolerance_pt"] * fig.dpi / style.POINTS_PER_INCH
    problems = []
    for ax in fig.axes:
        markers = group_markers(ax, fig)
        frames = frame_regions(ax)
        for line in ax.get_lines():
            group = tagged_group(line)
            if line.get_gid() not in LEADER_GIDS or group is None or not line.get_visible():
                continue
            points = display_points(line)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) < 2:
                continue
            end = Point(points[-1])
            own = [spot for owner, spot in markers if owner == group]
            if not any(spot.buffer(tolerance).contains(end) for spot in own):
                problems.append(f"the leader of {group} does not end in its own marker")
            path = LineString(points)
            ends = [spot for spot in own if spot.buffer(tolerance).contains(end)]
            outside = path.difference(ends[0]) if ends else path
            for owner, spot in markers:
                if owner != group and outside.intersects(spot):
                    problems.append(f"the leader of {group} reaches a marker of {owner}")
            if any(path.intersects(region) for region in frames):
                problems.append(f"the leader of {group} enters an inset frame")
    return sorted(set(problems))


def circle_of(line: Line2D, fig) -> list[tuple[float, float, float]]:
    radius = line.get_markersize() / 2 * fig.dpi / style.POINTS_PER_INCH
    return [
        (float(x), float(y), radius) for x, y in display_points(line) if np.isfinite([x, y]).all()
    ]


def box_gap(box, circle) -> float:
    x, y, radius = circle
    nearest_x = min(max(x, box.x0), box.x1)
    nearest_y = min(max(y, box.y0), box.y1)
    return float(np.hypot(nearest_x - x, nearest_y - y)) - radius


def labelled_leader_parts(ax, fig) -> tuple[list, list, list]:
    leaders, labels, markers = [], [], []
    renderer = fig.canvas.get_renderer()
    for line in ax.get_lines():
        group = tagged_group(line)
        if not line.get_visible():
            continue
        if line.get_gid() == "leader" and group is not None:
            points = display_points(line)
            leaders.append((group, points[np.isfinite(points).all(axis=1)]))
        elif has_marker(line):
            target = line.get_gid() == LABEL_TARGET_GID
            markers += [(group, target, circle) for circle in circle_of(line, fig)]
    for item in ax.texts:
        group = tagged_group(item)
        if item.get_gid() == LEADER_LABEL_GID and group is not None and item.get_visible():
            labels.append((group, item.get_window_extent(renderer)))
    return leaders, labels, markers


def leaves_away(points, circle) -> bool:
    own = np.asarray(points[-1], dtype=float)
    outward = np.asarray(points[0], dtype=float) - own
    return float(outward @ (own - np.array(circle[:2], dtype=float))) > 0


def overlap_exemptions(fig) -> list[tuple[int, str]]:
    found = []
    for index, ax in enumerate(fig.axes):
        leaders, _, markers = labelled_leader_parts(ax, fig)
        for group, points in leaders:
            path = LineString(points)
            if any(
                owner != group and path.intersects(Point(circle[:2]).buffer(circle[2]))
                for owner, _, circle in markers
            ):
                found.append((index, group))
    return found


def leader_label_problems(fig, config: dict) -> list[str]:
    per_mm = fig.dpi / style.MM_PER_INCH
    longest = config["layout_mm"]["leader_max_mm"] * per_mm
    shortest = config["layout_mm"]["leader_min_mm"] * per_mm
    clear = config["layout_mm"]["label_clear_mm"] * per_mm
    tolerance = config["layout_mm"]["bounds_tolerance_pt"] * fig.dpi / style.POINTS_PER_INCH
    renderer = fig.canvas.get_renderer()
    problems = []
    for ax in fig.axes:
        leaders, labels, markers = labelled_leader_parts(ax, fig)
        if not leaders and not labels:
            continue
        led = {group for group, _ in leaders}
        for group, _ in labels:
            if group not in led:
                problems.append(f"the label of {group} has no leader")
        for group, points in leaders:
            end = Point(points[-1])
            targets = [circle for owner, target, circle in markers if owner == group and target]
            hit = [
                circle
                for circle in targets
                if Point(circle[:2]).buffer(circle[2] + tolerance).contains(end)
            ]
            if not hit:
                problems.append(f"the leader of {group} does not end in its random-forest marker")
            path = LineString(points)
            visible = path.length - (hit[0][2] if hit else 0.0)
            outside = path.difference(Point(hit[0][:2]).buffer(hit[0][2])) if hit else path
            if path.length > longest + tolerance:
                problems.append(f"the leader of {group} is longer than the limit")
            if visible < shortest - tolerance:
                problems.append(f"the visible leader of {group} is shorter than the limit")
            for owner, _, circle in markers:
                if owner == group:
                    continue
                spot = Point(circle[:2]).buffer(circle[2])
                if outside.intersects(spot):
                    problems.append(f"the leader of {group} crosses a marker of {owner}")
                elif path.intersects(spot) and not leaves_away(points, circle):
                    problems.append(f"the leader of {group} approaches through {owner}")
            for owner, box in labels:
                if path.intersects(shapely_box(box.x0, box.y0, box.x1, box.y1)):
                    problems.append(f"the leader of {group} crosses the label of {owner}")
        frame = ax.get_window_extent(renderer)
        for group, box in labels:
            if (
                box.x0 - frame.x0 < clear - tolerance
                or frame.x1 - box.x1 < clear - tolerance
                or box.y0 - frame.y0 < clear - tolerance
                or frame.y1 - box.y1 < clear - tolerance
            ):
                problems.append(f"the label of {group} is closer than the limit to the axes edge")
            if any(box_gap(box, circle) < clear - tolerance for _, _, circle in markers):
                problems.append(f"the label of {group} is closer than the limit to a marker")
    return sorted(set(problems))


def clipped_marker_problems(fig, config: dict) -> list[str]:
    margin = config["layout_mm"]["bounds_tolerance_pt"] * fig.dpi / style.POINTS_PER_INCH
    problems = []
    for line in fig.findobj(Line2D):
        if not line.get_visible() or not has_marker(line) or not line.get_clip_on():
            continue
        if line.get_gid() in EXEMPT_GIDS:
            continue
        clip = line.get_clip_box()
        if clip is None:
            continue
        radius = line.get_markersize() / 2 * fig.dpi / style.POINTS_PER_INCH
        for x, y in display_points(line):
            if not np.isfinite([x, y]).all():
                continue
            if (
                x - radius < clip.x0 - margin
                or x + radius > clip.x1 + margin
                or y - radius < clip.y0 - margin
                or y + radius > clip.y1 + margin
            ):
                problems.append(f"a marker of {line.get_label()!r} is clipped by its axes")
    return sorted(set(problems))


def inset_contents(ax, renderer) -> list[tuple[str, object]]:
    found = []
    for artist in ax.texts:
        if artist.get_visible() and artist.get_text().strip():
            found.append((artist.get_text(), Text.get_window_extent(artist, renderer)))
    for patch in ax.patches:
        if patch.get_gid() == style.SCALE_BAR_GID and patch.get_visible():
            found.append(("scale bar", patch.get_window_extent(renderer)))
    return found


def inset_problems(fig, config: dict) -> list[str]:
    clear = style.inches(config["layout_mm"]["inset_clear_mm"]) * fig.dpi
    renderer = fig.canvas.get_renderer()
    problems = []
    for ax in fig.axes:
        if ax.get_gid() != style.INSET_GID:
            continue
        frame = ax.get_window_extent(renderer)
        for label, box in inset_contents(ax, renderer):
            if (
                box.x0 < frame.x0 + clear
                or box.y0 < frame.y0 + clear
                or box.x1 > frame.x1 - clear
                or box.y1 > frame.y1 - clear
            ):
                problems.append(f"{masked(label)} is too close to or across its inset frame")
    return sorted(set(problems))


def check_layout(fig, config: dict) -> None:
    problems = layout_problems(fig, config)
    problems += mark_problems(fig, text_boxes(fig), config)
    problems += key_problems(fig, text_boxes(fig), config)
    problems += rotated_key_problems(fig, config)
    problems += crossing_problems(fig)
    problems += leader_end_problems(fig, config)
    problems += leader_label_problems(fig, config)
    problems += clipped_marker_problems(fig, config)
    problems += inset_problems(fig, config)
    if problems:
        raise BuildCheckError("text layout: " + "; ".join(problems[:12]))


def check_groups(input_groups, plotted_groups, config: dict) -> None:
    missing = sorted(set(input_groups) - set(plotted_groups))
    if missing:
        raise BuildCheckError(f"groups in the input are not drawn: {missing}")
    for group in config["always_drawn_groups"]:
        if group in set(input_groups) and group not in set(plotted_groups):
            raise BuildCheckError(f"{group} is in the input and is not drawn")


def close_pairs(set_names, config: dict) -> list[tuple[str, str]]:
    threshold = config["palette"]["close_grayscale_lstar"]
    pairs = []
    for first, second in combinations(sorted(set(set_names)), 2):
        one = style.set_spec(config, first)
        two = style.set_spec(config, second)
        if one["colour"] == two["colour"]:
            continue
        if abs(style.lightness(one["colour"]) - style.lightness(two["colour"])) < threshold:
            pairs.append((first, second))
    return pairs


def check_close_colours(series_by_axes: dict, config: dict) -> None:
    problems = []
    for axes_name, set_names in series_by_axes.items():
        for first, second in close_pairs(set_names, config):
            one = style.set_spec(config, first)
            two = style.set_spec(config, second)
            if one["marker"] == two["marker"] or one["line"] == two["line"]:
                problems.append(f"{first} and {second} in {axes_name}")
    if problems:
        raise BuildCheckError(
            "close grayscale colours share marker or line: " + "; ".join(problems)
        )


def check_text(fig, extra_texts, config: dict) -> None:
    try:
        text.assert_visible_clean([*visible_texts(fig), *extra_texts], config)
    except text.TextRuleError as error:
        raise BuildCheckError(str(error)) from error


def figure_key(name: str, config: dict) -> str | None:
    for key, section in config.items():
        if isinstance(section, dict) and section.get("name") == name:
            return key
    return None


def form_pattern(form: str, spec: dict) -> str:
    return spec.get("match", rf"(?<![A-Za-z0-9]){re.escape(form)}(?![A-Za-z0-9])")


def capital_letters(token: str) -> int:
    return sum(character.isupper() for character in token)


def stray_capitals(texts, config: dict) -> list[str]:
    rules = config["abbreviations"]
    known = set(rules["short_forms"]) | set(rules["units"])
    found = set()
    for value in texts:
        for token in TOKEN.findall(plain_characters(value, config)):
            if token != token.upper() or capital_letters(token) < rules["min_capital_letters"]:
                continue
            if token in known or re.match(rules["band_pattern"], token):
                continue
            found.add(token)
    return sorted(found)


def abbreviation_problems(key: str | None, texts, legend: str, config: dict) -> list[str]:
    rules = config["abbreviations"]
    joined = "\n".join(plain_characters(value, config) for value in texts)
    problems = []
    for form, spec in rules["short_forms"].items():
        if not re.search(form_pattern(form, spec), joined):
            continue
        if "figures" in spec and key not in spec["figures"]:
            problems.append(f"{form} is not allowed in this figure")
        elif not any(re.search(pattern, legend) for pattern in spec["legend"]):
            problems.append(f"{form} is not defined in the legend")
    problems += [
        f"{token} is not a registered short form" for token in stray_capitals(texts, config)
    ]
    for pattern in rules["forbidden_terms"]:
        if re.search(pattern, joined) or re.search(pattern, legend):
            problems.append(f"forbidden term {pattern}")
    for pattern in rules["drawn_forbidden"]:
        if re.search(pattern, joined):
            problems.append(f"figure text matches {pattern}")
    return problems


def check_abbreviations(spec, config: dict) -> None:
    key = figure_key(spec.name, config)
    problems = abbreviation_problems(key, visible_texts(spec.figure), spec.legend, config)
    if problems:
        raise BuildCheckError("abbreviations: " + "; ".join(problems))


def contrast_problems(pairs, config: dict) -> list[str]:
    minimum = config["classed_ratio"]["min_text_contrast"]
    return [
        f"text contrast below {minimum} on a cell"
        for foreground, background in pairs
        if colour.contrast_ratio(foreground, background) < minimum
    ]


def check_contrast(pairs, config: dict) -> None:
    problems = contrast_problems(pairs, config)
    if problems:
        raise BuildCheckError("contrast: " + "; ".join(sorted(set(problems))))


def legend_problems(title: str, legend: str, config: dict) -> list[str]:
    problems = []
    words = len(legend.split())
    if words > config["legend"]["max_words"]:
        problems.append(f"legend has {words} words")
    if not title.strip().endswith("."):
        problems.append("the title does not end with a full stop")
    if SENTENCE_BREAK.search(title.strip()[:-1]):
        problems.append("the title is more than one sentence")
    if not legend.startswith(title):
        problems.append("the legend does not start with its title")
    return problems


def check_legend(title: str, legend: str, status: list[str], config: dict) -> None:
    problems = legend_problems(title, legend, config)
    missing = [line for line in status if line not in legend]
    if missing:
        problems.append(f"legend lacks status text {missing}")
    if FRACTION_PERCENT.search(legend):
        problems.append("a level is printed as a fraction with a percent sign")
    if problems:
        raise BuildCheckError("legend: " + "; ".join(problems))


def callout_problems(fig, config: dict) -> list[str]:
    callouts = [artist for artist in visible_text_artists(fig) if artist.get_gid() == "callout"]
    rules = config["callouts"]
    problems = []
    if len(callouts) > rules["max_per_figure"]:
        problems.append(f"{len(callouts)} callouts")
    for artist in callouts:
        words = len(artist.get_text().split())
        if words > rules["max_words"]:
            problems.append(f"{masked(artist.get_text())} has {words} words")
    return problems


def check_callouts(fig, config: dict) -> None:
    problems = callout_problems(fig, config)
    if problems:
        raise BuildCheckError("callouts: " + "; ".join(problems))


def run_figure_checks(spec, font: fonts.ResolvedFont, config: dict) -> list[str]:
    check_size(spec.figure, spec.width_key, config)
    check_fonts(spec.figure, font, config)
    check_glyphs(spec.figure, font, config)
    check_line_widths(spec.figure, config)
    check_no_transparency(spec.figure)
    check_layout(spec.figure, config)
    check_callouts(spec.figure, config)
    check_text(spec.figure, [spec.legend], config)
    check_legend(spec.title, spec.legend, spec.status, config)
    check_abbreviations(spec, config)
    check_contrast(spec.contrasts, config)
    check_groups(spec.input_groups, spec.plotted_groups, config)
    check_close_colours(spec.series, config)
    return [
        "size",
        "font family and size",
        "glyphs",
        "line widths",
        "no transparency",
        "text inside the figure, no overlap with text, markers or lines",
        "no crossing leader lines, leaders end in their own markers, no clipped markers",
        "every label led to its own marker, leaders within limits crossing no marker or label",
        "short forms registered and defined in the legend, no direction words",
        "text contrast on coloured cells",
        "callouts at most three, at most eight words",
        "forbidden strings and placeholders",
        "legend length, title and status line",
        "every input group drawn",
        "close grayscale colours",
    ]


def pdf_font_problems(path: Path, font: fonts.ResolvedFont) -> list[str]:
    shown = subprocess.run(["pdffonts", str(path)], capture_output=True, text=True, check=True)
    family = font.family.replace(" ", "")
    problems = []
    rows = [line.split() for line in shown.stdout.splitlines()[2:] if line.strip()]
    if not rows:
        problems.append("no font found")
    for row in rows:
        name = row[0].split("+")[-1]
        embedded = row[-PDFFONTS_TAIL]
        if embedded != "yes":
            problems.append(f"{name} is not embedded")
        if not name.startswith(family):
            problems.append(f"{name} is not {font.family}")
    return problems


def eps_font_problems(path: Path) -> list[str]:
    content = path.read_bytes().decode("latin-1")
    problems = []
    if EPS_NEEDED_FONTS in content:
        problems.append("the EPS needs fonts it does not embed")
    if EPS_EMBEDDED_FONT not in content:
        problems.append("the EPS embeds no TrueType font")
    return problems


def check_written_fonts(pdf_path: Path, eps_path: Path, font: fonts.ResolvedFont) -> None:
    problems = pdf_font_problems(pdf_path, font) + eps_font_problems(eps_path)
    if problems:
        raise BuildCheckError("fonts in the written files: " + "; ".join(problems))
