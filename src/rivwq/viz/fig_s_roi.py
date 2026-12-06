from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from pyproj import Geod
from shapely.geometry import Point, shape

from rivwq.viz import figure_inputs as fi
from rivwq.viz import frames, maps, output, panels, style, text

GEOGRAPHIC = "EPSG:4326"
WGS84 = Geod(ellps="WGS84")
SQUARE_METRES_PER_SQUARE_KM = 1.0e6


def local_crs(lon: float, lat: float) -> str:
    return f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m +no_defs"


def roi_status(site: str, flags: dict) -> str:
    invalid = {str(key): value for key, value in flags["extended_invalid"].items()}
    if site not in invalid:
        return "valid"
    reasons = invalid[site]["reasons"]
    if "leakage" in reasons:
        return "leakage"
    if "broken" in reasons:
        return "broken"
    raise frames.FrameError(f"station {site} is invalid for an unknown reason")


def geodesic_area_km2(geometry) -> float:
    area, _ = WGS84.geometry_area_perimeter(geometry)
    return abs(area) / SQUARE_METRES_PER_SQUARE_KM


def assert_inside_circles(site: str, projected: dict, config: dict) -> None:
    spec = config["s1"]
    centre = Point(0.0, 0.0)
    for roi, geometry in projected.items():
        limit = (spec["roi_limit_km"][roi] + spec["roi_tolerance_km"]) * maps.METRES_PER_KM
        if geometry.hausdorff_distance(centre) > limit:
            raise frames.FrameError(f"the {roi} ROI of {site} reaches beyond its circle")


def s1_data(guard, config: dict) -> dict:
    spec = config["s1"]
    station_list = fi.stations(guard, config)
    gauges = maps.station_frame(guard, config).set_index("site_no")
    flags = fi.rule_config(guard, "roi_flags.yaml")
    records = []
    for row in station_list.itertuples():
        point = gauges.loc[row.site_no, "geometry"]
        raw = fi.roi_geometry(guard, row.site_no)
        unknown = sorted(set(raw) - set(spec["roi_names"]))
        if unknown:
            raise frames.FrameError(f"unknown ROI names for {row.site_no}: {unknown}")
        status = roi_status(row.site_no, flags)
        if (spec["extended_roi"] in raw) != (status == "valid"):
            raise frames.FrameError(f"the extended ROI of {row.site_no} disagrees with its flag")
        crs = local_crs(point.x, point.y)
        shapes = {roi: shape(geometry) for roi, geometry in raw.items()}
        projected = {
            roi: gpd.GeoSeries([geometry], crs=GEOGRAPHIC).to_crs(crs).iloc[0]
            for roi, geometry in shapes.items()
        }
        assert_inside_circles(row.site_no, projected, config)
        records.append(
            {
                "site_no": row.site_no,
                "cv_group": row.cv_group,
                "river": row.river,
                "status": status,
                "rois": len(raw),
                "reach_km2": geodesic_area_km2(shapes[spec["drawn_roi"]]),
                "water": projected[spec["drawn_roi"]],
            }
        )
    return {"stations": pd.DataFrame(records), "flags": flags}


def ring(radius_m: float, points: int) -> tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2 * math.pi, points)
    return radius_m * np.cos(angles), radius_m * np.sin(angles)


def draw_panel(ax, record, config: dict) -> None:
    spec = config["s1"]
    half = spec["half_width_km"] * maps.METRES_PER_KM
    gpd.GeoSeries([record["water"]]).plot(
        ax=ax,
        facecolor=spec["water_colour"],
        edgecolor=spec["water_colour"],
        linewidth=config["lines_pt"]["minimum"],
        zorder=2,
    )
    for radius in spec["rings_km"]:
        xs, ys = ring(radius * maps.METRES_PER_KM, spec["ring_points"])
        ax.plot(
            xs,
            ys,
            color=spec["ring_colour"],
            linewidth=config["lines_pt"]["minimum"],
            zorder=3,
        )
    ax.plot(
        0.0,
        0.0,
        marker="o",
        markersize=spec["gauge_pt"],
        markerfacecolor=spec["gauge_colour"],
        markeredgecolor=spec["gauge_edge"],
        markeredgewidth=config["markers_pt"]["edge"],
        linestyle="none",
        zorder=4,
    )
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    maps.frame_axes(ax, config)


def tag_text(status: str, fig, width_mm: float, config: dict) -> str:
    spec = config["s1"]
    one_line = text.fill(spec["tag"], {"status": spec["status_words"][status]}, config)
    lines = panels.wrap_measured(fig, one_line, width_mm)
    return "\n".join(lines)


def draw_key(fig, config: dict, mm_per_metre: float) -> None:
    spec = config["s1"]
    box = spec["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    top = box["key_top_mm"]
    centre = top + style.points_to_mm(config["type"]["size_pt"]) / 2 + 0.4
    swatch = config["layout_mm"]["key_line"]
    x = box["key_x_mm"]
    fig.add_artist(
        Rectangle(
            (x / width_mm, 1 - (centre + 1.2) / height_mm),
            swatch / width_mm,
            2.4 / height_mm,
            transform=fig.transFigure,
            facecolor=spec["water_colour"],
            edgecolor=spec["water_colour"],
            linewidth=config["lines_pt"]["minimum"],
        )
    )
    x = key_label(fig, x + swatch, top, spec["key_water"], config)
    ring_marks = {"color": spec["ring_colour"], "linewidth": config["lines_pt"]["minimum"]}
    gauge_marks = {
        "marker": "o",
        "markersize": spec["gauge_pt"],
        "markerfacecolor": spec["gauge_colour"],
        "markeredgecolor": spec["gauge_edge"],
        "markeredgewidth": config["markers_pt"]["edge"],
        "linestyle": "none",
    }
    x = panels.marker_key(
        fig, x, top, [(ring_marks | {"linestyle": "-"}, spec["key_rings"])], config
    )
    x = panels.marker_key(fig, x, top, [(gauge_marks, spec["key_gauge"])], config)
    length_mm = spec["scale_km"] * maps.METRES_PER_KM * mm_per_metre
    fig.add_artist(
        Rectangle(
            (x / width_mm, 1 - (centre + 0.5) / height_mm),
            length_mm / width_mm,
            1.0 / height_mm,
            transform=fig.transFigure,
            facecolor=config["palette"]["ink"],
            edgecolor=config["palette"]["ink"],
            linewidth=config["lines_pt"]["minimum"],
            gid=style.SCALE_BAR_GID,
        )
    )
    key_label(fig, x + length_mm, top, f"{spec['scale_km']:g} km", config)


def key_label(fig, x_mm: float, top_mm: float, label: str, config: dict) -> float:
    width_mm, height_mm = style.figure_mm(fig)
    gap = config["layout_mm"]["text_gap"]
    shown = fig.text(
        (x_mm + gap) / width_mm,
        1 - top_mm / height_mm,
        label,
        ha="left",
        va="top",
        color=config["palette"]["ink"],
    )
    return x_mm + gap + panels.text_width_mm(fig, shown) + config["layout_mm"]["key_gap"]


def panel_boxes(count: int, config: dict) -> list[tuple[float, float]]:
    spec = config["s1"]
    box = spec["layout"]
    found = []
    for index in range(count):
        row, column = divmod(index, spec["columns"])
        left = box["left_mm"] + column * box["column_mm"] + (box["column_mm"] - box["map_mm"]) / 2
        top = box["top_mm"] + row * box["row_mm"] + box["title_mm"]
        found.append((left, top))
    return found


def legend_values(stations: pd.DataFrame, config: dict) -> dict:
    spec = config["s1"]
    smallest = stations.loc[stations["reach_km2"].idxmin()]
    leaking = stations[stations["status"] == "leakage"]
    rivers = sorted(leaking["river"])
    combinations = len(stations) * len(spec["roi_names"])
    return {
        "n_stations": str(len(stations)),
        "n_rows": str(math.ceil(len(stations) / spec["columns"])),
        "n_columns": str(spec["columns"]),
        "width_km": f"{2 * spec['half_width_km']:g}",
        "n_valid": str(int((stations["status"] == "valid").sum())),
        "n_broken": str(int((stations["status"] == "broken").sum())),
        "n_leak": str(len(leaking)),
        "leak_rivers": " and ".join([", ".join(rivers[:-1]), rivers[-1]])
        if len(rivers) > 1
        else "".join(rivers),
        "extracted": str(int(stations["rois"].sum())),
        "combinations": str(combinations),
        "smallest_site": smallest["site_no"],
        "smallest_river": smallest["river"],
        "smallest_area": f"{smallest['reach_km2']:.{spec['area_digits']}f}",
    }


def draw_s1(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s1"]
    box = spec["layout"]
    stations = data["stations"]
    row_count = math.ceil(len(stations) / spec["columns"])
    fig = fi.figure_for(config, "s1", box["top_mm"] + row_count * box["row_mm"])
    width_mm, height_mm = style.figure_mm(fig)
    records = []
    mm_per_metre = None
    for record, (left, top) in zip(
        stations.to_dict("records"), panel_boxes(len(stations), config), strict=True
    ):
        ax = style.axes_top_mm(fig, left, top, box["map_mm"], box["map_mm"])
        draw_panel(ax, record, config)
        mm_per_metre = maps.axes_mm_per_unit(ax)
        centre = left + box["map_mm"] / 2
        fig.text(
            centre / width_mm,
            1 - (top - box["title_mm"]) / height_mm,
            f"{record['site_no']}\n{record['river']}",
            ha="center",
            va="top",
            linespacing=1.05,
        )
        fig.text(
            centre / width_mm,
            1 - (top + box["map_mm"] + box["tag_gap_mm"]) / height_mm,
            tag_text(record["status"], fig, box["tag_width_mm"], config),
            ha="center",
            va="top",
            linespacing=1.05,
        )
        records.append(
            {
                "site_no": record["site_no"],
                "cv_group": record["cv_group"],
                "river": record["river"],
                "extended_roi_status": record["status"],
                "rois_extracted": record["rois"],
                "reach_area_km2": record["reach_km2"],
                "source_file": "figure_inputs/roi_geometries; config/roi_flags.yaml",
            }
        )
    draw_key(fig, config, mm_per_metre)
    title = spec["title"]
    body = text.fill(spec["legend"], legend_values(stations, config), config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s1", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs", "sites", "rule_configs"],
        status=text.figure_status("s1", config),
        notes={"tags": int(len(records))},
    )


def build_s1(guard, config: dict) -> output.FigureSpec:
    return draw_s1(s1_data(guard, config), config)
