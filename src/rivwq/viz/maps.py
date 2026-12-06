from __future__ import annotations

import io
import json
import math
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Polygon, Rectangle
from shapely.geometry import Point

from rivwq.viz import frames, style

SHAPEFILE_PARTS = ("shp", "shx", "dbf", "prj", "cpg")
GEOGRAPHIC = "EPSG:4326"
METRES_PER_KM = 1000.0
NICE_MANTISSAS = (1, 2, 5)
SIZE_KEYS = 3


class MapJoinError(ValueError):
    pass


def shapefile(guard, source: str, stem: str) -> gpd.GeoDataFrame:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for suffix in SHAPEFILE_PARTS:
            archive.writestr(
                f"{stem}.{suffix}", guard.verified_bytes(source, f"{stem}/{stem}.{suffix}")
            )
    return gpd.read_file(io.BytesIO(buffer.getvalue()))


def geojson(guard, source: str, name: str) -> gpd.GeoDataFrame:
    return gpd.read_file(io.BytesIO(guard.verified_bytes(source, name)))


def basemap(guard, config: dict) -> dict:
    spec = config["maps"]
    states = shapefile(guard, "naturalearth", spec["layers"]["states"])
    countries = shapefile(guard, "naturalearth", spec["layers"]["countries"])
    rivers = shapefile(guard, "naturalearth", spec["layers"]["rivers"])
    detail = shapefile(guard, "naturalearth", spec["layers"]["rivers_detail"])
    huc4 = geojson(guard, "wbd", spec["layers"]["huc4"])
    kept = spec["admin_1_countries"]
    home = states[states["adm0_a3"] == spec["home_country"]].union_all()
    inside = gpd.clip(rivers, home)
    return {
        "states": states[states["adm0_a3"].isin(kept)],
        "countries": countries[~countries[spec["country_code_field"]].isin(kept)],
        "rivers": inside[inside["scalerank"] <= spec["river_rank_main"]],
        "rivers_detail": pd.concat(
            [inside, gpd.clip(detail[detail["scalerank"] <= spec["river_rank_detail"]], home)],
            ignore_index=True,
        ),
        "huc4": huc4,
    }


def station_frame(guard, config: dict) -> gpd.GeoDataFrame:
    sites = yaml.safe_load(guard.verified_bytes("sites", "sites.yaml"))
    gauges = json.loads(guard.verified_bytes("sites", "rois/gauges.geojson"))
    points = {}
    for feature in gauges["features"]:
        site = str(feature["properties"]["site_no"])
        if site in points:
            raise MapJoinError(f"station {site} appears twice in gauges.geojson")
        points[site] = Point(feature["geometry"]["coordinates"])
    records = []
    for layer, rows in sites["layers"].items():
        for row in rows:
            site = str(row["site_no"])
            if site not in points:
                raise MapJoinError(f"station {site} has no gauge point")
            records.append(
                {
                    "site_no": site,
                    "layer": layer,
                    "cv_group": row["cv_group"],
                    "basin_group": basin_code(row["basin_group"]),
                    "state": row["state"],
                    "turbidity": bool(row["targets"].get("turbidity", False)),
                    "dissolved_oxygen": bool(row["targets"].get("dissolved_oxygen", False)),
                    "geometry": points[site],
                }
            )
    extra = sorted(set(points) - {record["site_no"] for record in records})
    if extra:
        raise MapJoinError(f"gauge points without a station in sites.yaml: {extra}")
    return gpd.GeoDataFrame(records, geometry="geometry", crs=GEOGRAPHIC)


def basin_code(value) -> str:
    code = str(value)
    if len(code) != 4 or not code.isdigit():
        raise MapJoinError(f"basin code {value!r} is not a four-digit HUC4 code")
    return code


def group_codes(stations: pd.DataFrame) -> dict[str, list[str]]:
    codes: dict[str, list[str]] = {}
    for row in stations.itertuples():
        found = codes.setdefault(row.cv_group, [])
        if row.basin_group not in found:
            found.append(row.basin_group)
    return {group: sorted(found) for group, found in sorted(codes.items())}


def group_basins(
    huc4: gpd.GeoDataFrame, codes: dict[str, list[str]], field: str
) -> gpd.GeoDataFrame:
    owners: dict[str, str] = {}
    for group, group_codes_list in codes.items():
        for code in group_codes_list:
            if code in owners and owners[code] != group:
                raise MapJoinError(f"HUC4 {code} belongs to {owners[code]} and {group}")
            owners[code] = group
    available = set(huc4[field].astype(str))
    missing = sorted(set(owners) - available)
    if missing:
        raise MapJoinError(f"HUC4 codes missing from the basin file: {missing}")
    rows = []
    for group, group_codes_list in codes.items():
        chosen = huc4[huc4[field].astype(str).isin(group_codes_list)]
        rows.append(
            {"cv_group": group, "codes": ";".join(group_codes_list), "geometry": chosen.union_all()}
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=huc4.crs)


def projected(frame: gpd.GeoDataFrame, crs: str) -> gpd.GeoDataFrame:
    return frame.to_crs(crs)


def draw_land(ax, layers: dict, config: dict) -> None:
    colours = config["maps"]["colours"]
    width = config["lines_pt"]["map"]
    layers["countries"].plot(ax=ax, color=colours["land_other"], linewidth=0, zorder=1)
    other = layers["states"][layers["states"]["adm0_a3"] != config["maps"]["home_country"]]
    home = layers["states"][layers["states"]["adm0_a3"] == config["maps"]["home_country"]]
    other.plot(ax=ax, color=colours["land_other"], linewidth=0, zorder=1)
    home.plot(
        ax=ax, color=colours["land"], edgecolor=colours["state_line"], linewidth=width, zorder=2
    )
    gpd.GeoSeries([home.union_all()], crs=home.crs).boundary.plot(
        ax=ax, color=colours["country_line"], linewidth=width, zorder=3
    )


def draw_rivers(ax, rivers: gpd.GeoDataFrame, config: dict, zorder: float = 4) -> None:
    rivers.plot(
        ax=ax,
        color=config["maps"]["colours"]["river"],
        linewidth=config["lines_pt"]["map"],
        zorder=zorder,
    )


def draw_basins(ax, basins: gpd.GeoDataFrame, config: dict, zorder: float = 2.5) -> None:
    colours = config["maps"]["colours"]
    basins.plot(
        ax=ax,
        color=colours["basin_fill"],
        edgecolor=colours["basin_edge"],
        linewidth=config["lines_pt"]["map"],
        zorder=zorder,
    )


def set_extent(ax, bounds, pad_fraction=0.0) -> None:
    x0, y0, x1, y1 = bounds
    pads = pad_fraction if isinstance(pad_fraction, list) else [pad_fraction] * 4
    width, height = x1 - x0, y1 - y0
    ax.set_xlim(x0 - pads[0] * width, x1 + pads[2] * width)
    ax.set_ylim(y0 - pads[1] * height, y1 + pads[3] * height)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)


def frame_axes(ax, config: dict) -> None:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(config["maps"]["colours"]["inset_frame"])
        spine.set_linewidth(config["lines_pt"]["map"])


def scale_bar(ax, length_km: float, x_fraction: float, y_fraction: float, config: dict) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    start_x = x0 + x_fraction * (x1 - x0)
    start_y = y0 + y_fraction * (y1 - y0)
    length = length_km * METRES_PER_KM
    height = config["maps"]["scale_bar_height_fraction"] * (y1 - y0)
    ink = config["palette"]["ink"]
    ax.add_patch(
        Rectangle(
            (start_x, start_y),
            length,
            height,
            facecolor=ink,
            edgecolor=ink,
            linewidth=config["lines_pt"]["minimum"],
            gid=style.SCALE_BAR_GID,
            zorder=8,
        )
    )
    ax.text(
        start_x + length / 2,
        start_y + height * 1.6,
        f"{length_km:g} km",
        ha="center",
        va="bottom",
        color=ink,
        zorder=8,
    )


def north_arrow(ax, x_fraction: float, y_fraction: float, config: dict) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    size = config["maps"]["north_arrow_fraction"] * (y1 - y0)
    x = x0 + x_fraction * (x1 - x0)
    y = y0 + y_fraction * (y1 - y0)
    ink = config["palette"]["ink"]
    ax.add_patch(
        Polygon(
            [(x - size * 0.35, y), (x, y + size), (x + size * 0.35, y), (x, y + size * 0.3)],
            closed=True,
            facecolor=ink,
            edgecolor=ink,
            linewidth=config["lines_pt"]["minimum"],
            zorder=8,
        )
    )
    ax.text(x, y + size * 1.15, "N", ha="center", va="bottom", color=ink, zorder=8)


def marker_diameters(rows: pd.Series, config: dict) -> pd.Series:
    largest = config["m1"]["marker_max_pt"]
    return largest * np.sqrt(rows / rows.max())


def round_value(value: float, direction: str) -> float:
    exponent = math.floor(math.log10(value))
    base = 10**exponent
    if direction == "down":
        return math.floor(value / base) * base
    if direction == "up":
        return math.ceil(value / base) * base
    return round(value / base) * base


def nice_series(low: float, high: float) -> list[float]:
    values = []
    for exponent in range(math.floor(math.log10(low)), math.floor(math.log10(high)) + 1):
        for mantissa in NICE_MANTISSAS:
            value = mantissa * 10**exponent
            if low <= value <= high:
                values.append(value)
    return values


def size_keys(rows: pd.Series) -> list[int]:
    values = nice_series(round_value(float(rows.min()), "down"), float(rows.max()))
    if len(values) > SIZE_KEYS:
        values = [values[0], values[len(values) // 2], values[-1]]
    return [int(value) for value in values]


def group_label_mm(config: dict, group: str) -> tuple[float, float, str]:
    dx, dy, align = config["m1"]["labels"][group]
    return float(dx), float(dy), align


def group_name(config: dict, group: str) -> str:
    return frames.display(config, "groups", group)


def axes_mm_per_unit(ax) -> float:
    fig = ax.figure
    width_mm, _ = style.figure_mm(fig)
    box = ax.get_position()
    x0, x1 = ax.get_xlim()
    return box.width * width_mm / (x1 - x0)
