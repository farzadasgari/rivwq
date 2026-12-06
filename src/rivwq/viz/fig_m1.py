from __future__ import annotations

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle

from rivwq.viz import checks, frames, maps, output, panels, predictions, settings, style, text

SOURCES = ["sites", "basemaps", "headline", "headline_predictions", "oot_scoring"]
PRIMARY = "core"
SCENARIO_ALL = "a_all_labelled"
SCENARIO_APPROVED = "b_approved_only"
YEAR_COLUMNS = {2025: "rows_2025", 2026: "rows_2026"}


def load(guard, config: dict) -> dict:
    learner = config["learners"]["primary"]
    folds = guard.csv("headline", "fold_scores.csv")
    groups = sorted(
        frames.select(folds, model="Full", reference="R", target="turbidity", learner=learner)[
            "cv_group"
        ]
    )
    run = predictions.run_inputs()
    rows = predictions.target_rows(guard, config, "turbidity", learner, ["Full"], groups, run)
    counts = predictions.station_counts(rows, "Full")
    expected = frames.select(
        folds, model="Full", reference="R", target="turbidity", learner=learner
    )["test_rows"].sum()
    if int(counts.sum()) != int(expected):
        raise frames.FrameError("station rows differ from the fold_scores test rows")
    return {
        "stations": maps.station_frame(guard, config),
        "layers": maps.basemap(guard, config),
        "counts": guard.csv("oot_scoring", "counts.csv"),
        "station_rows": counts,
    }


def primary_stations(tables: dict):
    stations = tables["stations"]
    primary = stations[stations["layer"] == PRIMARY].copy()
    rows = tables["station_rows"]
    missing = sorted(set(primary.loc[primary["turbidity"], "site_no"]) - set(rows.index))
    extra = sorted(set(rows.index) - set(primary["site_no"]))
    if missing or extra:
        raise frames.FrameError(f"turbidity rows and primary stations differ: {missing} {extra}")
    primary["turbidity_rows"] = primary["site_no"].map(rows).fillna(0).astype(int)
    return primary


def lower48(layers: dict, config: dict):
    states = layers["states"]
    spec = config["maps"]
    return states[
        (states["adm0_a3"] == spec["home_country"])
        & (~states["name"].isin(spec["outside_conus_states"]))
    ]


def draw_stations(ax, stations, sizes, config: dict, zorder: float = 6) -> None:
    colours = config["maps"]["colours"]
    for index, row in stations.iterrows():
        ax.plot(
            row.geometry.x,
            row.geometry.y,
            marker="o",
            markersize=sizes[index],
            markerfacecolor=colours["station"],
            markeredgecolor=colours["station_edge"],
            markeredgewidth=config["lines_pt"]["minimum"],
            linestyle="none",
            label=checks.group_tag(row["cv_group"]),
            zorder=zorder,
        )


def label_groups(ax, stations, groups, config: dict) -> list[str]:
    mm = maps.axes_mm_per_unit(ax)
    drawn = []
    for group in groups:
        members = stations[stations["cv_group"] == group]
        dx, dy, align = maps.group_label_mm(config, group)
        label_x = members.geometry.x.mean() + dx / mm
        label_y = members.geometry.y.mean() + dy / mm
        for point in members.geometry:
            ax.add_line(
                Line2D(
                    [label_x, point.x],
                    [label_y, point.y],
                    color=config["maps"]["colours"]["leader"],
                    linewidth=config["lines_pt"]["minimum"],
                    gid="map_leader",
                    label=checks.group_tag(group),
                    zorder=5,
                )
            )
        ax.text(
            label_x,
            label_y,
            config["m1"]["label_text"].get(group, maps.group_name(config, group)),
            ha=align,
            va="center",
            color=config["palette"]["ink"],
            zorder=9,
            linespacing=1.1,
        )
        drawn.append(group)
    return drawn


def inset_extent(points, pad_km: float):
    x0, y0, x1, y1 = points.total_bounds
    pad = pad_km * maps.METRES_PER_KM
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def inside(points, extent):
    x0, y0, x1, y1 = extent
    keep = points.geometry.x.between(x0, x1) & points.geometry.y.between(y0, y1)
    return points[keep]


def inset_label(fig, box: list, label: str, config: dict) -> None:
    width_mm, height_mm = style.figure_mm(fig)
    left, top = box[0], box[1]
    fig.text(
        left / width_mm,
        1 - (top - config["m1"]["layout"]["inset_label_gap_mm"]) / height_mm,
        label,
        ha="left",
        va="bottom",
        color=config["palette"]["ink"],
    )


def draw_main(fig, tables: dict, stations, basins, sizes, config: dict) -> tuple[list, dict]:
    layout = config["m1"]["layout"]
    crs = config["maps"]["crs_conus"]
    layers = {key: value.to_crs(crs) for key, value in tables["layers"].items() if key != "huc4"}
    ax = style.axes_top_mm(fig, *layout["map_box_mm"])
    maps.draw_land(ax, layers, config)
    alaska_group = config["m1"]["alaska_group"]
    conus_basins = basins.to_crs(crs)
    maps.draw_basins(ax, conus_basins[conus_basins["cv_group"] != alaska_group], config)
    maps.draw_rivers(ax, layers["rivers"], config)
    conus = stations[stations["cv_group"] != alaska_group].to_crs(crs)
    draw_stations(ax, conus, sizes[conus.index], config)
    maps.set_extent(ax, lower48(layers, config).total_bounds, layout["map_pad_fraction"])
    ax.set_anchor("N")
    zoom_group = config["m1"]["zoom_group"]
    groups = sorted(group for group in conus["cv_group"].unique() if group != zoom_group)
    labelled = label_groups(ax, conus, groups, config)
    zoom = inset_extent(conus[conus["cv_group"] == zoom_group], config["m1"]["zoom_pad_km"])
    ax.add_patch(
        Rectangle(
            (zoom[0], zoom[1]),
            zoom[2] - zoom[0],
            zoom[3] - zoom[1],
            facecolor="none",
            edgecolor=config["palette"]["ink"],
            linewidth=config["lines_pt"]["minimum"],
            gid=checks.FRAME_GID,
            zorder=7,
        )
    )
    maps.scale_bar(ax, config["m1"]["scale_km"], *layout["scale_bar_at"], config)
    maps.north_arrow(ax, *layout["north_arrow_at"], config)
    return labelled, {
        "ax": ax,
        "zoom": zoom,
        "layers": layers,
        "basins": conus_basins,
        "stations": conus,
    }


def draw_zoom(fig, main: dict, sizes, config: dict) -> list:
    layout = config["m1"]["layout"]
    box = layout["zoom_box_mm"]
    ax = style.axes_top_mm(fig, *box)
    maps.draw_land(ax, main["layers"], config)
    maps.draw_basins(ax, main["basins"], config)
    maps.draw_rivers(ax, main["layers"]["rivers_detail"], config)
    zoom = main["zoom"]
    points = inside(main["stations"], zoom)
    draw_stations(ax, points, sizes[points.index], config)
    maps.set_extent(ax, zoom)
    maps.frame_axes(ax, config)
    ax.set_gid(style.INSET_GID)
    maps.scale_bar(ax, config["m1"]["zoom_scale_km"], *layout["zoom_scale_at"], config)
    group = config["m1"]["zoom_group"]
    inset_label(fig, box, maps.group_name(config, group), config)
    for corner_main, corner_zoom in layout["zoom_connectors"]:
        fig.add_artist(
            ConnectionPatch(
                xyA=(
                    zoom[0] if corner_main[0] == 0 else zoom[2],
                    zoom[1] if corner_main[1] == 0 else zoom[3],
                ),
                coordsA=main["ax"].transData,
                xyB=tuple(corner_zoom),
                coordsB=ax.transAxes,
                color=config["maps"]["colours"]["leader"],
                linewidth=config["lines_pt"]["minimum"],
                zorder=1,
            )
        )
    return [group]


def draw_alaska(fig, tables: dict, stations, basins, sizes, config: dict) -> list:
    layout = config["m1"]["layout"]
    crs = config["maps"]["crs_alaska"]
    group = config["m1"]["alaska_group"]
    box = layout["alaska_box_mm"]
    ax = style.axes_top_mm(fig, *box)
    layers = {key: value.to_crs(crs) for key, value in tables["layers"].items() if key != "huc4"}
    maps.draw_land(ax, layers, config)
    maps.draw_basins(ax, basins[basins["cv_group"] == group].to_crs(crs), config)
    maps.draw_rivers(ax, layers["rivers"], config)
    points = stations[stations["cv_group"] == group].to_crs(crs)
    draw_stations(ax, points, sizes[points.index], config)
    states = layers["states"]
    alaska = states[states["name"] == config["m1"]["alaska_state"]]
    maps.set_extent(ax, alaska.total_bounds, layout["alaska_pad_fraction"])
    maps.frame_axes(ax, config)
    ax.set_gid(style.INSET_GID)
    maps.scale_bar(ax, config["m1"]["alaska_scale_km"], *layout["alaska_scale_at"], config)
    point = points.geometry.iloc[0]
    ax.annotate(
        maps.group_name(config, group),
        (point.x, point.y),
        xytext=layout["alaska_label_offset_pt"],
        textcoords="offset points",
        ha="right",
        va="center",
        color=config["palette"]["ink"],
        arrowprops={
            "arrowstyle": "-",
            "color": config["maps"]["colours"]["leader"],
            "linewidth": config["lines_pt"]["minimum"],
            "shrinkA": 0,
            "shrinkB": 3,
        },
    )
    inset_label(fig, box, config["m1"]["alaska_title"], config)
    return [group]


def draw_size_key(fig, stations, config: dict) -> list[int]:
    layout = config["m1"]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    colours = config["maps"]["colours"]
    rows = stations["turbidity_rows"]
    x, top = layout["key_at_mm"]
    fig.text(x / width_mm, 1 - top / height_mm, config["m1"]["size_key_title"], ha="left", va="top")
    keys = maps.size_keys(rows)
    diameters = config["m1"]["marker_max_pt"] * np.sqrt(np.array(keys) / rows.max())
    cursor = x
    centre = top + layout["key_row_mm"]
    for key, diameter in zip(keys, diameters, strict=True):
        radius = style.points_to_mm(diameter) / 2
        fig.add_artist(
            Line2D(
                [(cursor + radius) / width_mm],
                [1 - centre / height_mm],
                transform=fig.transFigure,
                marker="o",
                markersize=diameter,
                markerfacecolor=colours["station"],
                markeredgecolor=colours["station_edge"],
                markeredgewidth=config["lines_pt"]["minimum"],
                linestyle="none",
                gid="key",
            )
        )
        shown = fig.text(
            (cursor + 2 * radius + 1.2) / width_mm,
            1 - centre / height_mm,
            text.count(key, config),
            ha="left",
            va="center",
        )
        cursor += 2 * radius + 1.2 + panels.text_width_mm(fig, shown) + layout["key_gap_mm"]
    return keys


def provisional_shares(counts: pd.DataFrame, config: dict) -> pd.DataFrame:
    records = []
    for target in config["targets"]["order"]:
        everything = frames.one_row(counts, target=target, code_name=SCENARIO_ALL)
        approved = frames.one_row(counts, target=target, code_name=SCENARIO_APPROVED)
        for year, column in YEAR_COLUMNS.items():
            total = int(everything[column])
            kept = int(approved[column])
            if total <= 0 or kept > total:
                raise frames.FrameError(f"counts for {target} {year} cannot give a share")
            records.append(
                {
                    "panel": "b",
                    "target": target,
                    "year": year,
                    "rows_all": total,
                    "rows_approved": kept,
                    "share_provisional": 1 - kept / total,
                    "source_file": "oot_scoring/counts.csv",
                }
            )
    return pd.DataFrame(records)


def date(value: str):
    return mdates.date2num(pd.Timestamp(value))


def share_text(share: float) -> str:
    return f"{round(100 * share)}%"


def draw_share_bar(ax, row, y: float, end: float, config: dict) -> None:
    spec = config["m1"]["timeline"]
    height = spec["bar_height"]
    first = date(f"{row.year}-01-01") + spec["share_gap_days"] / 2
    last = min(date(f"{row.year + 1}-01-01"), end) - spec["share_gap_days"] / 2
    ax.add_patch(
        Rectangle(
            (first, y - height / 2),
            last - first,
            height,
            facecolor=spec["share_colour"],
            edgecolor="none",
        )
    )
    ax.text(
        (first + last) / 2,
        y,
        share_text(row.share_provisional),
        ha="center",
        va="center",
        color=config["palette"]["ink"],
        zorder=4,
    )


def draw_timeline(fig, shares: pd.DataFrame, config: dict) -> None:
    layout = config["m1"]["layout"]
    spec = config["m1"]["timeline"]
    rules = settings.rule_values(config)
    ax = style.axes_top_mm(fig, *layout["timeline_box_mm"])
    rows = spec["rows"]
    y = {key: index for index, key in enumerate(rows)}
    height = spec["bar_height"]
    ink = config["palette"]["ink"]
    start = date(f"{rules['train_start']}-01-01")
    split = date(f"{rules['oot_start']}-01-01")
    end = date(spec["data_end"])
    ax.add_patch(
        Rectangle(
            (start, y["data"] - height / 2),
            split - start,
            height,
            facecolor=spec["train_colour"],
            edgecolor="none",
        )
    )
    ax.add_patch(
        Rectangle(
            (split, y["data"] - height / 2),
            end - split,
            height,
            facecolor=spec["oot_colour"],
            edgecolor="none",
        )
    )
    ax.text(
        (start + split) / 2,
        y["data"],
        text.fill(spec["train_label"], rules, config),
        ha="center",
        va="center",
        color=config["palette"]["surface"],
    )
    ax.text(end + spec["label_gap_days"], y["data"], spec["oot_label"], ha="left", va="center")
    for key, segments in spec["spacecraft"].items():
        for segment in segments:
            first = start if segment["from"] == "start" else date(segment["from"])
            last = end if segment["to"] == "end" else date(segment["to"])
            ax.plot(
                [first, last],
                [y[key], y[key]],
                color=ink,
                linewidth=config["lines_pt"]["emphasis"],
                linestyle=style.line_pattern(segment["line"], segment.get("start") == "gap"),
                solid_capstyle="butt",
            )
    ax.axvline(
        date(spec["s2c_takeover"]),
        color=config["palette"]["separator"],
        linewidth=config["lines_pt"]["minimum"],
        zorder=0,
    )
    for row in shares.itertuples():
        draw_share_bar(ax, row, y[f"provisional_{row.target}"], end, config)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([spec["row_labels"][key] for key in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    years = list(range(int(rules["train_start"]), pd.Timestamp(spec["data_end"]).year + 1))
    ax.set_xticks([date(f"{year}-01-01") for year in years])
    ax.set_xticklabels([str(year) for year in years])
    ax.set_xlim(start, date(f"{years[-1] + 1}-01-01"))
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def title_text(stations, config: dict) -> str:
    rules = settings.rule_values(config)
    groups = {
        target: stations.loc[stations[target], "cv_group"].nunique()
        for target in config["targets"]["order"]
    }
    turbidity, oxygen = config["targets"]["order"]
    return text.fill(
        config["m1"]["title"],
        {
            "n_primary": str(len(stations)),
            "n_groups_t": str(groups[turbidity]),
            "n_groups_d": str(groups[oxygen]),
            **rules,
        },
        config,
    )


def legend_text(title: str, stations, keys, config: dict) -> str:
    body = text.fill(
        config["m1"]["legend"],
        {
            "n_primary": str(len(stations)),
            "n_groups": str(stations["cv_group"].nunique()),
            "takeover": config["m1"]["timeline"]["s2c_takeover_text"],
            "data_end": config["m1"]["timeline"]["data_end_text"],
            "sources": config["maps"]["sources"],
            **settings.rule_values(config),
        },
        config,
    )
    return text.legend(title, [body], "m1", config)


def station_records(stations, sizes) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "panel": "a",
            "site_no": stations["site_no"],
            "cv_group": stations["cv_group"],
            "basin_group": stations["basin_group"],
            "lon": stations.geometry.x,
            "lat": stations.geometry.y,
            "turbidity_rows": stations["turbidity_rows"],
            "marker_pt": sizes,
            "source_file": "config/sites.yaml; config/rois/gauges.geojson; headline predictions",
        }
    )
    return frame.reset_index(drop=True)


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings_m1 = config["m1"]
    stations = primary_stations(tables)
    sizes = maps.marker_diameters(stations["turbidity_rows"], config)
    codes = maps.group_codes(stations)
    basins = maps.group_basins(tables["layers"]["huc4"], codes, config["maps"]["huc4_field"])
    shares = provisional_shares(tables["counts"], config)
    title = title_text(stations, config)
    fig = style.new_figure(config, settings_m1["width"], settings_m1["height_mm"])
    labelled, main = draw_main(fig, tables, stations, basins, sizes, config)
    labelled += draw_zoom(fig, main, sizes, config)
    labelled += draw_alaska(fig, tables, stations, basins, sizes, config)
    keys = draw_size_key(fig, stations, config)
    draw_timeline(fig, shares, config)
    for letter, (x, top) in settings_m1["letters"].items():
        style.letter_at(fig, x, top, letter, config)
    source = pd.concat(
        [
            station_records(stations, sizes),
            pd.DataFrame(
                {"panel": "a", "cv_group": basins["cv_group"], "huc4_codes": basins["codes"]}
            ),
            pd.DataFrame({"panel": "a", "size_key_rows": keys}),
            shares,
        ],
        ignore_index=True,
    )
    return output.FigureSpec(
        name=settings_m1["name"],
        figure=fig,
        width_key=settings_m1["width"],
        title=title,
        legend=legend_text(title, stations, keys, config),
        source=source,
        sources=SOURCES,
        status=text.figure_status("m1", config),
        input_groups=set(stations["cv_group"]),
        plotted_groups=set(labelled) | set(basins["cv_group"]),
        series={},
        notes={"groups_labelled": sorted(labelled)},
    )


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard, config), config)
