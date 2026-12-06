from __future__ import annotations

import math

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from rivwq.viz import colour, frames, maps, output, panels, settings, style, text

SOURCES = ["sites", "basemaps", "headline"]
PRIMARY = "core"
DELTA_TOLERANCE = 1e-9
POINT_ZORDER = 3
INTERVAL_ZORDER = 4
INTERVAL_GID = "interval"


def load(guard, config: dict) -> dict:
    return {
        "folds": guard.csv("headline", "fold_scores.csv"),
        "blocks": guard.csv("headline", "month_block_intervals.csv"),
        "stations": maps.station_frame(guard, config),
        "layers": maps.basemap(guard, config),
    }


def group_scores(tables: dict, config: dict, target: str) -> pd.DataFrame:
    learner = config["learners"]["primary"]
    folds = frames.select(
        tables["folds"], model="Full", reference="R", target=target, learner=learner
    )
    blocks = frames.select(
        tables["blocks"], model="Full", reference="R", target=target, learner=learner
    )
    merged = folds[["cv_group", "delta", "included", "test_rows"]].merge(
        blocks[["cv_group", "delta", "interval_lower", "interval_upper"]],
        on="cv_group",
        suffixes=("", "_blocks"),
        how="outer",
        validate="one_to_one",
    )
    if merged[["delta", "delta_blocks"]].isna().any().any():
        raise frames.FrameError(f"{target}: river groups differ between the two headline files")
    if ((merged["delta"] - merged["delta_blocks"]).abs() > DELTA_TOLERANCE).any():
        raise frames.FrameError(f"{target}: the group delta differs between the two headline files")
    merged["ratio"] = np.exp(merged["delta"])
    merged["not_better"] = merged["delta"] >= 0
    merged["target"] = target
    merged["learner"] = learner
    return merged.drop(columns="delta_blocks")


def ordered(scores: pd.DataFrame, config: dict) -> pd.DataFrame:
    names = scores["cv_group"].map(lambda group: frames.display(config, "groups", group).lower())
    return scores.assign(name=names).sort_values(["delta", "name"]).drop(columns="name")


def target_basins(tables: dict, config: dict, target: str, scores: pd.DataFrame):
    stations = tables["stations"]
    chosen = stations[
        (stations["layer"] == PRIMARY)
        & stations[target]
        & stations["cv_group"].isin(scores["cv_group"])
    ]
    missing = sorted(set(scores["cv_group"]) - set(chosen["cv_group"]))
    if missing:
        raise maps.MapJoinError(f"{target}: groups without a primary station: {missing}")
    basins = maps.group_basins(
        tables["layers"]["huc4"], maps.group_codes(chosen), config["maps"]["huc4_field"]
    )
    joined = basins.merge(scores, on="cv_group", how="left", validate="one_to_one")
    if joined["delta"].isna().any():
        raise maps.MapJoinError(f"{target}: a basin set has no group score")
    return joined, chosen


def ratio_colours(deltas, config: dict) -> list:
    return list(colour.classed_rgba(np.exp(np.asarray(deltas, dtype=float)), config))


def draw_map(fig, box, tables, basins, stations, config, crs_key, extent_key):
    colours = config["maps"]["colours"]
    crs = config["maps"][crs_key]
    layers = {key: value.to_crs(crs) for key, value in tables["layers"].items() if key != "huc4"}
    ax = style.axes_top_mm(fig, *box)
    maps.draw_land(ax, layers, config)
    projected = basins.to_crs(crs)
    projected = projected.set_geometry(
        projected.geometry.simplify(config["m4"]["draw_simplify_m"], preserve_topology=True)
    )
    projected.plot(
        ax=ax,
        color=ratio_colours(projected["delta"], config),
        edgecolor=colours["basin_edge"],
        linewidth=config["lines_pt"]["map"],
        zorder=3,
    )
    outlined = projected[projected["not_better"]]
    if len(outlined):
        smooth = config["m4"]["outline_smooth_m"]
        shapes = outlined.geometry.buffer(smooth).buffer(-smooth)
        shapes.boundary.plot(
            ax=ax,
            color=config["palette"]["emphasis_outline"],
            linewidth=config["m4"]["outline_pt"],
            zorder=4,
        )
    maps.draw_rivers(ax, layers["rivers"], config, zorder=3.5)
    points = stations.to_crs(crs)
    ax.plot(
        points.geometry.x,
        points.geometry.y,
        marker="o",
        markersize=config["m4"]["station_pt"],
        markerfacecolor=colours["station"],
        markeredgecolor=colours["station_edge"],
        markeredgewidth=config["lines_pt"]["minimum"],
        linestyle="none",
        zorder=6,
    )
    if extent_key == "conus":
        states = layers["states"]
        lower = states[
            (states["adm0_a3"] == config["maps"]["home_country"])
            & (~states["name"].isin(config["maps"]["outside_conus_states"]))
        ]
        maps.set_extent(ax, lower.total_bounds, config["m4"]["layout"]["map_pad_fraction"])
        ax.set_anchor("N")
    else:
        alaska = layers["states"][layers["states"]["name"] == config["m1"]["alaska_state"]]
        maps.set_extent(ax, alaska.total_bounds, config["m4"]["layout"]["alaska_pad_fraction"])
        maps.frame_axes(ax, config)
    return ax, projected


def label_outlined(ax, projected, config: dict) -> None:
    mm = maps.axes_mm_per_unit(ax)
    dx, dy = config["m4"]["outline_label_offset_mm"]
    for row in projected[projected["not_better"]].itertuples():
        bounds = row.geometry.bounds
        start = (bounds[2], bounds[3])
        place = (start[0] + dx / mm, start[1] + dy / mm)
        ax.add_line(
            Line2D(
                [start[0], place[0]],
                [start[1], place[1]],
                color=config["palette"]["ink_secondary"],
                linewidth=config["lines_pt"]["minimum"],
                gid="map_leader",
                zorder=9,
            )
        )
        ax.text(
            *place,
            frames.display(config, "groups", row.cv_group),
            ha="left",
            va="bottom",
            color=config["palette"]["ink"],
            zorder=9,
        )


def draw_caterpillar(fig, scores: pd.DataFrame, left: float, limits, config: dict, title: str):
    layout = config["m4"]["layout"]
    rows = ordered(scores, config).reset_index(drop=True)
    height = layout["row_mm"] * len(rows)
    ax = style.axes_top_mm(
        fig, left, layout["caterpillar_top_mm"], layout["caterpillar_width_mm"], height
    )
    colours_list = ratio_colours(rows["delta"], config)
    for index, row in rows.iterrows():
        y = index + 0.5
        ax.plot(
            row.ratio,
            y,
            marker="o",
            markersize=config["m4"]["point_pt"],
            markerfacecolor=colours_list[index],
            markeredgecolor=config["palette"]["ink"],
            markeredgewidth=config["markers_pt"]["edge"],
            linestyle="none",
            zorder=POINT_ZORDER,
        )
        ax.plot(
            [math.exp(row.interval_lower), math.exp(row.interval_upper)],
            [y, y],
            color=config["palette"]["ink_secondary"],
            linewidth=config["lines_pt"]["minimum"],
            marker="|",
            markersize=config["m4"]["cap_pt"],
            markeredgewidth=config["lines_pt"]["minimum"],
            solid_capstyle="butt",
            gid=INTERVAL_GID,
            zorder=INTERVAL_ZORDER,
        )
    panels.set_ratio_axis(ax, limits, config, "")
    ax.set_ylim(len(rows), 0)
    labels = [frames.display(config, "groups", group) for group in rows["cv_group"]]
    panels.row_labels(ax, [index + 0.5 for index in range(len(rows))], labels, config)
    ax.set_title(title, loc="left", pad=3)
    return ax, rows


def title_text(scores: dict, config: dict) -> str:
    turbidity, oxygen = config["targets"]["order"]
    values = {"learner": frames.display(config, "learners", config["learners"]["primary"])}
    for key, target in (("t", turbidity), ("d", oxygen)):
        frame = scores[target]
        values[f"k_{key}"] = str(int((frame["delta"] < 0).sum()))
        values[f"n_{key}"] = str(len(frame))
        values[f"m_{key}"] = str(int((frame["interval_upper"] < 0).sum()))
    return text.fill(config["m4"]["title"], values, config)


def not_better_sentence(scores: dict, config: dict) -> str:
    turbidity, oxygen = config["targets"]["order"]
    found = {}
    names = {}
    for key, target in (("t", turbidity), ("d", oxygen)):
        frame = scores[target]
        found[key] = frames.group_order(config, frame.loc[frame["not_better"], "cv_group"])
        names[f"groups_{key}"] = (
            ", ".join(frames.display(config, "groups", group) for group in found[key])
            or config["m4"]["none_word"]
        )
    if found["t"] and list(found["t"]) == list(found["d"]):
        return text.fill(
            config["m4"]["not_better_same_sentence"], {"groups": names["groups_t"]}, config
        )
    return text.fill(config["m4"]["not_better_sentence"], names, config)


def legend_text(title: str, scores: dict, config: dict) -> str:
    level = frames.level_percent(float(settings.rule_values(config)["bootstrap_level"]))
    body = text.fill(
        config["m4"]["legend"],
        {
            "sources": config["maps"]["sources"],
            "ci_level": str(level),
            "edges": panels.classed_edges_text(config),
        },
        config,
    )
    return text.legend(title, [not_better_sentence(scores, config), body], "m4", config)


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings_m4 = config["m4"]
    layout = settings_m4["layout"]
    targets = config["targets"]["order"]
    scores = {target: group_scores(tables, config, target) for target in targets}
    every = pd.concat(scores.values(), ignore_index=True)
    title = title_text(scores, config)
    fig = style.new_figure(config, settings_m4["width"], settings_m4["height_mm"])
    width_mm, height_mm = style.figure_mm(fig)
    records, plotted = [], set()
    caterpillar_limits = panels.ratio_limits(
        [*np.exp(every["interval_lower"]), *np.exp(every["interval_upper"]), *every["ratio"]]
    )
    for index, target in enumerate(targets):
        basins, stations = target_basins(tables, config, target, scores[target])
        main_ax, projected = draw_map(
            fig,
            layout["map_boxes_mm"][index],
            tables,
            basins,
            stations[stations["cv_group"] != config["m1"]["alaska_group"]],
            config,
            "crs_conus",
            "conus",
        )
        label_outlined(
            main_ax, projected[projected["cv_group"] != config["m1"]["alaska_group"]], config
        )
        letter_x, letter_top = settings_m4["letters"]["ab"[index]]
        fig.text(
            (letter_x + layout["title_dx_mm"]) / width_mm,
            1 - letter_top / height_mm,
            style.capitalised(frames.display(config, "targets", target)),
            ha="left",
            va="top",
        )
        alaska = basins[basins["cv_group"] == config["m1"]["alaska_group"]]
        if len(alaska):
            draw_map(
                fig,
                layout["alaska_boxes_mm"][index],
                tables,
                alaska,
                stations[stations["cv_group"] == config["m1"]["alaska_group"]],
                config,
                "crs_alaska",
                "alaska",
            )
        ax, rows = draw_caterpillar(
            fig,
            scores[target],
            layout["caterpillar_lefts_mm"][index],
            caterpillar_limits,
            config,
            style.capitalised(frames.display(config, "targets", target)),
        )
        plotted |= set(basins["cv_group"]) & set(rows["cv_group"])
        frame = rows.assign(
            panel="ab"[index] + "c",
            colour_class=colour.class_index(rows["ratio"], config["classed_ratio"]["edges"]),
            map_codes=rows["cv_group"].map(basins.set_index("cv_group")["codes"]),
        )
        records.append(frame)
    width_bar = layout["bar_box_mm"]
    fig.text(
        (
            layout["caterpillar_lefts_mm"][0]
            + layout["caterpillar_lefts_mm"][1]
            + layout["caterpillar_width_mm"]
        )
        / 2
        / width_mm,
        1 - layout["caterpillar_label_top_mm"] / height_mm,
        settings_m4["axis_ratio"],
        ha="center",
        va="top",
    )
    panels.classed_bar(fig, layout["bar_box_mm"], settings_m4["axis_ratio"], config)
    for letter, (x, top) in settings_m4["letters"].items():
        style.letter_at(fig, x, top, letter, config)
    input_groups = set(every["cv_group"])
    return output.FigureSpec(
        name=settings_m4["name"],
        figure=fig,
        width_key=settings_m4["width"],
        title=title,
        legend=legend_text(title, scores, config),
        source=pd.concat(records, ignore_index=True).assign(
            source_file="headline/fold_scores.csv; headline/month_block_intervals.csv"
        ),
        sources=SOURCES,
        input_groups=input_groups,
        plotted_groups=plotted,
        series={},
        status=text.figure_status("m4", config),
        notes={"colour_edges": config["classed_ratio"]["edges"], "bar_box": width_bar},
    )


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard, config), config)
