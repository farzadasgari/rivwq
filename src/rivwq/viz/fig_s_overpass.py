from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.viz import figure_inputs as fi
from rivwq.viz import frames, output, panels, rows, style, text
from rivwq.viz.fig_s_sample import years


def look_marker(look: dict, config: dict, size_key: str = "summary") -> dict:
    face = look["colour"] if look["fill"] == "filled" else config["palette"]["surface"]
    return {
        "marker": look["marker"],
        "markersize": config["markers_pt"][size_key],
        "markerfacecolor": face,
        "markeredgecolor": look["colour"],
        "markeredgewidth": config["markers_pt"]["edge"],
        "linestyle": "none",
    }


def percent_one(value: float) -> str:
    return f"{100 * float(value):.1f}%"


def s5_data(guard, config: dict) -> dict:
    return {
        "stations": fi.stations(guard, config),
        "counts": fi.audit(guard, "06e_station_counts.csv"),
        "groups": fi.audit(guard, "06e_group_evidence.csv"),
        "evidence": fi.audit(guard, "06e_overpass_evidence.csv"),
        "by_class": fi.audit(guard, "06e_same_reading_by_class.csv"),
        "overlap": fi.audit(guard, "06e_tile_overlap_split.csv"),
        "collapse": fi.audit(guard, "06e_op_station_target_counts.csv"),
    }


def group_class(groups: pd.DataFrame) -> pd.Series:
    same = (groups["orbits"] == 1) & (groups["datatakes"] == 1)
    return same.map({True: "same_datatake", False: "cross_datatake"})


def same_reading_share(by_class: pd.DataFrame, period: str, group: str) -> float:
    part = frames.select(by_class, file=period, group_class=group)
    return fi.share(part["identical"].sum(), part["groups"].sum())


def draw_scenes(fig, data: dict, config: dict) -> list[dict]:
    spec = config["s5"]
    left, top, width, height = spec["layout"]["a_box_mm"]
    ax = style.axes_top_mm(fig, left, top, width, height)
    order = list(data["stations"]["site_no"])
    positions = {site: index for index, site in enumerate(order)}
    records = []
    values = []
    shift = dict(
        zip(
            spec["period_styles"],
            rows.offsets(len(spec["period_styles"]), spec["layout"]["period_offset"]),
            strict=True,
        )
    )
    for period, look in spec["period_styles"].items():
        part = frames.select(data["counts"], file=period)
        missing = sorted(set(order) - set(part["site_no"]))
        if missing:
            raise frames.FrameError(f"S5: stations without scene counts in {period}: {missing}")
        for row in part.itertuples():
            ax.plot(
                positions[row.site_no] + shift[period],
                row.scene_rows_per_station_day,
                zorder=3,
                **look_marker(look, config),
            )
            values.append(row.scene_rows_per_station_day)
            records.append(
                {
                    "panel": "a",
                    "period": period,
                    "site_no": row.site_no,
                    "scene_rows_per_station_day": row.scene_rows_per_station_day,
                }
            )
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=90)
    low, high = panels.padded(values, include_zero=False)
    ax.set_ylim(min(low, 0.9), high)
    panels.plain_ticks(ax, "y", [1.0, 1.5, 2.0])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_ylabel(spec["axis_scenes"])
    entries = [
        (look_marker(look, config), spec["periods"][period])
        for period, look in spec["period_styles"].items()
    ]
    panels.marker_key(
        fig, spec["layout"]["key_x_mm"], spec["layout"]["key_top_mm"], entries, config
    )
    return records


def draw_gaps(fig, groups: pd.DataFrame, config: dict) -> list[dict]:
    spec = config["s5"]
    left, top, width, height = spec["layout"]["b_box_mm"]
    ax = style.axes_top_mm(fig, left, top, width, height)
    classes = group_class(groups)
    records = []
    for group, look in spec["classes"].items():
        gaps = np.sort(groups.loc[classes == group, "gap_seconds"].to_numpy(dtype=float))
        shares = np.arange(1, len(gaps) + 1) / len(gaps)
        ax.plot(
            gaps,
            shares,
            drawstyle="steps-post",
            color=look["colour"],
            linewidth=config["lines_pt"]["data"],
            zorder=3,
        )
        records.append(
            {
                "panel": "b",
                "group_class": group,
                "station_days": len(gaps),
                "gap_median_s": float(np.median(gaps)),
            }
        )
    ticks = spec["gap_ticks"]
    ax.set_xscale("log")
    ax.set_xlim(*spec["gap_limits"])
    panels.plain_ticks(ax, "x", ticks)
    ax.minorticks_off()
    ax.set_ylim(0, 1.02)
    panels.plain_ticks(ax, "y", [0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="both")
    ax.set_axisbelow(True)
    ax.set_xlabel(spec["axis_gap"])
    ax.set_ylabel(spec["axis_cumulative"])
    return records


def draw_same_reading(fig, by_class: pd.DataFrame, config: dict) -> list[dict]:
    spec = config["s5"]
    box = spec["layout"]
    targets = fi.targets(config)
    blocks = [
        (
            style.capitalised(fi.target_name(config, target)),
            [(period, label) for period, label in spec["periods"].items()],
        )
        for target in targets
    ]
    layout = rows.block_layout(blocks, 0)
    ax = style.axes_top_mm(
        fig, box["c_left_mm"], box["c_top_mm"], box["c_width_mm"], layout.total * box["c_row_mm"]
    )
    rows.apply_rows(ax, layout, box["c_header_x_mm"])
    classes = list(spec["classes"])
    offsets = dict(zip(classes, rows.offsets(len(classes), 0.2), strict=True))
    records = []
    for target, (block, _) in zip(targets, blocks, strict=True):
        for period in spec["periods"]:
            for group, look in spec["classes"].items():
                part = frames.select(by_class, file=period, target=target, group_class=group)
                if part.empty or int(part["groups"].sum()) == 0:
                    continue
                value = fi.share(part["identical"].sum(), part["groups"].sum())
                y = layout.positions[(block, period)] + offsets[group]
                ax.plot(value, y, zorder=3, **look_marker(look, config, "group_point_b"))
                records.append(
                    {
                        "panel": "c",
                        "target": target,
                        "period": period,
                        "group_class": group,
                        "groups": int(part["groups"].sum()),
                        "share_same_reading": value,
                    }
                )
    ax.set_xlim(-0.05, 1.05)
    panels.plain_ticks(ax, "x", [0, 0.5, 1.0])
    ax.set_xlabel(spec["axis_same"])
    return records


def draw_overlap(fig, overlap: pd.DataFrame, config: dict) -> list[dict]:
    spec = config["s5"]
    box = spec["layout"]
    labels = [
        (
            overlap_class,
            text.fill(
                spec["overlap_label"],
                {
                    "label": label,
                    "share": percent_one(
                        frames.one_row(overlap, overlap_class=overlap_class)["share_of_pairs"]
                    ),
                },
                config,
            ),
        )
        for overlap_class, label in spec["overlap"].items()
    ]
    layout = rows.block_layout([("", labels)], 0)
    ax = style.axes_top_mm(
        fig, box["d_left_mm"], box["d_top_mm"], box["d_width_mm"], layout.total * box["d_row_mm"]
    )
    rows.apply_rows(ax, layout, box["c_header_x_mm"])
    records = []
    values = []
    marks = look_marker({"colour": spec["overlap_colour"], "marker": "o", "fill": "filled"}, config)
    for overlap_class in spec["overlap"]:
        row = frames.one_row(overlap, overlap_class=overlap_class)
        value = 100 * float(row["median_over_pairs_of_median_band_reldiff"])
        y = layout.positions[("", overlap_class)]
        ax.plot(value, y, zorder=3, **marks)
        values.append(value)
        records.append(
            {
                "panel": "d",
                "overlap_class": overlap_class,
                "share_of_pairs": row["share_of_pairs"],
                "median_relative_band_difference_percent": value,
            }
        )
    panels.set_linear_x(ax, panels.padded(values), config)
    ax.set_xlabel(spec["axis_band"])
    return records


def s5_values(data: dict, config: dict) -> dict:
    spec = config["s5"]
    evidence = data["evidence"].iloc[0]
    gate = frames.select(data["counts"], file="gate")
    overlap = data["overlap"].set_index("overlap_class")
    collapse = data["collapse"]
    years_seen = pd.to_datetime(data["groups"]["utc_date"], utc=True).dt.year
    return {
        "n_stations": str(data["stations"]["site_no"].nunique()),
        "n_two": str(
            int((gate["scene_rows_per_station_day"] >= spec["two_scene_threshold"]).sum())
        ),
        "threshold": f"{spec['two_scene_threshold']:g}",
        "gate": spec["periods"]["gate"],
        "sealed": spec["periods"]["sealed"],
        "n_days": text.count(len(data["groups"]), config),
        "years": f"{years_seen.min()} to {years_seen.max()}",
        "share_same": percent_one(
            fi.share(evidence["groups_same_orbit_and_datatake"], evidence["groups"])
        ),
        "n_same": text.count(evidence["groups_same_orbit_and_datatake"], config),
        "median_same": f"{evidence['same_datatake_gap_median']:.1f}",
        "n_cross": text.count(evidence["groups_more_than_one_datatake"], config),
        "cross_min": f"{evidence['cross_datatake_gap_min']:.0f}",
        "cross_max": f"{evidence['cross_datatake_gap_max']:.0f}",
        "same_gate": percent_one(same_reading_share(data["by_class"], "gate", "same_datatake")),
        "same_sealed": percent_one(same_reading_share(data["by_class"], "sealed", "same_datatake")),
        "share_high": percent_one(overlap.loc["ratio_at_least_0.95", "share_of_pairs"]),
        "diff_high": percent_one(
            overlap.loc["ratio_at_least_0.95", "median_over_pairs_of_median_band_reldiff"]
        ),
        "share_low": percent_one(overlap.loc["ratio_below_0.95", "share_of_pairs"]),
        "diff_low": percent_one(
            overlap.loc["ratio_below_0.95", "median_over_pairs_of_median_band_reldiff"]
        ),
        "dropped_gate": text.count(collapse["dropped_gate"].sum(), config),
        "rows_gate": text.count(
            collapse["rows_gate"].sum() + collapse["dropped_gate"].sum(), config
        ),
        "dropped_sealed": text.count(collapse["dropped_sealed"].sum(), config),
        "rows_sealed": text.count(
            collapse["rows_sealed"].sum() + collapse["dropped_sealed"].sum(), config
        ),
    }


def assert_classes_match(data: dict) -> None:
    evidence = data["evidence"].iloc[0]
    classes = group_class(data["groups"]).value_counts()
    if int(classes.get("same_datatake", 0)) != int(evidence["groups_same_orbit_and_datatake"]):
        raise frames.FrameError("S5: same-datatake station-days differ from the evidence table")
    if len(data["groups"]) != int(evidence["groups"]):
        raise frames.FrameError("S5: station-days differ from the evidence table")


def draw_s5(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s5"]
    box = spec["layout"]
    assert_classes_match(data)
    fig = fi.figure_for(config, "s5", spec["height_mm"])
    records = draw_scenes(fig, data, config)
    records += draw_gaps(fig, data["groups"], config)
    records += draw_same_reading(fig, data["by_class"], config)
    records += draw_overlap(fig, data["overlap"], config)
    lines = {"linestyle": "-", "linewidth": config["lines_pt"]["data"]}
    for top, look in zip(box["key_tops_mm"], spec["classes"].values(), strict=True):
        line_entry = [(lines | {"color": look["colour"]}, look["label"])]
        panels.marker_key(fig, box["b_key_x_mm"], top, line_entry, config)
        marker_entry = [(look_marker(look, config, "group_point_b"), look["label"])]
        panels.marker_key(fig, box["c_key_x_mm"], top, marker_entry, config)
    for letter, (x, top) in zip("abcd", box["letters_mm"], strict=True):
        style.letter_at(fig, x, top, letter, config)
    title = spec["title"]
    body = text.fill(spec["legend"], s5_values(data, config), config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s5", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs", "sites"],
        status=text.figure_status("s5", config),
    )


def build_s5(guard, config: dict) -> output.FigureSpec:
    return draw_s5(s5_data(guard, config), config)


def s6_data(guard, config: dict) -> dict:
    spec = config["s6"]
    station_rows = fi.audit(guard, "06e_op_effective_n_station.csv")
    summary = fi.audit(guard, "06e_op_effective_n_target.csv")
    return {
        "stations": frames.select(station_rows, site_layer=spec["layer"], unit=spec["unit"]),
        "summary": frames.select(summary, scope=spec["layer"], unit=spec["unit"]),
    }


def autocorrelation_rows(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    low, high = config["s6"]["clip"]
    used = fi.clipped_correlation(frame["lag1_correlation"], low, high)
    return frame.assign(
        r_used=used,
        clipped=~np.isclose(used, frame["lag1_correlation"].to_numpy(dtype=float)),
        ratio=fi.effective_ratio(used),
    )


def draw_s6(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s6"]
    box = spec["layout"]
    frame = autocorrelation_rows(data["stations"], config)
    stations = fi.ordered(frame[["site_no", "cv_group"]].drop_duplicates(), config)
    station_list = fi.station_rows(stations, config)
    layout = station_list.layout
    height = box["top_mm"] + layout.total * box["row_mm"] + box["bottom_mm"]
    fig = fi.figure_for(config, "s6", height)
    targets = fi.targets(config)
    offsets = dict(zip(targets, rows.offsets(len(targets), spec["spread"]), strict=True))
    axes = []
    for index in range(2):
        ax = style.axes_top_mm(
            fig,
            box["lefts_mm"][index],
            box["top_mm"],
            box["width_mm"],
            layout.total * box["row_mm"],
        )
        rows.apply_rows(ax, layout, box["header_x_mm"] if index == 0 else None)
        if index == 0:
            fi.group_labels(ax, station_list, box["header_x_mm"], config)
        fi.group_separators(ax, station_list, config)
        axes.append(ax)
    records = []
    for row in frame.itertuples():
        y = fi.station_position(station_list, row.site_no) + offsets[row.target]
        marks = fi.target_marker(config, row.target, "group_point_b", filled=not row.clipped)
        for ax, value in zip(axes, (row.r_used, row.ratio), strict=True):
            ax.plot(value, y, zorder=3, **marks)
        records.append(
            {
                "site_no": row.site_no,
                "cv_group": row.cv_group,
                "target": row.target,
                "lag1_correlation": row.lag1_correlation,
                "r_clipped": row.r_used,
                "clipped": bool(row.clipped),
                "ratio": row.ratio,
            }
        )
    for ax, label, ticks in zip(
        axes,
        (spec["axis_r"], spec["axis_ratio"]),
        (spec["ticks_r"], spec["ticks_ratio"]),
        strict=True,
    ):
        ax.set_xlim(-0.04, 1.04)
        panels.plain_ticks(ax, "x", ticks)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel(label)
    for letter, x in zip("ab", box["letter_xs_mm"], strict=True):
        style.letter_at(fig, x, box["letter_top_mm"], letter, config)
    entries = [
        (fi.target_marker(config, target), style.capitalised(fi.target_name(config, target)))
        for target in targets
    ]
    entries.append((fi.target_marker(config, targets[0], filled=False), spec["key_clipped"]))
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    title = spec["title"]
    body = text.fill(spec["legend"], s6_values(frame, data["summary"], config), config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s6", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs"],
        status=text.figure_status("s6", config),
        input_groups=set(frame["cv_group"]),
        plotted_groups=set(stations["cv_group"]),
    )


def s6_values(frame: pd.DataFrame, summary: pd.DataFrame, config: dict) -> dict:
    spec = config["s6"]
    digits = spec["digits"]
    values = {
        "low": f"{spec['clip'][0]:g}",
        "high": f"{spec['clip'][1]:g}",
        "n_clipped": str(int(frame["clipped"].sum())),
        "n_values": str(len(frame)),
        **years(config),
    }
    for target, suffix in zip(fi.targets(config), "tdf", strict=True):
        row = frames.one_row(summary, target=target)
        values[f"median_{suffix}"] = f"{row['lag1_correlation_median']:.{digits}f}"
        values[f"min_{suffix}"] = f"{row['lag1_correlation_min']:.{digits}f}"
        values[f"max_{suffix}"] = f"{row['lag1_correlation_max']:.{digits}f}"
        values[f"ess_{suffix}"] = text.count(round(row["n_eff_sum"]), config)
    return values


def build_s6(guard, config: dict) -> output.FigureSpec:
    return draw_s6(s6_data(guard, config), config)
