from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory

from rivwq.viz import figure_inputs as fi
from rivwq.viz import frames, output, panels, rows, settings, style, text

SPREAD_GID = "row_spread"
MEDIAN_GID = "row_median"


def years(config: dict) -> dict:
    rules = settings.rule_values(config)
    return {"train_start": rules["train_start"], "train_end": rules["train_end"]}


def swatch_key(fig, x_mm: float, top_mm: float, entries, config: dict, row_mm: float) -> float:
    width_mm, height_mm = style.figure_mm(fig)
    layout = config["layout_mm"]
    swatch = layout["key_line"]
    limit = width_mm - layout["text_gap"]
    x = x_mm
    top = top_mm
    for colour, label in entries:
        shown = fig.text(0, 0, label, ha="left", va="top", color=config["palette"]["ink"])
        needed = swatch + layout["text_gap"] + panels.text_width_mm(fig, shown)
        if x + needed > limit and x > x_mm:
            x = x_mm
            top += row_mm
        centre = top + style.points_to_mm(config["type"]["size_pt"]) / 2 + 0.4
        fig.add_artist(
            Rectangle(
                (x / width_mm, 1 - (centre + 1.2) / height_mm),
                swatch / width_mm,
                2.4 / height_mm,
                transform=fig.transFigure,
                facecolor=colour,
                edgecolor=colour,
                linewidth=config["lines_pt"]["minimum"],
            )
        )
        shown.set_position(((x + swatch + layout["text_gap"]) / width_mm, 1 - top / height_mm))
        x += needed + layout["key_gap"]
    return top


def count_ticks(ax, config: dict) -> None:
    ticks = [value for value in ax.get_xticks() if float(value).is_integer()]
    if len(ticks) != len(ax.get_xticks()):
        return
    ax.set_xticks(ticks)
    ax.set_xticklabels([text.count(value, config) for value in ticks])


def right_value(ax, y: float, label: str, x: float, config: dict) -> None:
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(
        x, y, label, transform=transform, ha="left", va="center", color=config["palette"]["ink"]
    )


def header(fig, x_mm: float, top_mm: float, letter: str, label: str, config: dict) -> None:
    width_mm, height_mm = style.figure_mm(fig)
    style.letter_at(fig, x_mm, top_mm, letter, config)
    fig.text((x_mm + 5.0) / width_mm, 1 - top_mm / height_mm, label, ha="left", va="top")


def s2_data(guard, config: dict) -> dict:
    return {
        "funnel": fi.audit(guard, "06_full_funnel.csv"),
        "reasons": fi.audit(guard, "06_full_exclusion_reasons.csv"),
        "overpass": fi.audit(guard, "06e_op_station_target_counts.csv"),
        "features": fi.feature_checks(guard),
    }


def funnel_steps(data: dict, target: str, config: dict) -> list[dict]:
    spec = config["s2"]
    funnel = frames.select(data["funnel"], site_layer=spec["layer"], period=spec["period"])
    reasons = frames.select(data["reasons"], site_layer=spec["layer"], period=spec["period"])
    part = frames.select(funnel, target=target)
    if part.empty:
        raise frames.FrameError(f"S2: no funnel rows for {target}")
    masked = reasons[(reasons["step"] == "scene_mask") & reasons["site_no"].isin(part["site_no"])]
    mask_losses = masked.groupby("reason")["scenes"].sum()
    window = frames.select(reasons, step="reading_in_window", target=target)
    checked = frames.select(reasons, step="qc", target=target)
    overpass = frames.select(data["overpass"], site_layer=spec["layer"], target=target)
    collapsed = int(overpass["rows_gate"].sum())
    full = int(data["features"][target]["complete_case_rows"]["Full"])
    losses = {
        "no_water_pixels": int(mask_losses.get("no_water_pixels", 0)),
        "no_valid_pixels": int(mask_losses.get("no_valid_pixels", 0)),
        "below_minimum_valid_share": int(mask_losses.get("below_minimum_valid_share", 0)),
        "no_reading_in_window": int(window["scenes"].sum()),
        "quality_control": int(checked[checked["reason"].isin(spec["qc_reasons"])]["scenes"].sum()),
        "second_scene": int(overpass["dropped_gate"].sum()),
        "missing_predictor": collapsed - full,
    }
    kept = {
        "extracted": int(part["scenes_extraction"].sum()),
        "valid": int(part["scenes_valid"].sum()),
        "reading": int(part["scenes_with_reading"].sum()),
        "passed": int(part["scenes_valid_target"].sum()),
        "collapsed": collapsed,
        "full": full,
    }
    steps = []
    for step in spec["steps"]:
        step_losses = {
            reason: losses[reason]
            for reason, look in spec["losses"].items()
            if look["step"] == step
        }
        steps.append({"target": target, "step": step, "kept": kept[step], "losses": step_losses})
    assert_funnel_adds_up(steps)
    return steps


def assert_funnel_adds_up(steps: list[dict]) -> None:
    for previous, current in zip(steps, steps[1:], strict=False):
        lost = current["losses"].values()
        if any(value < 0 for value in lost):
            raise frames.FrameError(f"S2: a negative loss at {current['step']}")
        if current["kept"] + sum(lost) != previous["kept"]:
            raise frames.FrameError(
                f"S2: kept plus losses at {current['step']} differ from the step before"
            )


def draw_funnel(ax, steps: list[dict], config: dict) -> list[dict]:
    spec = config["s2"]
    height = spec["bar_height"]
    layout = rows.block_layout(
        [("", [(item["step"], spec["steps"][item["step"]]) for item in steps])], 0
    )
    records = []
    for item in steps:
        y = layout.positions[("", item["step"])]
        ax.add_patch(
            Rectangle(
                (0, y - height / 2),
                item["kept"],
                height,
                facecolor=spec["kept_colour"],
                edgecolor=spec["kept_colour"],
                linewidth=config["lines_pt"]["minimum"],
                zorder=2,
            )
        )
        start = item["kept"]
        for reason, lost in item["losses"].items():
            colour = spec["losses"][reason]["colour"]
            if lost > 0:
                ax.add_patch(
                    Rectangle(
                        (start, y - height / 2),
                        lost,
                        height,
                        facecolor=colour,
                        edgecolor=colour,
                        linewidth=config["lines_pt"]["minimum"],
                        zorder=2,
                    )
                )
            start += lost
            records.append(
                {"target": item["target"], "step": item["step"], "kind": reason, "rows": lost}
            )
        right_value(ax, y, text.count(item["kept"], config), spec["layout"]["count_x"], config)
        records.append(
            {"target": item["target"], "step": item["step"], "kind": "kept", "rows": item["kept"]}
        )
    top = steps[0]["kept"]
    panels.set_linear_x(ax, (0, top * 1.02), config)
    count_ticks(ax, config)
    ax.set_xlabel(spec["axis"])
    rows.apply_rows(ax, layout, spec["layout"]["left_mm"])
    return records


def draw_s2(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s2"]
    box = spec["layout"]
    targets = fi.targets(config)
    count = len(spec["steps"])
    panel_height = count * box["row_mm"]
    height = (
        box["first_top_mm"]
        + len(targets) * panel_height
        + (len(targets) - 1) * box["panel_gap_mm"]
        + box["bottom_mm"]
    )
    fig = fi.figure_for(config, "s2", height)
    entries = [(spec["kept_colour"], spec["kept_label"])]
    entries += [(look["colour"], look["label"]) for look in spec["losses"].values()]
    swatch_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config, box["key_row_mm"])
    records = []
    values = {}
    for index, target in enumerate(targets):
        top = box["first_top_mm"] + index * (panel_height + box["panel_gap_mm"])
        ax = style.axes_top_mm(fig, box["left_mm"], top, box["width_mm"], panel_height)
        ax.spines["left"].set_visible(False)
        steps = funnel_steps(data, target, config)
        records += draw_funnel(ax, steps, config)
        header(
            fig,
            box["letter_x_mm"],
            top - box["header_above_mm"],
            "abc"[index],
            style.capitalised(fi.target_name(config, target)),
            config,
        )
        kept = {item["step"]: item["kept"] for item in steps}
        suffix = {"turbidity": "t", "dissolved_oxygen": "d", "fchl": "f"}[target]
        values[f"scene_{suffix}"] = text.count(kept["passed"], config)
        values[f"days_{suffix}"] = text.count(kept["collapsed"], config)
        values[f"full_{suffix}"] = text.count(kept["full"], config)
    title = spec["title"]
    body = text.fill(spec["legend"], {**values, **years(config)}, config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s2", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs", "features"],
        status=text.figure_status("s2", config),
    )


def build_s2(guard, config: dict) -> output.FigureSpec:
    return draw_s2(s2_data(guard, config), config)


def stage_marker(config: dict, stage: str, size_key: str = "summary") -> dict:
    look = config["s3"]["stages"][stage]
    face = look["colour"] if look["fill"] == "filled" else config["palette"]["surface"]
    return {
        "marker": look["marker"],
        "markersize": config["markers_pt"][size_key],
        "markerfacecolor": face,
        "markeredgecolor": look["colour"],
        "markeredgewidth": config["markers_pt"]["edge"],
        "linestyle": "none",
    }


def s3_data(guard, config: dict) -> pd.DataFrame:
    pooled = fi.audit(guard, "06_full_selection_pooled.csv")
    return frames.select(pooled, site_no=config["s3"]["station"])


def stage_row(frame: pd.DataFrame, target: str, stage: str) -> pd.Series:
    return frames.one_row(frame, target=target, stage=stage)


def share_rows(target: str, config: dict) -> list[tuple[str, str]]:
    spec = config["s3"]
    found = list(spec["seasons"].items())
    if target == spec["above_target"]:
        found.append(("share_above_threshold", spec["above_row"]))
    return found


def draw_quantiles(ax, frame, target, layout, config) -> list[dict]:
    spec = config["s3"]
    records = []
    for stage, look in spec["stages"].items():
        row = stage_row(frame, target, stage)
        y = layout.positions[("", stage)]
        low, q25, median, q75, high = (float(row[name]) for name in spec["quantiles"])
        ax.plot(
            [low, high],
            [y, y],
            color=look["colour"],
            linewidth=config["lines_pt"]["minimum"],
            solid_capstyle="butt",
            zorder=2,
        )
        ax.plot(
            [q25, q75],
            [y, y],
            color=look["colour"],
            linewidth=spec["thick_pt"],
            solid_capstyle="butt",
            zorder=2,
        )
        ax.plot(median, y, zorder=3, **stage_marker(config, stage))
        records.append(
            {
                "panel": "a",
                "target": target,
                "stage": stage,
                **{name: row[name] for name in spec["quantiles"]},
            }
        )
    return records


def draw_shares(ax, frame, target, layout, columns, panel, config) -> list[dict]:
    spec = config["s3"]
    stages = list(spec["stages"])
    offsets = dict(zip(stages, rows.offsets(len(stages), spec["spread"]), strict=True))
    records = []
    for column, _ in columns:
        for stage in stages:
            value = float(stage_row(frame, target, stage)[column])
            ax.plot(
                value,
                layout.positions[("", column)] + offsets[stage],
                zorder=3,
                **stage_marker(config, stage, "group_point_b"),
            )
            records.append(
                {
                    "panel": panel,
                    "target": target,
                    "stage": stage,
                    "quantity": column,
                    "share": value,
                }
            )
    return records


def draw_smd(ax, frame, target, layout, config) -> list[dict]:
    spec = config["s3"]
    records = []
    for stage in list(spec["stages"])[1:]:
        value = float(stage_row(frame, target, stage)[spec["smd_column"]])
        y = layout.positions[("", stage)]
        ax.plot(value, y, zorder=3, **stage_marker(config, stage))
        right_value(
            ax, y, text.signed(f"{value:.{spec['smd_digits']}f}"), spec["layout"]["value_x"], config
        )
        records.append(
            {"panel": "d", "target": target, "stage": stage, "smd_within_station": value}
        )
    return records


def share_limits(frame: pd.DataFrame, columns) -> tuple[float, float]:
    found = [float(value) for column in columns for value in frame[column] if np.isfinite(value)]
    return 0.0, max(found) * 1.08


def draw_s3(frame: pd.DataFrame, config: dict) -> output.FigureSpec:
    spec = config["s3"]
    box = spec["layout"]
    stage_labels = [(stage, look["label"]) for stage, look in spec["stages"].items()]
    quantile_layout = rows.block_layout([("", stage_labels)], 0)
    smd_layout = rows.block_layout([("", stage_labels[1:])], 0)
    discharge = list(spec["discharge"].items())
    discharge_layout = rows.block_layout([("", discharge)], 0)
    longest = max((share_rows(target, config) for target in spec["targets"]), key=len)
    share_layout = rows.block_layout([("", longest)], 0)
    layouts = [quantile_layout, share_layout, discharge_layout, smd_layout]
    last = len(layouts) - 1
    height = box["tops_mm"][last] + layouts[last].total * box["row_mm"][last] + 13.0
    fig = fi.figure_for(config, "s3", height)
    width_mm, height_mm = style.figure_mm(fig)
    records = []
    axes = {index: [] for index in range(len(layouts))}
    for column, target in enumerate(spec["targets"]):
        left = box["lefts_mm"][column]
        label_x = box["lefts_mm"][0] if column == 0 else None
        for index, layout in enumerate(layouts):
            ax = style.axes_top_mm(
                fig,
                left,
                box["tops_mm"][index],
                box["width_mm"],
                layout.total * box["row_mm"][index],
            )
            rows.apply_rows(ax, layout, label_x)
            axes[index].append(ax)
        records += draw_quantiles(axes[0][column], frame, target, quantile_layout, config)
        records += draw_shares(
            axes[1][column], frame, target, share_layout, share_rows(target, config), "b", config
        )
        records += draw_shares(
            axes[2][column], frame, target, discharge_layout, discharge, "c", config
        )
        records += draw_smd(axes[3][column], frame, target, smd_layout, config)
        fig.text(
            (left + box["width_mm"] / 2) / width_mm,
            1 - box["title_top_mm"] / height_mm,
            style.capitalised(fi.target_name(config, target)),
            ha="center",
            va="top",
        )
    quantile_values = [float(value) for name in spec["quantiles"] for value in frame[name]]
    share_columns = [*spec["seasons"], "share_above_threshold"]
    limits = [
        panels.padded(quantile_values),
        share_limits(frame, share_columns),
        share_limits(frame, list(spec["discharge"])),
        panels.padded(list(frame[spec["smd_column"]])),
    ]
    labels = [spec["axis_quantiles"], spec["axis_shares"], spec["axis_shares"], spec["axis_smd"]]
    for index, ax_list in axes.items():
        for ax in ax_list:
            panels.set_linear_x(ax, limits[index], config)
            ax.set_xlabel(labels[index])
            if index in (0, 3):
                panels.zero_line(ax, config)
    for letter, top in zip("abcd", box["tops_mm"], strict=True):
        style.letter_at(fig, box["letter_x_mm"], top - box["letter_above_mm"], letter, config)
    entries = [
        (stage_marker(config, stage), look["label"]) for stage, look in spec["stages"].items()
    ]
    half = len(entries) // 2
    for line, chosen in enumerate((entries[:half], entries[half:])):
        top = box["key_top_mm"] + line * box["key_row_mm"]
        panels.marker_key(fig, box["key_x_mm"], top, chosen, config)
    turbidity = spec["above_target"]
    every = stage_row(frame, turbidity, "all_days")
    matched = stage_row(frame, turbidity, "matched_days")
    values = {
        "winter_matched": percent_one(matched["season_DJF"]),
        "winter_all": percent_one(every["season_DJF"]),
        "summer_matched": percent_one(matched["season_JJA"]),
        "summer_all": percent_one(every["season_JJA"]),
        "above_matched": percent_one(matched["share_above_threshold"]),
        "above_all": percent_one(every["share_above_threshold"]),
        **years(config),
    }
    title = spec["title"]
    body = text.fill(spec["legend"], values, config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s3", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs"],
        status=text.figure_status("s3", config),
    )


def percent_one(value: float) -> str:
    return f"{100 * float(value):.1f}%"


def build_s3(guard, config: dict) -> output.FigureSpec:
    return draw_s3(s3_data(guard, config), config)


def s4_data(guard, config: dict) -> dict:
    spec = config["s4"]
    station_list = fi.stations(guard, config)
    primary = set(station_list.loc[station_list["layer"] == spec["layer"], "site_no"])
    differences = fi.audit(guard, "06_full_window_differences.csv")
    summary = fi.audit(guard, "06_full_variant_summary.csv")
    return {
        "summary": frames.select(summary, factor=spec["factor"], site_layer=spec["layer"]),
        "differences": differences[differences["site_no"].isin(primary)],
    }


def draw_s4(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s4"]
    box = spec["layout"]
    targets = fi.targets(config)
    fig = fi.figure_for(config, "s4", spec["height_mm"])
    width_mm, height_mm = style.figure_mm(fig)
    variants = list(spec["variants"].items())
    count_layout = rows.block_layout([("", variants)], 0)
    ax = style.axes_top_mm(
        fig, box["left_mm"], box["top_mm"], box["width_mm"], count_layout.total * box["row_mm"]
    )
    rows.apply_rows(ax, count_layout, box["label_x_mm"])
    offsets = dict(zip(targets, rows.offsets(len(targets), spec["spread"]), strict=True))
    records = []
    counts = []
    for variant, _ in variants:
        for target in targets:
            row = frames.one_row(data["summary"], level=variant, target=target)
            ax.plot(
                row["rows_gate"],
                count_layout.positions[("", variant)] + offsets[target],
                zorder=3,
                **fi.target_marker(config, target),
            )
            counts.append(row["rows_gate"])
            records.append(
                {
                    "panel": "a",
                    "variant": variant,
                    "target": target,
                    "matched_rows": int(row["rows_gate"]),
                }
            )
    panels.set_linear_x(ax, panels.padded(counts), config)
    count_ticks(ax, config)
    ax.set_xlabel(spec["axis_counts"])
    style.letter_at(fig, box["letter_x_mm"], box["top_mm"] - box["letter_above_mm"], "a", config)
    entries = [
        (fi.target_marker(config, target), style.capitalised(fi.target_name(config, target)))
        for target in targets
    ]
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    window_layout = rows.block_layout(
        [("", [item for item in variants if item[0] != spec["primary_variant"]])], 0
    )
    for index, target in enumerate(targets):
        top = box["b_tops_mm"][index]
        part = frames.select(data["differences"], target=target)
        axis = style.axes_top_mm(
            fig, box["left_mm"], top, box["b_width_mm"], window_layout.total * box["b_row_mm"]
        )
        rows.apply_rows(axis, window_layout, box["label_x_mm"])
        values = []
        for variant, _ in variants[1:]:
            chosen = frames.select(part, window=variant)
            y = window_layout.positions[("", variant)]
            small = fi.target_marker(config, target, "group_point", filled=False)
            spread = rows.offsets(len(chosen), spec["station_spread"])
            axis.plot(
                chosen["median_abs_difference"],
                [y + offset for offset in spread],
                zorder=3,
                gid=SPREAD_GID,
                **small,
            )
            middle = float(chosen["median_abs_difference"].median())
            half = spec["median_half_height"]
            axis.plot(
                [middle, middle],
                [y - half, y + half],
                color=spec["median_colour"],
                linewidth=config["lines_pt"]["emphasis"],
                solid_capstyle="butt",
                zorder=2,
                gid=MEDIAN_GID,
            )
            values += list(chosen["median_abs_difference"])
            for station in chosen.itertuples():
                records.append(
                    {
                        "panel": "bcd"[index],
                        "variant": variant,
                        "target": target,
                        "site_no": station.site_no,
                        "median_abs_difference": station.median_abs_difference,
                    }
                )
            records.append(
                {
                    "panel": "bcd"[index],
                    "variant": variant,
                    "target": target,
                    "site_no": "median over stations",
                    "median_abs_difference": middle,
                }
            )
        panels.set_linear_x(axis, panels.padded(values), config)
        axis.set_xlabel(text.fill(spec["axis_difference"], {"unit": spec["units"][target]}, config))
        header(
            fig,
            box["letter_x_mm"],
            top - box["letter_above_mm"],
            "bcd"[index],
            style.capitalised(fi.target_name(config, target)),
            config,
        )
    title = spec["title"]
    body = text.fill(spec["legend"], years(config), config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s4", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs", "sites"],
        status=text.figure_status("s4", config),
    )


def build_s4(guard, config: dict) -> output.FigureSpec:
    return draw_s4(s4_data(guard, config), config)


def s11_data(guard, config: dict) -> pd.DataFrame:
    loss = fi.audit(guard, "06_full_pixel_loss.csv")
    return frames.select(loss, site_layer=config["s11"]["layer"])


def decile_shares(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    spec = config["s11"]
    records = []
    for row in frame.itertuples():
        for quantity, look in spec["quantities"].items():
            records.append(
                {
                    "site_no": row.site_no,
                    "decile": int(row.decile),
                    "quantity": quantity,
                    "share": fi.share(getattr(row, look["column"]), row.scenes),
                }
            )
    return pd.DataFrame(records)


def draw_s11(frame: pd.DataFrame, config: dict) -> output.FigureSpec:
    spec = config["s11"]
    box = spec["layout"]
    shares = decile_shares(frame, config)
    fig = fi.figure_for(config, "s11", spec["height_mm"])
    records = []
    for index, (quantity, look) in enumerate(spec["quantities"].items()):
        ax = style.axes_top_mm(
            fig, box["lefts_mm"][index], box["top_mm"], box["width_mm"], box["height_mm"]
        )
        part = shares[shares["quantity"] == quantity]
        for _, station in part.groupby("site_no"):
            ordered = station.sort_values("decile")
            ax.plot(
                ordered["decile"],
                ordered["share"],
                color=spec["station_colour"],
                linewidth=config["lines_pt"]["minimum"],
                zorder=2,
            )
            records += [{**item, "line": "station"} for item in ordered.to_dict("records")]
        middle = part.groupby("decile")["share"].median()
        ax.plot(
            middle.index,
            middle.values,
            color=spec["median_colour"],
            linewidth=config["lines_pt"]["emphasis"],
            marker="o",
            markersize=config["markers_pt"]["group_point_b"],
            markerfacecolor=spec["median_colour"],
            markeredgecolor=spec["median_colour"],
            zorder=3,
        )
        records += [
            {
                "site_no": "median over stations",
                "decile": int(decile),
                "quantity": quantity,
                "share": float(value),
                "line": "median",
            }
            for decile, value in middle.items()
        ]
        ax.set_xlim(0.5, 10.5)
        panels.plain_ticks(ax, "x", list(range(1, 11)))
        ax.set_ylim(0, 1)
        panels.plain_ticks(ax, "y", spec["ticks"])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_xlabel(spec["axis_decile"])
        ax.set_ylabel(spec["axis_share"])
        header(
            fig,
            box["letter_x_mm"][index],
            box["top_mm"] - box["letter_above_mm"],
            "ab"[index],
            look["title"],
            config,
        )
    entries = [
        (
            {
                "color": spec["station_colour"],
                "linewidth": config["lines_pt"]["minimum"],
                "linestyle": "-",
            },
            spec["key_station"],
        ),
        (
            {
                "color": spec["median_colour"],
                "linewidth": config["lines_pt"]["emphasis"],
                "linestyle": "-",
            },
            spec["key_median"],
        ),
    ]
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    title = spec["title"]
    body = text.fill(
        spec["legend"], {"n_stations": str(frame["site_no"].nunique()), **years(config)}, config
    )
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s11", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs"],
        status=text.figure_status("s11", config),
    )


def build_s11(guard, config: dict) -> output.FigureSpec:
    return draw_s11(s11_data(guard, config), config)
