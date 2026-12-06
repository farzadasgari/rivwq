from __future__ import annotations

import math

import numpy as np
import pandas as pd
from matplotlib.transforms import blended_transform_factory

from rivwq.viz import fig_m9, frames, output, panels, rows, settings, style, text

RATING = "rating_A"
NO_LEARNER = "none"


def names(config: dict) -> str:
    return config["supplement"]["names"]


def main_rows(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    return frame[frame["code_name"] == config["supplement"]["main_code"]]


def target_name(config: dict, target: str) -> str:
    return style.capitalised(frames.display(config, "targets", target))


def learner_offsets(config: dict) -> dict:
    order = config["learners"]["order"]
    spread = config["rows"]["learner_spread"]
    return dict(zip(order, rows.offsets(len(order), spread), strict=True))


def figure_for(config: dict, key: str, layout: rows.RowLayout):
    spec = config[key]
    box = spec["layout"]
    height = box["top_mm"] + layout.total * box["row_mm"] + box["bottom_mm"]
    if height > config["sizes_mm"]["max_height"]:
        raise frames.FrameError(f"{key}: the rows need more than the page height")
    fig = style.new_figure(config, spec["width"], height)
    return fig, height


def padded_ratio_limits(deltas, pad: float) -> tuple[float, float]:
    ratios = [math.exp(value) for value in deltas if np.isfinite(value)]
    return min([*ratios, 1.0]) / pad, max([*ratios, 1.0]) * pad


def right_text(ax, y: float, label: str, config: dict) -> None:
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(
        1.02, y, label, transform=transform, ha="left", va="center", color=config["palette"]["ink"]
    )


def s13_data(guard, config: dict) -> pd.DataFrame:
    frame = main_rows(guard.csv("oot_scoring", "spacecraft.csv"), config)
    return frame[frame["target"].isin(config["supplement"]["targets"])]


def draw_s13(frame: pd.DataFrame, config: dict) -> output.FigureSpec:
    spec = config["s13"]
    box = spec["layout"]
    crafts = list(spec["spacecraft_names"])
    blocks = [
        (
            target_name(config, target),
            [(craft, spec["spacecraft_names"][craft]) for craft in crafts],
        )
        for target in config["supplement"]["targets"]
    ]
    layout = rows.block_layout(blocks, config["rows"]["block_gap"])
    fig, height = figure_for(config, "s13", layout)
    ax = style.axes_top_mm(
        fig, box["left_mm"], box["top_mm"], box["width_mm"], layout.total * box["row_mm"]
    )
    offsets = learner_offsets(config)
    records = []
    for target, (header, _) in zip(config["supplement"]["targets"], blocks, strict=True):
        for craft in crafts:
            y = layout.positions[(header, craft)]
            part = frame[(frame["target"] == target) & (frame["spacecraft"] == craft)]
            if len(part) != len(config["learners"]["order"]):
                raise frames.FrameError(f"S13 {target} {craft}: expected one row per learner")
            counts = sorted({int(value) for value in part["rows"]})
            label = (
                spec["no_rows"]
                if counts == [0]
                else text.fill(spec["rows_text"], {"rows": " / ".join(map(str, counts))}, config)
            )
            right_text(ax, y, label, config)
            for row in part.itertuples():
                records.append(
                    {
                        "target": target,
                        "spacecraft": craft,
                        "learner": row.learner,
                        "rows": int(row.rows),
                        "pooled_delta": row.pooled_delta,
                        "source_file": "oot_scoring/spacecraft.csv",
                    }
                )
                if not np.isfinite(row.pooled_delta):
                    continue
                ax.plot(
                    row.pooled_delta,
                    y + offsets[row.learner],
                    zorder=3,
                    **style.marker_style(config, "Full", row.learner, "summary"),
                )
    panels.set_linear_x(ax, panels.padded(frame["pooled_delta"]), config)
    panels.zero_line(ax, config)
    ax.set_xlabel(spec["axis"])
    rows.apply_rows(ax, layout, box["header_x_mm"])
    rows.separators(ax, layout, config)
    panels.learner_key(fig, box["key_x_mm"], box["key_top_mm"], config)
    title = spec["title"]
    legend = text.legend(
        title, [text.fill(spec["legend"], {"names": names(config)}, config)], "s13", config
    )
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=legend,
        source=pd.DataFrame(records),
        sources=["oot_scoring"],
        status=text.figure_status("s13", config),
        series={"ratio": ["Full"]},
    )


def build_s13(guard, config: dict) -> output.FigureSpec:
    return draw_s13(s13_data(guard, config), config)


def four_stations(config: dict) -> dict:
    spec = config["s14"]["four_stations"]
    path = settings.REPO_ROOT / spec["file"]
    stations = settings.pointer_value(path, spec["stations_pointer"])
    share = float(settings.pointer_value(path, spec["share_pointer"]))
    return {
        "four_share": str(frames.level_percent(share)),
        "four_year": str(settings.rule_values(config)["oot_start"]),
        "four_list": ", ".join(stations[:-1]) + " and " + stations[-1],
    }


def s14_data(guard, config: dict) -> pd.DataFrame:
    frame = guard.csv("oot_scoring", "per_station.csv")
    frame["site_no"] = frame["site_no"].astype(str).str.zfill(8)
    return frame[frame["target"].isin(config["supplement"]["targets"])]


def scenario_key(code_name: str) -> str:
    return code_name.split("_", 1)[0]


def s14_blocks(frame: pd.DataFrame, config: dict, targets: list[str]) -> list:
    spec = config["s14"]
    main = main_rows(frame, config)
    blocks = []
    for target in targets:
        counts = main[main["target"] == target].groupby("site_no")["test_rows"].agg(set)
        stations = sorted(frame[frame["target"] == target]["site_no"].unique())
        labelled = []
        for site in stations:
            found = sorted(counts.get(site, set()))
            if len(found) > 1:
                raise frames.FrameError(f"S14 {target} {site}: row counts differ between learners")
            shown = str(found[0]) if found else "0"
            labelled.append((site, text.fill(spec["label"], {"site": site, "rows": shown}, config)))
        blocks.append((spec["block_titles"][target], labelled))
    return blocks


def draw_s14(frame: pd.DataFrame, config: dict) -> output.FigureSpec:
    spec = config["s14"]
    box = spec["layout"]
    codes = sorted(frame["code_name"].unique())
    layouts = [
        rows.block_layout(
            s14_blocks(frame, config, column), config["rows"]["block_gap"], spec["header_rows"]
        )
        for column in spec["columns"]
    ]
    total = max(layout.total for layout in layouts)
    height = box["top_mm"] + total * box["row_mm"] + box["bottom_mm"]
    fig = style.new_figure(config, spec["width"], height)
    width_mm, height_mm = style.figure_mm(fig)
    limits = padded_ratio_limits(frame["delta"], spec["limit_pad"])
    ticks = [tick for tick in spec["ticks"] if limits[0] <= tick <= limits[1]]
    offsets = learner_offsets(config)
    records = []
    for index, (column, layout) in enumerate(zip(spec["columns"], layouts, strict=True)):
        left = box["lefts_mm"][index]
        for position, code in enumerate(codes):
            x = left + position * (box["panel_mm"] + box["panel_gap_mm"])
            ax = style.axes_top_mm(fig, x, box["top_mm"], box["panel_mm"], total * box["row_mm"])
            panels.set_ratio_axis(ax, limits, config, "")
            ax.set_xticks(ticks)
            ax.set_xticklabels([panels.tick_text(tick) for tick in ticks])
            rows.apply_rows(ax, layout, box["header_x_mm"][index] if position == 0 else None)
            ax.set_ylim(total - 0.5, -0.5)
            rows.separators(ax, layout, config)
            ax.set_title(spec["scenario_titles"][scenario_key(code)], pad=3)
            for target in column:
                header = spec["block_titles"][target]
                part = frame[(frame["target"] == target) & (frame["code_name"] == code)]
                for row in part.itertuples():
                    y = layout.positions[(header, row.site_no)] + offsets[row.learner]
                    ax.plot(
                        math.exp(row.delta),
                        y,
                        zorder=3,
                        **style.marker_style(config, "Full", row.learner, "group_point_b"),
                    )
                    records.append(
                        {
                            "target": target,
                            "code_name": code,
                            "site_no": row.site_no,
                            "learner": row.learner,
                            "test_rows": int(row.test_rows),
                            "delta": row.delta,
                            "ratio": math.exp(row.delta),
                            "source_file": "oot_scoring/per_station.csv",
                        }
                    )
        centre = left + (len(codes) * box["panel_mm"] + (len(codes) - 1) * box["panel_gap_mm"]) / 2
        fig.text(
            centre / width_mm,
            1 - (box["top_mm"] + total * box["row_mm"] + box["bottom_mm"] * 0.55) / height_mm,
            config["supplement"]["axis_ratio"],
            ha="center",
            va="center",
        )
    panels.learner_key(fig, box["key_x_mm"], box["key_top_mm"], config)
    title = spec["title"]
    legend = text.legend(
        title,
        [text.fill(spec["legend"], {"names": names(config), **four_stations(config)}, config)],
        "s14",
        config,
    )
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=legend,
        source=pd.DataFrame(records),
        sources=["oot_scoring"],
        status=text.figure_status("s14", config),
        series={"ratio": ["Full"]},
    )


def build_s14(guard, config: dict) -> output.FigureSpec:
    return draw_s14(s14_data(guard, config), config)


def s15_data(guard, config: dict) -> pd.DataFrame:
    frame = main_rows(guard.csv("oot_scoring", "rating_comparisons.csv"), config)
    return frame[
        frame["target"].isin(config["supplement"]["targets"])
        & frame["comparison"].isin(config["s15"]["comparisons"])
    ]


def interval_level(frame: pd.DataFrame) -> str:
    levels = set(frame["confidence_level"])
    if len(levels) != 1:
        raise frames.FrameError("the interval level differs between rows")
    return str(frames.level_percent(float(levels.pop())))


def draw_s15(frame: pd.DataFrame, config: dict) -> output.FigureSpec:
    spec = config["s15"]
    box = spec["layout"]
    blocks = [
        (
            target_name(config, target),
            [
                (comparison, spec["comparison_labels"][comparison])
                for comparison in spec["comparisons"]
            ],
        )
        for target in config["supplement"]["targets"]
    ]
    layout = rows.block_layout(blocks, config["rows"]["block_gap"])
    fig, _ = figure_for(config, "s15", layout)
    ax = style.axes_top_mm(
        fig, box["left_mm"], box["top_mm"], box["width_mm"], layout.total * box["row_mm"]
    )
    offsets = learner_offsets(config)
    forest = []
    for target, (header, _) in zip(config["supplement"]["targets"], blocks, strict=True):
        for comparison in spec["comparisons"]:
            for learner in config["learners"]["order"]:
                row = frames.one_row(frame, target=target, comparison=comparison, learner=learner)
                forest.append(
                    panels.ForestRow(
                        y=layout.positions[(header, comparison)] + offsets[learner],
                        set_name=frames.comparison_parts(comparison)[0],
                        learner=learner,
                        mean_delta=float(row.mean_delta),
                        lower=float(row.interval_lower),
                        upper=float(row.interval_upper),
                        key={"target": target, "comparison": comparison},
                    )
                )
    records = panels.draw_forest(ax, forest, config, gains=False)
    values = [value for item in forest for value in panels.row_values(item)]
    panels.set_ratio_axis(ax, panels.ratio_limits(values), config, spec["axis"])
    rows.apply_rows(ax, layout, box["header_x_mm"])
    rows.separators(ax, layout, config)
    panels.learner_key(fig, box["key_x_mm"], box["key_top_mm"], config)
    rules = settings.rule_values(config)
    body = text.fill(
        spec["legend"],
        {
            "names": names(config),
            "train_start": str(rules["train_start"]),
            "train_end": str(rules["train_end"]),
            "level": interval_level(frame),
        },
        config,
    )
    title = spec["title"]
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s15", config),
        source=pd.DataFrame(records),
        sources=["oot_scoring"],
        status=text.figure_status("s15", config),
        series={"comparisons": ["Full", "R"]},
    )


def build_s15(guard, config: dict) -> output.FigureSpec:
    return draw_s15(s15_data(guard, config), config)


def s19_data(guard) -> dict:
    return {
        "events": guard.csv("e3_oot", "ext_e3_oot_events.csv"),
        "scores": guard.csv("e3_oot", "ext_e3_oot_scores.csv"),
    }


def s19_row_set(model: str) -> str:
    return "rows_with_rating" if model == RATING else "scenario_rows"


def s19_groups(events: pd.DataFrame, config: dict, threshold: int) -> list[str]:
    spec = config["s19"]
    found = None
    for row_set in ("scenario_rows", "rows_with_rating"):
        part = frames.select(events, target=spec["target"], threshold=threshold, row_set=row_set)
        groups = sorted(part[part["evaluable"].astype(bool)]["cv_group"])
        if found is not None and groups != found:
            raise frames.FrameError(f"S19 {threshold}: evaluable groups differ between row sets")
        found = groups
    return frames.group_order(config, found)


def s19_marker(config: dict, model: str, learner: str) -> dict:
    if model == RATING:
        return style.marker_style(config, RATING, config["learners"]["primary"], "group_point_b")
    return style.marker_style(config, model, learner, "group_point_b")


def draw_s19(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s19"]
    box = spec["layout"]
    blocks = []
    for threshold in spec["thresholds"]:
        groups = s19_groups(data["events"], config, threshold)
        header = text.fill(spec["threshold_header"], {"threshold": str(threshold)}, config)
        blocks.append(
            (header, [(group, frames.display(config, "groups", group)) for group in groups])
        )
    layout = rows.block_layout(blocks, config["rows"]["block_gap"])
    fig, _ = figure_for(config, "s19", layout)
    shifts = rows.offsets(len(spec["marker_order"]), spec["spread"])
    axes = [
        style.axes_top_mm(fig, left, box["top_mm"], box["width_mm"], layout.total * box["row_mm"])
        for left in box["lefts_mm"]
    ]
    records = []
    undefined = 0
    for threshold, (header, labelled) in zip(spec["thresholds"], blocks, strict=True):
        for group, _ in labelled:
            y = layout.positions[(header, group)]
            for (model, learner), shift in zip(spec["marker_order"], shifts, strict=True):
                row = frames.one_row(
                    data["scores"],
                    target=spec["target"],
                    threshold=threshold,
                    row_set=s19_row_set(model),
                    model=model,
                    learner=learner,
                    cv_group=group,
                )
                far = float(row.false_alarm_ratio)
                shown_far = spec["undefined_x"] if np.isnan(far) else far
                undefined += int(np.isnan(far))
                marks = s19_marker(config, model, learner)
                axes[0].plot(row.hit_rate, y + shift, zorder=3, clip_on=False, **marks)
                axes[1].plot(shown_far, y + shift, zorder=3, clip_on=False, **marks)
                records.append(
                    {
                        "threshold": threshold,
                        "cv_group": group,
                        "model": model,
                        "learner": learner,
                        "row_set": s19_row_set(model),
                        "hit_rate": float(row.hit_rate),
                        "false_alarm_ratio": far,
                        "source_file": "e3_oot/ext_e3_oot_scores.csv",
                    }
                )
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    for index, ax in enumerate(axes):
        rows.apply_rows(ax, layout, box["header_x_mm"] if index == 0 else None)
        rows.separators(ax, layout, config)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    axes[0].set_xlim(-0.04, 1.04)
    panels.plain_ticks(axes[0], "x", ticks)
    axes[0].set_xlabel(spec["axis_hit"])
    if undefined:
        axes[1].set_xlim(spec["undefined_x"] - 0.06, 1.04)
        axes[1].set_xticks([spec["undefined_x"], *ticks])
        axes[1].set_xticklabels([spec["undefined_label"], *[text.tick(tick) for tick in ticks]])
        axes[1].axvline(
            spec["undefined_x"] / 2,
            color=config["palette"]["separator"],
            linewidth=config["lines_pt"]["minimum"],
        )
    else:
        axes[1].set_xlim(-0.04, 1.04)
        panels.plain_ticks(axes[1], "x", ticks)
    axes[1].set_xlabel(spec["axis_far"])
    entries = [
        (s19_marker(config, model, config["learners"]["primary"]), spec["key_labels"][model])
        for model in spec["key_labels"]
    ]
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    panels.learner_key(
        fig, box["key_x_mm"], box["key_top_mm"] + box["key_row_mm"], config, set_name="R"
    )
    groups_text = "; ".join(
        f"{header}: " + ", ".join(label for _, label in labelled) for header, labelled in blocks
    )
    note = (
        text.fill(spec["undefined_some"], {"n_none": str(undefined)}, config)
        if undefined
        else spec["undefined_none"]
    )
    rules = settings.rule_values(config)
    body = text.fill(
        spec["legend"],
        {
            "names": names(config),
            "train_start": str(rules["train_start"]),
            "train_end": str(rules["train_end"]),
            "groups": groups_text,
            "undefined": note,
        },
        config,
    )
    title = text.fill(
        spec["title"],
        {"thresholds": " and ".join(str(threshold) for threshold in spec["thresholds"])},
        config,
    )
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s19", config),
        source=pd.DataFrame(records),
        sources=["e3_oot"],
        status=text.figure_status("s19", config),
        input_groups={group for _, labelled in blocks for group, _ in labelled},
        plotted_groups={record["cv_group"] for record in records},
        series={"events": ["Full", "R", RATING]},
    )


def build_s19(guard, config: dict) -> output.FigureSpec:
    return draw_s19(s19_data(guard), config)


def s21_data(guard) -> dict:
    return {
        "coverage": guard.csv("e4_oot", "ext_e4_oot_coverage.csv"),
        "e4_summary": guard.csv("e4_oot", "ext_e4_oot_summary.csv"),
    }


def draw_s21(tables: dict, config: dict) -> output.FigureSpec:
    spec = config["s21"]
    box = spec["layout"]
    fig = style.new_figure(config, spec["width"], spec["height_mm"])
    width_mm, height_mm = style.figure_mm(fig)
    sources = ("e4_oot/ext_e4_oot_coverage.csv", "e4_oot/ext_e4_oot_summary.csv")
    letters = iter("abcd")
    found = []
    for row_index, target in enumerate(config["targets"]["order"]):
        for column, learner in enumerate(config["learners"]["order"]):
            letter = next(letters)
            points = fig_m9.interval_points(tables, config, target, learner, letter, sources)
            ax = style.axes_top_mm(
                fig,
                box["lefts_mm"][column],
                box["tops_mm"][row_index],
                box["width_mm"],
                box["height_mm"],
            )
            fig_m9.draw_interval_panel(ax, points, target, config)
            style.letter_at(
                fig,
                box["letter_x_mm"][column],
                box["tops_mm"][row_index] - box["letter_above_mm"],
                letter,
                config,
            )
            found.append(points)
    for column, learner in enumerate(config["learners"]["order"]):
        fig.text(
            (box["lefts_mm"][column] + box["width_mm"] / 2) / width_mm,
            1 - spec["column_title_top_mm"] / height_mm,
            spec["learner_titles"][learner],
            ha="center",
            va="top",
        )
    rules = settings.rule_values(config)
    levels = sorted(set(tables["coverage"]["level"]))
    other = [level for level in levels if not frames.same_level(level, config["m9"]["level_b"])]
    body = text.fill(
        spec["legend"],
        {
            "names": names(config),
            "unit_t": config["units"]["turbidity"]["model_scale"],
            "unit_d": config["units"]["dissolved_oxygen"]["model_scale"],
            "train_start": str(rules["train_start"]),
            "train_end": str(rules["train_end"]),
            "other_level": " and ".join(frames.level_text(level) for level in other),
        },
        config,
    )
    title = text.fill(spec["title"], {"level": frames.level_text(config["m9"]["level_b"])}, config)
    points = pd.concat(found, ignore_index=True)
    groups = set(points["cv_group"]) - {fig_m9.POOLED}
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s21", config),
        source=points,
        sources=["e4_oot"],
        status=text.figure_status("s21", config),
        input_groups=groups,
        plotted_groups=groups,
        series={"intervals": fig_m9.MODELS},
    )


def build_s21(guard, config: dict) -> output.FigureSpec:
    return draw_s21(s21_data(guard), config)
