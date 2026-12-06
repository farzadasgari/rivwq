from __future__ import annotations

import math

import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import yaml

from rivwq.viz import checks, fig_s_oot, frames, output, panels, rows, settings, style, text

LEARNER_ORDER = ["random_forest", "hist_gradient_boosting"]


def names(config: dict) -> str:
    return config["supplement"]["names"]


def log_ticks(low: float, high: float, mantissas: list[int]) -> list[float]:
    found = []
    for power in range(math.floor(math.log10(low)), math.ceil(math.log10(high)) + 1):
        for mantissa in mantissas:
            value = mantissa * 10**power
            if low <= value <= high:
                found.append(float(value))
    return found


def s12_data(guard) -> dict:
    return {
        "points": guard.csv("e5", "ext_e5_plot_data.csv"),
        "spearman": guard.csv("e5", "ext_e5_spearman.csv"),
    }


def excluded_names(value, config: dict) -> str:
    groups = frames.split_list(value)
    return " and ".join(frames.display(config, "groups", group) for group in groups)


def spearman_text(table: pd.DataFrame, statistic: str, config: dict) -> str:
    parts = []
    for target in config["targets"]["order"]:
        rows_found = frames.select(table, target=target, statistic=statistic)
        full = rows_found[rows_found["excluded_groups"].isna()]
        reduced = rows_found[rows_found["excluded_groups"].notna()]
        values = {}
        for suffix, part in (("", full), ("_without", reduced)):
            for key, learner in zip(("first", "second"), LEARNER_ORDER, strict=True):
                row = frames.one_row(part, learner=learner)
                values[f"{key}{suffix}"] = text.number(row.spearman, "spearman", config)
            counts = {int(value) for value in part["n"]}
            if len(counts) != 1:
                raise frames.FrameError("S12: group counts differ between learners")
            values[f"n{suffix}"] = str(counts.pop())
        exclusions = set(reduced["excluded_groups"])
        if len(exclusions) != 1:
            raise frames.FrameError("S12: excluded groups differ between learners")
        values["excluded"] = excluded_names(exclusions.pop(), config)
        values["target"] = frames.display(config, "targets", target)
        parts.append(text.fill(config["s12"]["spearman_part"], values, config))
    return "; ".join(parts)


def partner_points(part: pd.DataFrame, group: str, statistic: str, config: dict) -> list:
    others = part[(part["cv_group"] == group) & (part["learner"] != config["learners"]["primary"])]
    return [(row.distance_km, getattr(row, statistic)) for row in others.itertuples()]


def group_label(config: dict, group: str) -> str:
    return config["s12"]["label_text"].get(group, frames.display(config, "groups", group))


def draw_s12(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s12"]
    box = spec["layout"]
    points = data["points"]
    fig = style.new_figure(config, spec["width"], spec["height_mm"])
    distances = points["distance_km"].to_numpy(dtype=float)
    low, high = distances.min() / spec["x_pad"], distances.max() * spec["x_pad"]
    ticks = log_ticks(low, high, spec["distance_mantissas"])
    if spec["x_min_km"] > low:
        raise frames.FrameError("the S12 lower distance limit would cut markers or ticks")
    low = spec["x_min_km"]
    letters = iter("abcd")
    records = []
    for row_index, (statistic, settings_row) in enumerate(spec["statistics"].items()):
        for column, target in enumerate(config["targets"]["order"]):
            ax = style.axes_top_mm(
                fig,
                box["lefts_mm"][column],
                box["tops_mm"][row_index],
                box["width_mm"],
                box["height_mm"],
            )
            part = frames.select(points, target=target)
            for row in part.itertuples():
                ax.plot(
                    row.distance_km,
                    getattr(row, statistic),
                    zorder=3,
                    label=checks.group_tag(row.cv_group),
                    gid=checks.LABEL_TARGET_GID
                    if row.learner == config["learners"]["primary"]
                    else None,
                    **style.marker_style(config, settings_row["set"], row.learner, "group_point_b"),
                )
                records.append(
                    {
                        "panel": statistic,
                        "target": target,
                        "learner": row.learner,
                        "cv_group": row.cv_group,
                        "distance_km": row.distance_km,
                        "value": getattr(row, statistic),
                        "source_file": "e5/ext_e5_plot_data.csv",
                    }
                )
            ax.set_xscale("log")
            ax.set_xlim(low, high)
            ax.set_xticks(ticks)
            ax.set_xticklabels([text.tick(tick) for tick in ticks])
            ax.xaxis.set_minor_locator(ticker.NullLocator())
            values = part[statistic].to_numpy(dtype=float)
            pad = spec["y_pad"] * (values.max() - values.min())
            bottom, top = min(values.min(), 0) - pad, max(values.max(), 0) + pad
            locator = ticker.MaxNLocator(spec["y_tick_count"])
            panels.plain_ticks(
                ax,
                "y",
                [value for value in locator.tick_values(bottom, top) if bottom <= value <= top],
            )
            extra = spec["y_extend_low"].get(statistic, {}).get(target, 0.0)
            ax.set_ylim(bottom - extra, top)
            ax.axhline(
                0,
                color=config["palette"]["reference_line"],
                linewidth=config["lines_pt"]["reference"],
            )
            ax.set_ylabel(settings_row["axis"])
            ax.set_xlabel(spec["axis_distance"])
            ax.set_title(fig_s_oot.target_name(config, target), loc="left", pad=3)
            ax.grid(True)
            ax.set_axisbelow(True)
            primary = frames.select(part, learner=config["learners"]["primary"])
            items = [
                (
                    row.distance_km,
                    getattr(row, statistic),
                    group_label(config, row.cv_group),
                    partner_points(part, row.cv_group, statistic, config),
                    row.cv_group,
                )
                for row in primary.sort_values("distance_km").itertuples()
            ]
            panels.raise_overlapped_targets(ax, spec["overlap_target_zorder"])
            candidates = panels.ring_candidates(spec["label_radii"], spec["label_angles"])
            panels.leader_labels(ax, items, candidates, config)
            style.letter_at(
                fig,
                box["letter_x_mm"][column],
                box["tops_mm"][row_index] - box["letter_above_mm"],
                next(letters),
                config,
            )
    panels.learner_key(fig, box["key_x_mm"], box["key_top_mm"], config)
    body = text.fill(
        spec["legend"],
        {
            "names": names(config),
            "spearman_delta": spearman_text(data["spearman"], "delta_full_vs_r", config),
            "spearman_skill": spearman_text(data["spearman"], "skill_r_vs_s", config),
        },
        config,
    )
    title = spec["title"]
    groups = set(points["cv_group"])
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s12", config),
        source=pd.DataFrame(records),
        sources=["e5"],
        status=text.figure_status("s12", config),
        input_groups=groups,
        plotted_groups=groups,
        series={"distance": ["Full", "R"]},
    )


def build_s12(guard, config: dict) -> output.FigureSpec:
    return draw_s12(s12_data(guard), config)


def group_blocks(groups_by_block: list[tuple[str, list[str]]], config: dict) -> list:
    return [
        (header, [(group, frames.display(config, "groups", group)) for group in groups])
        for header, groups in groups_by_block
    ]


def panel_figure(config: dict, key: str, layout: rows.RowLayout, columns: int):
    spec = config[key]
    box = spec["layout"]
    height = box["top_mm"] + layout.total * box["row_mm"] + box["bottom_mm"]
    if height > config["sizes_mm"]["max_height"]:
        raise frames.FrameError(f"{key}: the rows need more than the page height")
    fig = style.new_figure(config, spec["width"], height)
    axes = [
        style.axes_top_mm(
            fig,
            box["left_mm"] + index * (box["panel_mm"] + box["gap_mm"]),
            box["top_mm"],
            box["panel_mm"],
            layout.total * box["row_mm"],
        )
        for index in range(columns)
    ]
    return fig, axes


def column_title(fig, ax, label: str, config: dict, key: str) -> None:
    box = config[key]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    left = ax.get_position().x0 * width_mm
    fig.text(
        (left + box["panel_mm"] / 2) / width_mm,
        1 - (box["top_mm"] - box["title_gap_mm"]) / height_mm,
        label,
        ha="center",
        va="bottom",
        linespacing=1.05,
    )


def two_row_key(fig, models: list[str], box: dict, config: dict, markers: dict | None = None):
    primary = config["learners"]["primary"]
    entries = [
        (marks_with(config, model, primary, "summary", markers or {}), model) for model in models
    ]
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    panels.learner_key(
        fig, box["key_x_mm"], box["key_top_mm"] + box["key_row_mm"], config, set_name="R"
    )


def shared_xlabel(fig, axes, label: str, config: dict, key: str) -> None:
    box = config[key]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    left = axes[0].get_position().x0 * width_mm
    right = axes[-1].get_position().x1 * width_mm
    fig.text(
        (left + right) / 2 / width_mm,
        box["bottom_mm"] * 0.3 / height_mm,
        label,
        ha="center",
        va="center",
    )


def s18_data(guard, config: dict) -> dict:
    return {
        scheme: guard.csv("e1", file_name) for scheme, file_name in config["s18"]["files"].items()
    }


def marks_with(config: dict, model: str, learner: str, size_key: str, markers: dict) -> dict:
    marks = style.marker_style(config, model, learner, size_key)
    if model in markers:
        marks["marker"] = markers[model]
    return marks


def draw_s18(tables: dict, config: dict) -> output.FigureSpec:
    spec = config["s18"]
    box = spec["layout"]
    forms = config["m8"]["forms"]
    blocks = []
    for scheme, title in spec["schemes"].items():
        found = frames.select(tables[scheme], model="Full", reference=forms[0])["cv_group"]
        blocks.append((title, frames.group_order(config, set(found))))
    layout = rows.block_layout(group_blocks(blocks, config), config["rows"]["block_gap"])
    fig, axes = panel_figure(config, "s18", layout, len(forms))
    markers = [
        (model, learner) for model in spec["models"] for learner in config["learners"]["order"]
    ]
    shifts = dict(zip(markers, rows.offsets(len(markers), spec["spread"]), strict=True))
    records = []
    values = []
    for ax, form in zip(axes, forms, strict=True):
        for scheme, title in spec["schemes"].items():
            frame = frames.select(tables[scheme], reference=form, model=spec["models"])
            for row in frame.itertuples():
                y = layout.positions[(title, row.cv_group)] + shifts[(row.model, row.learner)]
                ax.plot(
                    row.delta,
                    y,
                    zorder=3,
                    **marks_with(config, row.model, row.learner, "group_point", spec["markers"]),
                )
                values.append(row.delta)
                records.append(
                    {
                        "scheme": scheme,
                        "form": form,
                        "model": row.model,
                        "learner": row.learner,
                        "cv_group": row.cv_group,
                        "delta": row.delta,
                        "source_file": f"e1/{spec['files'][scheme]}",
                    }
                )
    finite = np.asarray(values, dtype=float)
    pad = 0.06 * (finite.max() - finite.min())
    limits = (min(finite.min(), 0) - pad, max(finite.max(), 0) + pad)
    for index, (ax, form) in enumerate(zip(axes, forms, strict=True)):
        ax.set_xlim(*limits)
        panels.plain_ticks(
            ax, "x", [tick for tick in spec["ticks"] if limits[0] <= tick <= limits[1]]
        )
        ax.axvline(
            0,
            color=config["palette"]["reference_line"],
            linewidth=config["lines_pt"]["reference"],
            zorder=1,
        )
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        rows.apply_rows(ax, layout, box["header_x_mm"] if index == 0 else None)
        rows.separators(ax, layout, config)
        column_title(fig, ax, spec["form_titles"][form], config, "s18")
    shared_xlabel(fig, axes, spec["axis"], config, "s18")
    two_row_key(fig, spec["models"], box, config, spec["markers"])
    title = spec["title"]
    body = text.fill(spec["legend"], {"names": names(config)}, config)
    groups = {group for _, found in blocks for group in found}
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s18", config),
        source=pd.DataFrame(records),
        sources=["e1"],
        status=text.figure_status("s18", config),
        input_groups=groups,
        plotted_groups={record["cv_group"] for record in records},
        series={"models": spec["models"]},
    )


def build_s18(guard, config: dict) -> output.FigureSpec:
    return draw_s18(s18_data(guard, config), config)


def bins_count(config: dict) -> str:
    extension = yaml.safe_load(
        (settings.REPO_ROOT / config["m9"]["rule_files"]["extension"]).read_text(encoding="utf-8")
    )
    return str(extension["e4"]["bins"])


def draw_s20(coverage: pd.DataFrame, config: dict) -> output.FigureSpec:
    spec = config["s20"]
    box = spec["layout"]
    blocks = [
        (
            fig_s_oot.target_name(config, target),
            frames.group_order(config, set(frames.select(coverage, target=target)["cv_group"])),
        )
        for target in config["targets"]["order"]
    ]
    layout = rows.block_layout(group_blocks(blocks, config), config["rows"]["block_gap"])
    fig, axes = panel_figure(config, "s20", layout, len(spec["columns"]))
    shifts = dict(
        zip(
            [tuple(item) for item in spec["marker_order"]],
            rows.offsets(len(spec["marker_order"]), spec["spread"]),
            strict=True,
        )
    )
    records = []
    for index, (ax, (method, level)) in enumerate(zip(axes, spec["columns"], strict=True)):
        part = frames.select(coverage, method=method)
        part = part[[frames.same_level(value, level) for value in part["level"]]]
        for target, (header, _) in zip(config["targets"]["order"], blocks, strict=True):
            for row in frames.select(part, target=target).itertuples():
                y = (
                    layout.positions[(header, row.cv_group)]
                    + shifts[(row.feature_set, row.learner)]
                )
                ax.plot(
                    row.coverage,
                    y,
                    zorder=3,
                    clip_on=False,
                    **style.marker_style(config, row.feature_set, row.learner, "group_point"),
                )
                records.append(
                    {
                        "method": method,
                        "level": level,
                        "target": target,
                        "model": row.feature_set,
                        "learner": row.learner,
                        "cv_group": row.cv_group,
                        "coverage": row.coverage,
                        "source_file": "e4/ext_e4_coverage.csv",
                    }
                )
        ax.axvline(
            level,
            color=config["palette"]["reference_line"],
            linestyle="--",
            linewidth=config["lines_pt"]["reference"],
            zorder=1,
        )
        ax.set_xlim(-0.03, 1.03)
        panels.plain_ticks(ax, "x", spec["ticks"])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        rows.apply_rows(ax, layout, box["header_x_mm"] if index == 0 else None)
        rows.separators(ax, layout, config)
        label = f"{spec['method_titles'][method]}, {frames.level_text(level)}"
        column_title(fig, ax, label, config, "s20")
    shared_xlabel(fig, axes, spec["axis"], config, "s20")
    two_row_key(fig, ["R", "Full"], box, config)
    title = spec["title"]
    body = text.fill(spec["legend"], {"names": names(config), "bins": bins_count(config)}, config)
    groups = {group for _, found in blocks for group in found}
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s20", config),
        source=pd.DataFrame(records),
        sources=["e4"],
        status=text.figure_status("s20", config),
        input_groups=groups,
        plotted_groups={record["cv_group"] for record in records},
        series={"coverage": ["R", "Full"]},
    )


def build_s20(guard, config: dict) -> output.FigureSpec:
    return draw_s20(guard.csv("e4", "ext_e4_coverage.csv"), config)
