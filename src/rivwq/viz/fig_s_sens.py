from __future__ import annotations

import pandas as pd

from rivwq.viz import fig_s_oot, frames, output, panels, rows, settings, style, text


def names(config: dict) -> str:
    return config["supplement"]["names"]


def interval_line(ax, lower: float, upper: float, y: float, set_name: str, config: dict) -> None:
    ax.plot(
        [lower, upper],
        [y, y],
        color=style.set_spec(config, set_name)["colour"],
        linewidth=config["lines_pt"]["interval"],
        solid_capstyle="butt",
        zorder=2,
    )


def s16_data(guard) -> dict:
    stations = guard.csv("sensitivity", "fchl_per_station.csv")
    stations["site_no"] = stations["site_no"].astype(str).str.zfill(8)
    return {
        "results": guard.csv("sensitivity", "fchl_results.csv"),
        "stations": stations,
        "skill": guard.csv("sensitivity", "fchl_skill.csv"),
    }


def colour_set(config: dict, model: str) -> str:
    spec = config["s16"]
    return spec["skill_colour_sets"].get(model, spec["skill_colour_default"])


def skill_marker(config: dict, model: str, learner: str) -> dict:
    marks = style.marker_style(config, colour_set(config, model), learner, "group_point_b")
    return marks | {"marker": config["s16"]["skill_marker"]}


def learner_label(config: dict, learner: str) -> str:
    return style.capitalised(frames.display(config, "learners", learner))


def model_label(config: dict, model: str) -> str:
    shown = config["s16"]["row_names"].get(model, config["display_names"]["sets"][model])
    return style.capitalised(shown)


def draw_s16(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s16"]
    box = spec["layout"]
    learners = config["learners"]["order"]
    delta_blocks = [
        (title, [(learner, learner_label(config, learner)) for learner in learners])
        for title in spec["schemes"].values()
    ]
    present = set(frames.select(data["skill"], reference=spec["skill_reference"])["model"])
    models = [model for model in spec["skill_models"] if model in present]
    skill_blocks = [
        (title, [(model, model_label(config, model)) for model in models])
        for title in spec["schemes"].values()
    ]
    gap = config["rows"]["block_gap"]
    delta_layout = rows.block_layout(delta_blocks, gap)
    skill_layout = rows.block_layout(skill_blocks, gap)
    height = box["tops_mm"][1] + skill_layout.total * box["row_mm"] + box["bottom_mm"]
    fig = style.new_figure(config, spec["width"], height)
    ax_delta = style.axes_top_mm(
        fig, box["left_mm"], box["tops_mm"][0], box["width_mm"], delta_layout.total * box["row_mm"]
    )
    ax_skill = style.axes_top_mm(
        fig, box["left_mm"], box["tops_mm"][1], box["width_mm"], skill_layout.total * box["row_mm"]
    )
    records = []
    values = []
    for scheme, title in spec["schemes"].items():
        for learner in learners:
            y = delta_layout.positions[(title, learner)]
            pooled = frames.one_row(data["results"], scheme=scheme, learner=learner)
            stations = frames.select(data["stations"], scheme=scheme, learner=learner)
            for row in stations.itertuples():
                ax_delta.plot(
                    row.delta,
                    y,
                    zorder=3,
                    **style.group_point_style(config, "Full", learner),
                )
                values.append(row.delta)
                records.append(
                    {
                        "panel": "a",
                        "scheme": scheme,
                        "learner": learner,
                        "site_no": row.site_no,
                        "delta": row.delta,
                        "source_file": "sensitivity/fchl_per_station.csv",
                    }
                )
            interval_line(ax_delta, pooled.interval_lower, pooled.interval_upper, y, "Full", config)
            ax_delta.plot(
                pooled.mean_delta,
                y,
                zorder=4,
                **style.marker_style(config, "Full", learner, "summary"),
            )
            values += [pooled.interval_lower, pooled.interval_upper, pooled.mean_delta]
            records.append(
                {
                    "panel": "a",
                    "scheme": scheme,
                    "learner": learner,
                    "site_no": "pooled",
                    "delta": pooled.mean_delta,
                    "interval_lower": pooled.interval_lower,
                    "interval_upper": pooled.interval_upper,
                    "source_file": "sensitivity/fchl_results.csv",
                }
            )
    panels.set_linear_x(ax_delta, panels.padded(values), config)
    panels.zero_line(ax_delta, config)
    ax_delta.set_xlabel(spec["axis_delta"])
    rows.apply_rows(ax_delta, delta_layout, box["header_x_mm"])
    rows.separators(ax_delta, delta_layout, config)
    offsets = fig_s_oot.learner_offsets(config)
    skills = []
    for scheme, title in spec["schemes"].items():
        for model in models:
            for learner in learners:
                row = frames.one_row(
                    data["skill"],
                    scheme=scheme,
                    learner=learner,
                    model=model,
                    reference=spec["skill_reference"],
                )
                ax_skill.plot(
                    row.macro_skill,
                    skill_layout.positions[(title, model)] + offsets[learner],
                    zorder=3,
                    **skill_marker(config, model, learner),
                )
                skills.append(row.macro_skill)
                records.append(
                    {
                        "panel": "b",
                        "scheme": scheme,
                        "learner": learner,
                        "model": model,
                        "macro_skill": row.macro_skill,
                        "source_file": "sensitivity/fchl_skill.csv",
                    }
                )
    panels.set_linear_x(ax_skill, panels.padded(skills), config)
    panels.zero_line(ax_skill, config)
    ax_skill.set_xlabel(spec["axis_skill"])
    rows.apply_rows(ax_skill, skill_layout, box["header_x_mm"])
    rows.separators(ax_skill, skill_layout, config)
    for letter, top in zip("ab", box["tops_mm"], strict=True):
        style.letter_at(fig, box["letter_x_mm"], top - box["letter_above_mm"], letter, config)
    panels.learner_key(fig, box["key_x_mm"], box["key_top_mm"], config)
    levels = set(data["results"]["confidence_level"])
    if len(levels) != 1:
        raise frames.FrameError("S16: the interval level differs between rows")
    body = text.fill(
        spec["legend"],
        {
            "names": names(config),
            "n_stations": str(data["stations"]["site_no"].nunique()),
            "level": str(frames.level_percent(float(levels.pop()))),
        },
        config,
    )
    title = spec["title"]
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s16", config),
        source=pd.DataFrame(records),
        sources=["sensitivity"],
        status=text.figure_status("s16", config),
        series={
            "delta": ["Full"],
            **{f"skill {model}": [colour_set(config, model)] for model in models},
        },
    )


def build_s16(guard, config: dict) -> output.FigureSpec:
    return draw_s16(s16_data(guard), config)


def s17_data(guard) -> dict:
    return {
        "skill": guard.csv("ladder", "skill_summary.csv"),
        "inflation": guard.csv("ladder", "inflation.csv"),
    }


def design_rows(skill: pd.DataFrame, target: str, model: str, reference: str) -> pd.DataFrame:
    return frames.select(skill, target=target, model=model, reference=reference, role="main")


def draw_design_panel(ax, frame, layout, column: str, set_name: str, config: dict) -> list:
    spec = config["s17"]
    offsets = fig_s_oot.learner_offsets(config)
    found = []
    for design in spec["designs"]:
        for learner in config["learners"]["order"]:
            part = frames.select(frame, scheme=design, learner=learner)
            seeded = part["split_seed"].notna().any()
            size = "group_point" if seeded else "summary"
            for row in part.itertuples():
                ax.plot(
                    getattr(row, column),
                    layout.positions[("", design)] + offsets[learner],
                    zorder=3,
                    **style.marker_style(config, set_name, learner, size),
                )
                found.append(
                    {
                        "design": design,
                        "learner": learner,
                        "split_seed": row.split_seed,
                        "statistic": column,
                        "value": getattr(row, column),
                    }
                )
    return found


def inflation_rows(inflation: pd.DataFrame, target: str, learner: str, config: dict) -> list:
    frame = frames.select(
        inflation,
        target=target,
        learner=learner,
        statistic="gain_inflation",
        model="Full",
        reference="R",
        role="main",
    )
    tuning = frames.select(frame, component="tuning")
    if tuning["value"].nunique() != 1:
        raise frames.FrameError("S17: the tuning part differs between decompositions")
    return [
        frames.one_row(
            frame, decomposition=decomposition, component=component, split_seed_summary=summary
        )
        for decomposition, component, summary, _ in config["s17"]["components"]
    ]


def draw_s17(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s17"]
    box = spec["layout"]
    fig = style.new_figure(config, spec["width"], spec["height_mm"])
    width_mm, height_mm = style.figure_mm(fig)
    design_layout = rows.block_layout(
        [("", [(design, label) for design, label in spec["designs"].items()])], 0
    )
    component_layout = rows.block_layout(
        [("", [(index, item[3]) for index, item in enumerate(spec["components"])])], 0
    )
    offsets = fig_s_oot.learner_offsets(config)
    records = []
    panel_axes = {"a": [], "b": [], "c": []}
    for column, target in enumerate(config["targets"]["order"]):
        left = box["left_mm"][column]
        header_x = box["letter_x_mm"] if column == 0 else None
        for letter, top, layout in zip(
            "abc", box["tops_mm"], (design_layout, design_layout, component_layout), strict=True
        ):
            ax = style.axes_top_mm(fig, left, top, box["width_mm"], layout.total * box["row_mm"])
            rows.apply_rows(ax, layout, header_x)
            panel_axes[letter].append(ax)
        gain = design_rows(data["skill"], target, "Full", "R")
        skill = design_rows(data["skill"], target, "R", "S")
        for item in draw_design_panel(
            panel_axes["a"][column], gain, design_layout, "gain", "Full", config
        ):
            records.append({**item, "panel": "a", "target": target})
        for item in draw_design_panel(
            panel_axes["b"][column], skill, design_layout, "macro_skill", "R", config
        ):
            records.append({**item, "panel": "b", "target": target})
        ax_c = panel_axes["c"][column]
        for learner in config["learners"]["order"]:
            for index, row in enumerate(inflation_rows(data["inflation"], target, learner, config)):
                y = component_layout.positions[("", index)] + offsets[learner]
                interval_line(ax_c, row.interval_lower, row.interval_upper, y, "Full", config)
                ax_c.plot(
                    row.value, y, zorder=4, **style.marker_style(config, "Full", learner, "summary")
                )
                records.append(
                    {
                        "panel": "c",
                        "target": target,
                        "learner": learner,
                        "component": spec["components"][index][3],
                        "value": row.value,
                        "interval_lower": row.interval_lower,
                        "interval_upper": row.interval_upper,
                    }
                )
        fig.text(
            (left + box["width_mm"] / 2) / width_mm,
            1 - box["title_top_mm"] / height_mm,
            fig_s_oot.target_name(config, target),
            ha="center",
            va="top",
        )
    frame = pd.DataFrame(records)
    for letter, axis_label in zip(
        "abc", (spec["axis_gain"], spec["axis_skill"], spec["axis_inflation"]), strict=True
    ):
        part = frame[frame["panel"] == letter]
        values = [*part["value"], *part.get("interval_lower", pd.Series(dtype=float)).dropna()]
        values += list(part.get("interval_upper", pd.Series(dtype=float)).dropna())
        limits = panels.padded(values)
        for ax in panel_axes[letter]:
            panels.set_linear_x(ax, limits, config)
            panels.zero_line(ax, config)
            ax.set_xlabel(axis_label)
    for letter, top in zip("abc", box["tops_mm"], strict=True):
        style.letter_at(fig, box["letter_x_mm"], top - box["letter_above_mm"], letter, config)
    panels.learner_key(fig, box["key_x_mm"], box["key_top_mm"], config)
    rules = settings.rule_values(config)
    body = text.fill(
        spec["legend"],
        {
            "names": names(config),
            "train_start": str(rules["train_start"]),
            "train_end": str(rules["train_end"]),
            "level": str(frames.level_percent(float(rules["bootstrap_level"]))),
        },
        config,
    )
    title = spec["title"]
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s17", config),
        source=frame,
        sources=["ladder"],
        status=text.figure_status("s17", config),
        series={"gain": ["Full"], "skill": ["R"]},
    )


def build_s17(guard, config: dict) -> output.FigureSpec:
    return draw_s17(s17_data(guard), config)
