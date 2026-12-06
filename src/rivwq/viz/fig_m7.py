from __future__ import annotations

import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle

from rivwq.viz import colour, frames, output, panels, settings, style, text

SOURCES = ["headline", "oot_scoring", "sensitivity"]
DESIGNS = ["headline", "out_of_time"]
FLOOR_TOLERANCE = 1e-12
MODELS = ["R", "Full"]
LOG_TICKS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
LOG_PAD = 1.3
STRIP_PAD = 0.03


def load(guard) -> dict:
    return {
        "skill": guard.csv("headline", "skill_summary.csv"),
        "comparisons": guard.csv("headline", "comparisons.csv"),
        "oot_skill": guard.csv("oot_scoring", "skill.csv"),
        "oot_floors": guard.csv("oot_scoring", "floors.csv"),
        "sensitivity": guard.csv("sensitivity", "comparisons.csv"),
        "deciles": guard.csv("sensitivity", "regime_deciles.csv"),
        "regimes": guard.csv("sensitivity", "regimes.csv"),
    }


def check_floors_agree(tables: dict) -> None:
    for row in tables["oot_floors"].itertuples():
        twin = frames.select(
            tables["oot_skill"],
            learner=row.learner,
            target=row.target,
            code_name=row.code_name,
            model=row.model,
            reference=row.reference,
        )
        if (
            len(twin) == 1
            and abs(float(twin.iloc[0].macro_skill) - row.macro_skill) > FLOOR_TOLERANCE
        ):
            raise frames.FrameError(
                f"floor skill differs between skill.csv and floors.csv: {row.model}"
            )


def oot_skill_row(tables: dict, config: dict, target: str, learner: str, model: str):
    filters = {
        "target": target,
        "learner": learner,
        "model": model,
        "reference": "R",
        "code_name": config["m7"]["oot_scenario"],
    }
    rows = frames.select(tables["oot_skill"], **filters)
    if len(rows) == 1:
        return rows.iloc[0], "oot_scoring/skill.csv"
    return frames.one_row(tables["oot_floors"], **filters), "oot_scoring/floors.csv"


def heat_record(target, learner, design, model, value, source) -> dict:
    return {
        "panel": "a",
        "target": target,
        "learner": learner,
        "design": design,
        "model": model,
        "reference": "R",
        "metric": "macro_skill",
        "value": float(value),
        "source_file": source,
    }


def heatmap_values(tables: dict, config: dict) -> pd.DataFrame:
    records = []
    for target, learner, design in column_keys(config):
        for model in config["m7"]["heatmap_sets"]:
            if design == "headline":
                row = frames.one_row(
                    tables["skill"], target=target, learner=learner, model=model, reference="R"
                )
                records.append(
                    heat_record(
                        target,
                        learner,
                        design,
                        model,
                        row.macro_skill,
                        "headline/skill_summary.csv",
                    )
                )
            else:
                row, source = oot_skill_row(tables, config, target, learner, model)
                records.append(heat_record(target, learner, design, model, row.macro_skill, source))
    return pd.DataFrame(records)


def strip_record(target, learner, model, row, source) -> dict:
    gain_lower, gain_upper = frames.gain_interval(row.interval_lower, row.interval_upper)
    return {
        "panel": "b",
        "target": target,
        "learner": learner,
        "design": "headline",
        "model": model,
        "reference": "R",
        "metric": "gain",
        "value": float(row.gain),
        "mean_delta": float(row.mean_delta),
        "interval_lower": gain_lower,
        "interval_upper": gain_upper,
        "confidence_level": float(row.confidence_level),
        "source_file": source,
    }


def strip_values(tables: dict, config: dict) -> pd.DataFrame:
    target = config["m7"]["strip_target"]
    records = []
    for learner in config["learners"]["order"]:
        full = frames.one_row(
            tables["comparisons"], target=target, learner=learner, comparison="Full_vs_R"
        )
        frames.assert_gain_matches(full.mean_delta, full.gain, "strip Full")
        records.append(strip_record(target, learner, "Full", full, "headline/comparisons.csv"))
        for model in config["m7"]["ablations"]:
            row = frames.one_row(
                tables["sensitivity"],
                scenario="ablations",
                role="versus_r",
                target=target,
                learner=learner,
                comparison=f"{model}_vs_R",
            )
            frames.assert_gain_matches(row.mean_delta, row.gain, f"strip {model}")
            records.append(strip_record(target, learner, model, row, "sensitivity/comparisons.csv"))
    return pd.DataFrame(records)


def decile_values(tables: dict, config: dict) -> pd.DataFrame:
    learner = config["learners"]["primary"]
    rows = frames.select(tables["deciles"], target="turbidity", learner=learner).sort_values(
        "decile"
    )
    if list(rows["interval"].unique()) != ["none"]:
        raise frames.FrameError("decile rows carry an interval; the panel draws none")
    records = []
    for row in rows.itertuples():
        for model in MODELS:
            records.append(
                {
                    "panel": "c",
                    "target": "turbidity",
                    "learner": learner,
                    "design": "headline",
                    "model": model,
                    "metric": "log_error",
                    "value": float(getattr(row, f"log_error_{model}")),
                    "decile": int(row.decile),
                    "edge_lower_fnu": float(row.edge_lower_fnu),
                    "edge_upper_fnu": float(row.edge_upper_fnu),
                    "rows": int(row.rows),
                    "source_file": "sensitivity/regime_deciles.csv",
                }
            )
    return pd.DataFrame(records)


def regime_values(tables: dict, config: dict) -> pd.DataFrame:
    learner = config["learners"]["primary"]
    row = frames.one_row(
        tables["regimes"], target="turbidity", learner=learner, side=config["m7"]["regime_side"]
    )
    return pd.DataFrame(
        [
            {
                "panel": "c",
                "target": "turbidity",
                "learner": learner,
                "design": "headline",
                "model": model,
                "metric": "log_error",
                "value": float(getattr(row, f"log_error_{model}")),
                "interval_lower": float(getattr(row, f"log_error_{model}_interval_lower")),
                "interval_upper": float(getattr(row, f"log_error_{model}_interval_upper")),
                "decile": "regime",
                "threshold_fnu": int(row.threshold_fnu),
                "rows": int(row.rows),
                "groups_with_rows": int(row.groups_with_rows),
                "source_file": "sensitivity/regimes.csv",
            }
            for model in MODELS
        ]
    )


def skill_map(config: dict) -> tuple[ListedColormap, TwoSlopeNorm]:
    colours = colour.diverging_colours(config)[::-1]
    low, centre, high = config["m7"]["heat_scale"]
    return ListedColormap(colours, name="skill"), TwoSlopeNorm(vmin=low, vcenter=centre, vmax=high)


def clipped(value: float, config: dict) -> float:
    low, _, high = config["m7"]["heat_scale"]
    return float(np.clip(value, low, high))


def cell_text_colour(rgba, config: dict) -> str:
    if style.lightness(colour.rgb_to_hex(rgba[:3])) < config["colormaps"]["dark_text_below_lstar"]:
        return config["palette"]["surface"]
    return config["palette"]["ink"]


def column_keys(config: dict) -> list[tuple[str, str, str]]:
    return [
        (target, learner, design)
        for target in config["targets"]["order"]
        for design in DESIGNS
        for learner in config["learners"]["order"]
    ]


def draw_heatmap(ax, heat: pd.DataFrame, config: dict) -> None:
    colours, norm = skill_map(config)
    sets = config["m7"]["heatmap_sets"]
    columns = column_keys(config)
    for column_index, (target, learner, design) in enumerate(columns):
        for row_index, model in enumerate(sets):
            value = frames.one_row(
                heat, target=target, learner=learner, design=design, model=model
            ).value
            rgba = colours(norm(clipped(value, config)))
            ax.add_patch(
                Rectangle(
                    (column_index, row_index),
                    1,
                    1,
                    facecolor=rgba,
                    edgecolor=config["palette"]["surface"],
                    linewidth=config["lines_pt"]["minimum"],
                )
            )
            ax.text(
                column_index + 0.5,
                row_index + 0.5,
                text.number(value, "heat_cell", config),
                ha="center",
                va="center",
                color=cell_text_colour(rgba, config),
            )
    ax.set_xlim(0, len(columns))
    ax.set_ylim(len(sets), 0)
    ax.set_yticks([index + 0.5 for index in range(len(sets))])
    ax.set_yticklabels([config["m7"]["row_names"][model] for model in sets])
    ax.set_xticks([index + 0.5 for index in range(len(columns))])
    ax.set_xticklabels([config["m7"]["learner_short"][learner] for _, learner, _ in columns])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_heat_headers(fig, ax, config: dict) -> None:
    layout = config["m7"]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    columns = column_keys(config)
    cell = layout["heat_width_mm"] / len(columns)
    left = layout["heat_left_mm"]
    for target_index, target in enumerate(config["targets"]["order"]):
        span = cell * len(columns) / 2
        fig.text(
            (left + span * (target_index + 0.5)) / width_mm,
            1 - layout["target_header_top_mm"] / height_mm,
            style.capitalised(frames.display(config, "targets", target)),
            ha="center",
            va="top",
        )
        for design_index, design in enumerate(DESIGNS):
            centre = left + span * target_index + cell * 2 * (design_index + 0.5)
            fig.text(
                centre / width_mm,
                1 - layout["design_header_top_mm"] / height_mm,
                config["m7"]["design_labels"][design],
                ha="center",
                va="top",
                color=config["palette"]["ink_secondary"],
            )
    for target_index in range(1, len(config["targets"]["order"])):
        ax.axvline(
            target_index * len(columns) / 2,
            color=config["palette"]["surface"],
            linewidth=config["lines_pt"]["emphasis"] * 2,
        )


def draw_colour_bar(fig, config: dict) -> None:
    layout = config["m7"]["layout"]
    colours, norm = skill_map(config)
    ax = style.axes_top_mm(
        fig,
        layout["bar_left_mm"],
        layout["bar_top_mm"],
        layout["bar_width_mm"],
        layout["bar_height_mm"],
    )
    values = np.linspace(norm.vmin, norm.vmax, len(colours.colors) * 2)
    ax.imshow(
        values[None, :],
        cmap=colours,
        norm=norm,
        aspect="auto",
        extent=[norm.vmin, norm.vmax, 0, 1],
        interpolation="nearest",
    )
    ax.set_yticks([])
    panels.plain_ticks(ax, "x", layout["bar_ticks"])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(config["m7"]["bar_label"])


def strip_labels(config: dict) -> list[str]:
    names = config["m7"]["strip_labels"]
    return [names[model] for model in config["m7"]["removals_shown"]]


def full_lines(ax, strip: pd.DataFrame, config: dict) -> None:
    colour_value = style.set_spec(config, "Full")["colour"]
    lines = config["m7"]["full_lines"]
    for learner in config["learners"]["order"]:
        full = frames.one_row(strip, learner=learner, model="Full")
        ax.axvline(
            full.value,
            color=colour_value,
            linewidth=config["lines_pt"]["data"],
            linestyle=style.LINE_STYLES[lines[learner]],
            zorder=2,
        )
    right = float(frames.select(strip, model="Full")["value"].max())
    ax.text(
        right + config["m7"]["layout"]["full_label_dx"],
        config["m7"]["layout"]["header_row"],
        config["m7"]["full_label"],
        ha="left",
        va="center",
        color=colour_value,
    )


def draw_strip(ax, strip: pd.DataFrame, config: dict) -> None:
    order = config["m7"]["removals_shown"]
    offset = config["m7"]["layout"]["strip_learner_offset"]
    bar = config["m7"]["strip_interval_colour"]
    full_lines(ax, strip, config)
    for learner_index, learner in enumerate(config["learners"]["order"]):
        rows = frames.select(strip, learner=learner).set_index("model")
        for index, model in enumerate(order):
            row = rows.loc[model]
            y = index + offset * (2 * learner_index - 1)
            ax.plot(
                [row.interval_lower, row.interval_upper],
                [y, y],
                color=bar,
                linewidth=config["lines_pt"]["emphasis"] * 2,
                solid_capstyle="butt",
                zorder=1,
            )
            ax.plot(
                row.value, y, zorder=3, **style.marker_style(config, "Full", learner, "summary")
            )
    ax.set_ylim(len(order) - 0.5, config["m7"]["layout"]["header_row"] - 0.5)
    labels = [config["m7"]["row_header"], *strip_labels(config)]
    panels.row_labels(
        ax, [config["m7"]["layout"]["header_row"], *range(len(order))], labels, config
    )
    ax.axvline(
        0, color=config["palette"]["reference_line"], linewidth=config["lines_pt"]["reference"]
    )
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    low = min(0.0, float(strip["interval_lower"].min())) - STRIP_PAD
    high = float(strip["interval_upper"].max()) + STRIP_PAD
    ax.set_xlim(low, high)
    step = config["m7"]["layout"]["strip_tick_step"]
    first = np.ceil(low / step) * step
    panels.plain_ticks(ax, "x", [round(value, 6) + 0.0 for value in np.arange(first, high, step)])
    ax.set_xlabel(config["m7"]["strip_axis"])


def draw_strip_callout(ax, strip: pd.DataFrame, config: dict) -> None:
    spec = config["m7"]["callouts"]["removal"]
    learner = config["learners"]["primary"]
    rows = frames.select(strip, learner=learner).set_index("model")
    full, removed = rows.loc["Full"], rows.loc[spec["model"]]
    shown = text.fill(
        spec["text"],
        {
            "full": text.number(full.value, "gain", config),
            "removed": text.number(removed.value, "gain", config),
        },
        config,
    )
    index = config["m7"]["removals_shown"].index(spec["model"])
    learner_index = config["learners"]["order"].index(learner)
    y = index + config["m7"]["layout"]["strip_learner_offset"] * (2 * learner_index - 1)
    right = max(
        float(frames.select(strip, model="Full")["value"].max()),
        float(frames.select(strip, model=spec["model"])["interval_upper"].max()),
    )
    place = (right + spec["dx"], index + spec["dy"])
    panels.callout(ax, (removed.value, y), place, shown, config, ha="left")


def draw_deciles(ax, deciles: pd.DataFrame, regime: pd.DataFrame, config: dict) -> None:
    learner = config["learners"]["primary"]
    regime_x = deciles["decile"].max() + config["m7"]["layout"]["regime_offset"]
    curves = {model: frames.select(deciles, model=model).sort_values("decile") for model in MODELS}
    ax.fill_between(
        curves["Full"]["decile"],
        curves["Full"]["value"],
        curves["R"]["value"],
        color=config["m7"]["gain_area_colour"],
        linewidth=0,
        zorder=1,
    )
    for model in MODELS:
        spec = style.set_spec(config, model)
        rows = frames.select(deciles, model=model).sort_values("decile")
        ax.plot(
            rows["decile"],
            rows["value"],
            color=spec["colour"],
            linewidth=config["lines_pt"]["data"],
            zorder=2,
        )
        ax.plot(
            rows["decile"],
            rows["value"],
            zorder=3,
            **style.marker_style(config, model, learner, "summary"),
        )
        point = frames.one_row(regime, model=model)
        ax.plot(
            [regime_x, regime_x],
            [point.interval_lower, point.interval_upper],
            color=spec["colour"],
            linewidth=config["lines_pt"]["interval"],
            solid_capstyle="butt",
            zorder=2,
        )
        ax.plot(
            regime_x, point.value, zorder=3, **style.marker_style(config, model, learner, "summary")
        )
        last = rows.iloc[0]
        ax.text(
            last.decile - config["m7"]["layout"]["decile_label_dx"],
            last.value,
            frames.display(config, "sets", model),
            ha="right",
            va="center",
            color=spec["colour"] if model == "Full" else config["palette"]["ink_secondary"],
        )
    edges = frames.select(deciles, model="Full").sort_values("decile")
    threshold = int(regime["threshold_fnu"].iloc[0])
    ax.set_xticks([*edges["decile"].tolist(), regime_x])
    ax.set_xticklabels(
        [str(int(decile)) for decile in edges["decile"]]
        + [
            text.fill(
                config["m7"]["regime_tick"], {"threshold": text.count(threshold, config)}, config
            )
        ]
    )
    separator = edges["decile"].max() + 0.5 + (config["m7"]["layout"]["regime_offset"] - 0.5) / 2
    ax.axvline(
        separator, color=config["palette"]["separator"], linewidth=config["lines_pt"]["minimum"]
    )
    ax.set_xlim(edges["decile"].min() - config["m7"]["layout"]["decile_left_pad"], regime_x + 0.6)
    ax.set_yscale("log")
    values = [*deciles["value"], *regime["interval_lower"], *regime["interval_upper"]]
    low, high = min(values) / LOG_PAD, max(values) * LOG_PAD
    shown_ticks = [tick for tick in LOG_TICKS if low <= tick <= high]
    ax.yaxis.set_major_locator(ticker.FixedLocator(shown_ticks))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter([text.tick(tick) for tick in shown_ticks]))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.set_ylim(low, high)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_ylabel(config["m7"]["decile_axis_y"])
    ax.set_xlabel(config["m7"]["decile_axis_x"])


def title_text(heat, strip, config: dict) -> str:
    learner = config["learners"]["primary"]
    learner_name = frames.display(config, "learners", learner)
    turbidity, oxygen = config["targets"]["order"]
    rows = frames.select(heat, target=turbidity, learner=learner, design="headline")
    full_skill = float(frames.one_row(rows, model="Full").value)
    chosen = frames.one_row(rows, model=config["m7"]["title_set"])
    strip_rows = frames.select(strip, learner=learner)
    full_gain = float(frames.one_row(strip_rows, model="Full").value)
    removals = frames.select(strip_rows, model=config["m7"]["removals"]).sort_values(
        ["value", "model"]
    )
    lowest = removals.iloc[0]
    values = {
        "set_t": config["m7"]["title_set_phrase"],
        "skill_set_t": text.number(chosen.value, "skill", config),
        "skill_full_t": text.number(full_skill, "skill", config),
        "gain_full": text.number(full_gain, "gain", config),
        "learner": learner_name,
        "target_d": frames.display(config, "targets", oxygen),
    }
    if lowest.value < full_gain:
        values |= {
            "block": config["m7"]["block_names"][lowest.model],
            "gain_block": text.number(lowest.value, "gain", config),
        }
        return text.fill(config["m7"]["titles"]["lowers"], values, config)
    return text.fill(config["m7"]["titles"]["none"], values, config)


def decile_sentence(deciles, regime, config: dict) -> str:
    full = frames.select(deciles, model="Full").set_index("decile")["value"]
    reference = frames.select(deciles, model="R").set_index("decile")["value"]
    lower = int((full < reference.loc[full.index]).sum())
    return text.fill(
        config["m7"]["decile_sentence"],
        {
            "k_deciles": str(lower),
            "n_deciles": str(len(full)),
            "threshold": text.count(int(regime["threshold_fnu"].iloc[0]), config),
            "error_full": text.number(
                frames.one_row(regime, model="Full").value, "log_error", config
            ),
            "error_r": text.number(frames.one_row(regime, model="R").value, "log_error", config),
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
        },
        config,
    )


def regime_level(config: dict) -> float:
    path = settings.REPO_ROOT / config["m7"]["regime_level_file"]
    return float(settings.pointer_value(path, config["m7"]["regime_level_pointer"]))


def legend_text(title, strip, deciles, regime, config: dict) -> str:
    level = float(
        frames.one_row(strip, learner=config["learners"]["primary"], model="Full").confidence_level
    )
    body = text.fill(
        config["m7"]["legend"],
        {
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
            "ci_level": str(frames.level_percent(level)),
            "threshold": text.count(int(regime["threshold_fnu"].iloc[0]), config),
            "rows_above": text.count(int(regime["rows"].iloc[0]), config),
            "groups_above": str(int(regime["groups_with_rows"].iloc[0])),
            "regime_level": str(frames.level_percent(regime_level(config))),
        },
        config,
    )
    return text.legend(title, [decile_sentence(deciles, regime, config), body], "m7", config)


def draw_callouts(ax_dec, deciles, regime, config: dict) -> None:
    spec = config["m7"]["callouts"]["regime"]
    regime_x = deciles["decile"].max() + config["m7"]["layout"]["regime_offset"]
    full = frames.one_row(regime, model="Full")
    reference = frames.one_row(regime, model="R")
    shown = text.fill(
        spec["text"],
        {
            "full": text.number(full.value, "log_error", config),
            "r": text.number(reference.value, "log_error", config),
        },
        config,
    )
    place = (regime_x + spec["offset"][0], reference.value * spec["offset"][1])
    panels.callout(ax_dec, (regime_x, reference.value), place, shown, config, ha="right")


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings_m7 = config["m7"]
    layout = settings_m7["layout"]
    check_floors_agree(tables)
    heat = heatmap_values(tables, config)
    strip = strip_values(tables, config)
    deciles = decile_values(tables, config)
    regime = regime_values(tables, config)
    title = title_text(heat, strip, config)
    fig = style.new_figure(config, settings_m7["width"], settings_m7["height_mm"])
    ax_heat = style.axes_top_mm(
        fig,
        layout["heat_left_mm"],
        layout["heat_top_mm"],
        layout["heat_width_mm"],
        layout["heat_height_mm"],
    )
    draw_heatmap(ax_heat, heat, config)
    draw_heat_headers(fig, ax_heat, config)
    draw_colour_bar(fig, config)
    ax_strip = style.axes_top_mm(
        fig,
        layout["strip_left_mm"],
        layout["lower_top_mm"],
        layout["strip_width_mm"],
        layout["lower_height_mm"],
    )
    draw_strip(ax_strip, strip, config)
    draw_strip_callout(ax_strip, strip, config)
    ax_strip.set_title(settings_m7["strip_title"], loc="left", pad=3)
    ax_dec = style.axes_top_mm(
        fig,
        layout["decile_left_mm"],
        layout["lower_top_mm"],
        layout["decile_width_mm"],
        layout["lower_height_mm"],
    )
    draw_deciles(ax_dec, deciles, regime, config)
    ax_dec.set_title(settings_m7["decile_title"], loc="left", pad=3)
    draw_callouts(ax_dec, deciles, regime, config)
    style.letter_at(fig, layout["letter_x_mm"], layout["letter_a_top_mm"], "a", config)
    style.letter_at(fig, layout["letter_x_mm"], layout["letter_lower_top_mm"], "b", config)
    style.letter_at(fig, layout["letter_c_x_mm"], layout["letter_lower_top_mm"], "c", config)
    source = pd.concat([heat, strip, deciles, regime], ignore_index=True)
    return output.FigureSpec(
        name=settings_m7["name"],
        figure=fig,
        width_key=settings_m7["width"],
        title=title,
        legend=legend_text(title, strip, deciles, regime, config),
        source=source,
        sources=SOURCES,
        status=text.figure_status("m7", config),
        series={"strip": ["Full"], "deciles": MODELS},
    )


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard), config)
