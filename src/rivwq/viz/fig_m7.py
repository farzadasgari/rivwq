from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle

from rivwq.viz import frames, output, panels, settings, style, text

SOURCES = ["headline", "oot_scoring", "sensitivity"]
DESIGNS = ["headline", "out_of_time"]
WHITE_TEXT_BELOW_LSTAR = 55
FLOOR_TOLERANCE = 1e-12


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


def check_floors_agree(tables: dict, config: dict) -> None:
    floors = tables["oot_floors"]
    for row in floors.itertuples():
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


def heatmap_values(tables: dict, config: dict) -> pd.DataFrame:
    learner = config["learners"]["primary"]
    records = []
    for target in config["targets"]["order"]:
        for model in config["m7"]["heatmap_sets"]:
            row = frames.one_row(
                tables["skill"], target=target, learner=learner, model=model, reference="R"
            )
            records.append(
                heat_record(
                    target,
                    learner,
                    "headline",
                    model,
                    row.macro_skill,
                    "headline/skill_summary.csv",
                )
            )
            oot_row, source = oot_skill_row(tables, config, target, learner, model)
            records.append(
                heat_record(target, learner, "out_of_time", model, oot_row.macro_skill, source)
            )
    return pd.DataFrame(records)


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


def strip_values(tables: dict, config: dict) -> pd.DataFrame:
    learner = config["learners"]["primary"]
    target = config["m7"]["strip_target"]
    full = frames.one_row(
        tables["comparisons"], target=target, learner=learner, comparison="Full_vs_R"
    )
    frames.assert_gain_matches(full.mean_delta, full.gain, "strip Full")
    records = [strip_record(target, learner, "Full", full, "headline/comparisons.csv")]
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


def decile_values(tables: dict, config: dict) -> pd.DataFrame:
    learner = config["learners"]["primary"]
    rows = frames.select(tables["deciles"], target="turbidity", learner=learner).sort_values(
        "decile"
    )
    if list(rows["interval"].unique()) != ["none"]:
        raise frames.FrameError("decile rows carry an interval; the panel draws none")
    records = []
    for row in rows.itertuples():
        for model in ("Full", "R"):
            for metric in ("log_error", "bias"):
                records.append(
                    {
                        "panel": "c",
                        "target": "turbidity",
                        "learner": learner,
                        "design": "headline",
                        "model": model,
                        "metric": metric,
                        "value": float(getattr(row, f"{metric}_{model}")),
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
    records = []
    for model in ("Full", "R"):
        for metric in ("log_error", "bias"):
            records.append(
                {
                    "panel": "c",
                    "target": "turbidity",
                    "learner": learner,
                    "design": "headline",
                    "model": model,
                    "metric": metric,
                    "value": float(getattr(row, f"{metric}_{model}")),
                    "interval_lower": float(getattr(row, f"{metric}_{model}_interval_lower")),
                    "interval_upper": float(getattr(row, f"{metric}_{model}_interval_upper")),
                    "decile": "regime",
                    "threshold_fnu": int(row.threshold_fnu),
                    "rows": int(row.rows),
                    "groups_with_rows": int(row.groups_with_rows),
                    "source_file": "sensitivity/regimes.csv",
                }
            )
    return pd.DataFrame(records)


def skill_colours(config: dict):
    skill = config["palette"]["skill"]
    colours = LinearSegmentedColormap.from_list(
        "skill", [skill["low"], skill["mid"], skill["high"]]
    )
    norm = Normalize(vmin=skill["clip_low"], vmax=skill["clip_high"])
    return colours, norm


def clipped(value: float, config: dict) -> float:
    skill = config["palette"]["skill"]
    return float(np.clip(value, skill["clip_low"], skill["clip_high"]))


def cell_text_colour(rgba, config: dict) -> str:
    hex_colour = "#{:02x}{:02x}{:02x}".format(*(int(round(channel * 255)) for channel in rgba[:3]))
    if style.lightness(hex_colour) < WHITE_TEXT_BELOW_LSTAR:
        return config["palette"]["surface"]
    return config["palette"]["ink"]


def column_keys(config: dict) -> list[tuple[str, str]]:
    return [(target, design) for target in config["targets"]["order"] for design in DESIGNS]


def draw_heatmap(ax, heat: pd.DataFrame, config: dict) -> None:
    colours, norm = skill_colours(config)
    sets = config["m7"]["heatmap_sets"]
    columns = column_keys(config)
    for column_index, (target, design) in enumerate(columns):
        for row_index, model in enumerate(sets):
            value = frames.one_row(heat, target=target, design=design, model=model).value
            rgba = colours(norm(clipped(value, config)))
            ax.add_patch(
                Rectangle(
                    (column_index, row_index), 1, 1, facecolor=rgba, edgecolor="white", linewidth=1
                )
            )
            ax.text(
                column_index + 0.5,
                row_index + 0.5,
                text.number(value, "skill", config),
                ha="center",
                va="center",
                fontsize=config["type"]["sizes_pt"]["cell_text"],
                color=cell_text_colour(rgba, config),
            )
    ax.set_xlim(0, len(columns))
    ax.set_ylim(len(sets), 0)
    ax.set_yticks([index + 0.5 for index in range(len(sets))])
    ax.set_yticklabels([frames.display(config, "sets", model) for model in sets])
    ax.set_xticks([index + 0.5 for index in range(len(columns))])
    ax.set_xticklabels([config["m7"]["design_labels"][design] for _, design in columns])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for index, target in enumerate(config["targets"]["order"]):
        ax.text(
            2 * index + 1,
            -1.45,
            frames.display(config, "targets", target),
            ha="center",
            va="bottom",
            fontsize=config["type"]["sizes_pt"]["title"],
            fontweight="bold",
        )


def draw_strip(ax, strip: pd.DataFrame, config: dict) -> None:
    learner = config["learners"]["primary"]
    labels = []
    for index, row in enumerate(strip.itertuples()):
        ax.plot(
            [row.interval_lower, row.interval_upper],
            [index, index],
            color=style.set_spec(config, "Full")["colour"],
            linewidth=config["lines_pt"]["interval"],
        )
        ax.plot(row.value, index, **style.marker_style(config, "Full", learner, "summary"))
        labels.append(
            "Full"
            if row.model == "Full"
            else "Full " + frames.display(config, "ablations", row.model)
        )
    ax.set_ylim(len(strip) - 0.5, -0.5)
    panels.row_labels(ax, list(range(len(strip))), labels, config)
    ax.axvline(
        0, color=config["palette"]["reference_line"], linewidth=config["lines_pt"]["reference"]
    )
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("gain over R, dissolved oxygen (relative MSE reduction)")


def edge_text(value: float, config: dict) -> str:
    if value >= 100:
        return text.count(round(value), config)
    return f"{value:.2g}"


def draw_deciles(ax_error, ax_bias, deciles: pd.DataFrame, regime: pd.DataFrame, config: dict):
    learner = config["learners"]["primary"]
    regime_x = deciles["decile"].max() + 1.5
    for model in ("R", "Full"):
        spec = style.set_spec(config, model)
        for ax, metric in ((ax_error, "log_error"), (ax_bias, "bias")):
            rows = frames.select(deciles, model=model, metric=metric).sort_values("decile")
            ax.plot(
                rows["decile"],
                rows["value"],
                color=spec["colour"],
                linestyle=style.line_style(config, model),
                linewidth=config["lines_pt"]["data"],
            )
            ax.plot(
                rows["decile"],
                rows["value"],
                **style.marker_style(config, model, learner, "group_point"),
            )
            point = frames.one_row(regime, model=model, metric=metric)
            ax.plot(
                [regime_x, regime_x],
                [point.interval_lower, point.interval_upper],
                color=spec["colour"],
                linewidth=config["lines_pt"]["interval"],
            )
            ax.plot(regime_x, point.value, **style.marker_style(config, model, learner, "summary"))
            ax.text(
                regime_x + 0.25,
                point.value,
                frames.display(config, "sets", model),
                va="center",
                fontsize=config["type"]["sizes_pt"]["direct_label"],
                color=spec["colour"] if model == "Full" else config["palette"]["ink_secondary"],
            )
    ax_bias.axhline(
        0, color=config["palette"]["reference_line"], linewidth=config["lines_pt"]["reference"]
    )
    edges = frames.select(deciles, model="Full", metric="log_error").sort_values("decile")
    labels = [
        f"{edge_text(row.edge_lower_fnu, config)}-{edge_text(row.edge_upper_fnu, config)}"
        for row in edges.itertuples()
    ]
    threshold = int(regime["threshold_fnu"].iloc[0])
    positions = [*edges["decile"].tolist(), regime_x]
    for ax in (ax_error, ax_bias):
        ax.set_xticks(positions)
        ax.set_xlim(0.4, regime_x + 1.2)
        ax.axvline(edges["decile"].max() + 0.75, color=config["palette"]["grid"], linewidth=0.8)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    ax_error.set_xticklabels([])
    ax_bias.set_xticklabels(
        [*labels, f">= {text.count(threshold, config)}"], rotation=45, ha="right"
    )
    ax_error.set_ylabel("MSE, log10 scale")
    ax_bias.set_ylabel("bias, log10 scale")
    ax_bias.set_xlabel("turbidity decile of the observed value (FNU)")


def messages(heat, strip, deciles, regime, config: dict) -> list[str]:
    learner = config["learners"]["primary"]
    learner_name = frames.display(config, "learners", learner)
    templates = config["m7"]["messages"]
    turbidity, oxygen = config["targets"]["order"]
    best = {}
    for target in (turbidity, oxygen):
        rows = frames.select(heat, target=target, design="headline").sort_values(
            ["value", "model"], ascending=[False, True]
        )
        best[target] = rows.iloc[0]
    first = text.fill(
        templates["heatmap"],
        {
            "set_t": frames.display(config, "sets", best[turbidity].model),
            "skill_t": text.number(best[turbidity].value, "skill", config),
            "set_d": frames.display(config, "sets", best[oxygen].model),
            "skill_d": text.number(best[oxygen].value, "skill", config),
            "learner": learner_name,
        },
        config,
    )
    full_gain = float(frames.one_row(strip, model="Full").value)
    removals = frames.select(strip, model=config["m7"]["removals"]).sort_values(["value", "model"])
    lowest = removals.iloc[0]
    values = {"gain_full": text.number(full_gain, "gain", config), "learner": learner_name}
    if lowest.value < full_gain:
        values |= {
            "block": config["m7"]["block_names"][lowest.model],
            "gain_block": text.number(lowest.value, "gain", config),
        }
        second = text.fill(templates["strip_lowers"], values, config)
    else:
        second = text.fill(templates["strip_none"], values, config)
    error = frames.select(deciles, metric="log_error")
    full = error[error.model == "Full"].set_index("decile")["value"]
    reference = error[error.model == "R"].set_index("decile")["value"]
    lower = int((full < reference.loc[full.index]).sum())
    threshold = int(regime["threshold_fnu"].iloc[0])
    third = text.fill(
        templates["deciles"],
        {
            "k_deciles": str(lower),
            "n_deciles": str(len(full)),
            "threshold": text.count(threshold, config),
            "error_full": text.number(
                frames.one_row(regime, model="Full", metric="log_error").value, "log_error", config
            ),
            "error_r": text.number(
                frames.one_row(regime, model="R", metric="log_error").value, "log_error", config
            ),
            "learner": learner_name,
        },
        config,
    )
    return [first, second, third]


def regime_level(config: dict) -> float:
    path = settings.REPO_ROOT / config["m7"]["regime_level_file"]
    return float(settings.pointer_value(path, config["m7"]["regime_level_pointer"]))


def caption_text(message_lines, strip, regime, config: dict) -> str:
    level = float(frames.one_row(strip, model="Full").confidence_level)
    body = text.fill(
        config["m7"]["caption"],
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
    return text.caption([*message_lines, body], SOURCES, config)


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings = config["m7"]
    check_floors_agree(tables, config)
    heat = heatmap_values(tables, config)
    strip = strip_values(tables, config)
    deciles = decile_values(tables, config)
    regime = regime_values(tables, config)
    message_lines = messages(heat, strip, deciles, regime, config)
    fig = style.new_figure(config, settings["width"], settings["height_mm"])
    ax_heat = style.axes_mm(fig, 62, 138, 100, 44)
    draw_heatmap(ax_heat, heat, config)
    ax_strip = style.axes_mm(fig, 62, 92, 100, 32)
    draw_strip(ax_strip, strip, config)
    ax_error = style.axes_mm(fig, 22, 50, 140, 24)
    ax_bias = style.axes_mm(fig, 22, 24, 140, 22)
    draw_deciles(ax_error, ax_bias, deciles, regime, config)
    for ax, letter in ((ax_heat, "a"), (ax_strip, "b"), (ax_error, "c")):
        style.panel_letter(fig, ax, letter, config)
    panels.takeaway(fig, message_lines, config)
    source = pd.concat([heat, strip, deciles, regime], ignore_index=True)
    return output.FigureSpec(
        name=settings["name"],
        figure=fig,
        width_key=settings["width"],
        messages=message_lines,
        caption=caption_text(message_lines, strip, regime, config),
        source=source,
        sources=SOURCES,
        series={"strip": ["Full"], "deciles": ["Full", "R"]},
    )


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard), config)
