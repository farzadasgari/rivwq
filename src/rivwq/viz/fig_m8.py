from __future__ import annotations

import math

import pandas as pd
from matplotlib.patches import Rectangle

from rivwq.viz import colour, frames, output, panels, style, text

SOURCES = ["e1", "e2", "headline"]
DESCRIPTORS = "R_D"
STRIP_PANEL = "a"
MATRIX_PANEL = "b"


def load(guard) -> dict:
    return {
        "e1": guard.csv("e1", "ext_e1_comparisons.csv"),
        "e1_groups": guard.csv("e1", "ext_e1_group_scores.csv"),
        "e2": guard.csv("e2", "ext_e2_comparisons.csv"),
        "e2_groups": guard.csv("e2", "ext_e2_group_scores.csv"),
        "folds": guard.csv("headline", "fold_scores.csv"),
    }


def group_order(tables: dict, config: dict, target: str) -> list[str]:
    folds = frames.select(
        tables["folds"],
        model="Full",
        reference="R",
        target=target,
        learner=config["learners"]["primary"],
    )
    names = folds["cv_group"].map(lambda group: frames.display(config, "groups", group).lower())
    return list(folds.assign(name=names).sort_values(["delta", "name"])["cv_group"])


def column_keys(config: dict) -> list[tuple[str, str]]:
    turbidity, oxygen = config["targets"]["order"]
    return [
        *[(turbidity, form) for form in config["m8"]["forms"]],
        (turbidity, DESCRIPTORS),
        (oxygen, DESCRIPTORS),
    ]


def group_scores(tables: dict, target: str, reference: str, learner: str) -> pd.DataFrame:
    if reference == DESCRIPTORS:
        return frames.select(
            tables["e2_groups"], learner=learner, target=target, model="Full", reference=reference
        )
    return frames.select(
        tables["e1_groups"], learner=learner, scheme="headline", model="Full", reference=reference
    )


def comparison_row(tables: dict, target: str, reference: str, learner: str) -> pd.Series:
    if reference == DESCRIPTORS:
        row = frames.one_row(
            tables["e2"], learner=learner, target=target, comparison=f"Full_vs_{reference}"
        )
    else:
        row = frames.one_row(
            tables["e1"], learner=learner, scheme="headline", comparison=f"Full_vs_{reference}"
        )
    frames.assert_gain_matches(row.mean_delta, row.gain, f"Full vs {reference} {target}")
    return row


def matrix_values(tables: dict, config: dict) -> pd.DataFrame:
    learner = config["learners"]["primary"]
    records = []
    for target, reference in column_keys(config):
        order = group_order(tables, config, target)
        scores = group_scores(tables, target, reference, learner).set_index("cv_group")
        missing = sorted(set(order) - set(scores.index))
        extra = sorted(set(scores.index) - set(order))
        if missing or extra or scores.index.duplicated().any():
            raise frames.FrameError(
                f"{target} {reference}: groups differ from the headline groups: {missing} {extra}"
            )
        for position, group in enumerate(order):
            delta = float(scores.loc[group, "delta"])
            records.append(
                {
                    "panel": MATRIX_PANEL,
                    "target": target,
                    "reference": reference,
                    "learner": learner,
                    "cv_group": group,
                    "row": position,
                    "delta": delta,
                    "ratio": math.exp(delta),
                    "included": bool(scores.loc[group, "included"]),
                    "source_file": "e2/ext_e2_group_scores.csv"
                    if reference == DESCRIPTORS
                    else "e1/ext_e1_group_scores.csv",
                }
            )
    return pd.DataFrame(records)


def gain_values(tables: dict, config: dict) -> pd.DataFrame:
    records = []
    for target, reference in column_keys(config):
        for learner in config["learners"]["order"]:
            row = comparison_row(tables, target, reference, learner)
            lower, upper = frames.gain_interval(row.interval_lower, row.interval_upper)
            records.append(
                {
                    "panel": STRIP_PANEL,
                    "target": target,
                    "reference": reference,
                    "learner": learner,
                    "gain": float(row.gain),
                    "mean_delta": float(row.mean_delta),
                    "gain_lower": lower,
                    "gain_upper": upper,
                    "confidence_level": float(row.confidence_level),
                    "source_file": "e2/ext_e2_comparisons.csv"
                    if reference == DESCRIPTORS
                    else "e1/ext_e1_comparisons.csv",
                }
            )
    return pd.DataFrame(records)


def column_positions(config: dict) -> list[tuple[float, float]]:
    layout = config["m8"]["layout"]
    positions = []
    x = layout["turbidity_left_mm"]
    for width in layout["turbidity_column_mm"]:
        positions.append((x, width))
        x += width
    positions.append((layout["oxygen_left_mm"], layout["oxygen_column_mm"]))
    return positions


def shown_ratio(ratio: float, config: dict) -> float:
    return float(text.number(ratio, "ratio", config).replace(text.MINUS, "-"))


def cell_style(ratio: float, config: dict) -> tuple:
    spec = config["classed_ratio"]
    index = int(colour.class_index([shown_ratio(ratio, config)], spec["edges"])[0])
    fill = colour.classed_colours(config)[index]
    white = index in spec["white_text_classes"]
    ink = config["palette"]["surface"] if white else config["palette"]["ink"]
    return fill, ink


def draw_matrix(ax, matrix: pd.DataFrame, config: dict) -> list:
    layout = config["m8"]["layout"]
    row_mm = layout["row_mm"]
    pairs = []
    for (target, reference), (left, width) in zip(
        column_keys(config), column_positions(config), strict=True
    ):
        cells = matrix[(matrix["target"] == target) & (matrix["reference"] == reference)]
        for cell in cells.itertuples():
            fill, ink = cell_style(cell.ratio, config)
            top = cell.row * row_mm
            ax.add_patch(
                Rectangle(
                    (left, top),
                    width,
                    row_mm,
                    facecolor=fill,
                    edgecolor=config["palette"]["surface"],
                    linewidth=config["lines_pt"]["minimum"],
                )
            )
            ax.text(
                left + width / 2,
                top + row_mm / 2,
                text.number(cell.ratio, "ratio", config),
                ha="center",
                va="center",
                color=ink,
            )
            pairs.append((colour.hex_to_rgb(ink), fill))
    for target, right in zip(config["targets"]["order"], layout["label_right_mm"], strict=True):
        rows = matrix[(matrix["target"] == target)].drop_duplicates("cv_group").sort_values("row")
        for row in rows.itertuples():
            ax.text(
                right,
                row.row * row_mm + row_mm / 2,
                frames.display(config, "groups", row.cv_group),
                ha="right",
                va="center",
                color=config["palette"]["ink"],
            )
    return pairs


def draw_headers(ax, config: dict) -> None:
    layout = config["m8"]["layout"]
    for (_, reference), (left, width) in zip(
        column_keys(config), column_positions(config), strict=True
    ):
        ax.text(
            left + width / 2,
            -layout["header_gap_mm"],
            config["m8"]["column_names"][reference],
            ha="center",
            va="bottom",
            linespacing=1.05,
            color=config["palette"]["ink"],
        )


def strip_boxes(config: dict) -> dict:
    layout = config["m8"]["layout"]
    positions = column_positions(config)
    turbidity, oxygen = config["targets"]["order"]
    first, last = positions[0], positions[-2]
    return {
        turbidity: (first[0], last[0] + last[1] - first[0]),
        oxygen: positions[-1],
        "top": layout["strip_top_mm"],
        "height": layout["strip_height_mm"],
    }


def gain_axes(fig, config: dict) -> dict:
    boxes = strip_boxes(config)
    found = {}
    for target in config["targets"]["order"]:
        left, width = boxes[target]
        ax = style.axes_top_mm(fig, left, boxes["top"], width, boxes["height"])
        ax.set_xlim(left, left + width)
        found[target] = ax
    return found


def draw_gains(axes: dict, gains: pd.DataFrame, config: dict) -> None:
    layout = config["m8"]["layout"]
    offset = layout["learner_offset_mm"]
    for (target, reference), (left, width) in zip(
        column_keys(config), column_positions(config), strict=True
    ):
        ax = axes[target]
        centre = left + width / 2
        rows = gains[(gains["target"] == target) & (gains["reference"] == reference)]
        for index, learner in enumerate(config["learners"]["order"]):
            row = frames.one_row(rows, learner=learner)
            x = centre + offset * (2 * index - 1)
            ax.plot(
                [x, x],
                [row.gain_lower, row.gain_upper],
                color=style.set_spec(config, "Full")["colour"],
                linewidth=config["lines_pt"]["interval"],
                solid_capstyle="butt",
                zorder=2,
            )
            ax.plot(x, row.gain, zorder=3, **style.marker_style(config, "Full", learner, "summary"))
    for target, ax in axes.items():
        ax.axhline(
            0, color=config["palette"]["reference_line"], linewidth=config["lines_pt"]["reference"]
        )
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_ylim(*layout["gain_ylim"])
        panels.plain_ticks(ax, "y", layout["gain_yticks"])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        title = style.capitalised(frames.display(config, "targets", target))
        ax.set_title(title, loc=layout["strip_title_loc"][target], pad=layout["strip_title_pad_pt"])


def gain_label(fig, config: dict) -> None:
    layout = config["m8"]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    boxes = strip_boxes(config)
    fig.text(
        layout["gain_label_right_mm"] / width_mm,
        1 - (boxes["top"] + boxes["height"] / 2) / height_mm,
        config["m8"]["axis_gain"],
        ha="right",
        va="center",
        linespacing=1.1,
    )


def strongest_form(tables: dict, learner: str, config: dict) -> pd.Series:
    rows = frames.select(
        tables["e1"],
        learner=learner,
        scheme="headline",
        comparison=[f"Full_vs_{form}" for form in config["m8"]["forms"]],
    )
    if len(rows) != len(config["m8"]["forms"]):
        raise frames.FrameError("not every classic form has a Full comparison row")
    return rows.sort_values(["mean_delta", "comparison"], ascending=[False, True]).iloc[0]


def form_name(config: dict, form: str) -> str:
    return config["m8"]["form_names"][form]


def title_text(tables: dict, matrix: pd.DataFrame, gains: pd.DataFrame, config: dict) -> str:
    primary = config["learners"]["primary"]
    turbidity, oxygen = config["targets"]["order"]
    forms = matrix[(matrix["target"] == turbidity) & (matrix["reference"] != DESCRIPTORS)]
    wins = forms.groupby("reference")["delta"].apply(lambda values: int((values < 0).sum()))
    form_gains = gains[(gains["learner"] == primary) & (gains["reference"] != DESCRIPTORS)]
    descriptor_rows = {
        target: frames.one_row(tables["e2"], learner=primary, target=target, comparison="R_D_vs_R")
        for target in (turbidity, oxygen)
    }
    full_rows = {
        target: frames.one_row(
            tables["e2"], learner=primary, target=target, comparison="Full_vs_R_D"
        )
        for target in (turbidity, oxygen)
    }
    better = all(row.mean_delta < 0 for row in full_rows.values())
    descriptors_worse = all(row.mean_delta > 0 for row in descriptor_rows.values())
    values = {
        "k_min": str(int(wins.min())),
        "n_t": str(forms["cv_group"].nunique()),
        "gain_low": text.number(form_gains["gain"].min(), "gain", config),
        "gain_high": text.number(form_gains["gain"].max(), "gain", config),
        "learner": frames.display(config, "learners", primary),
        "descriptor_clause": config["m8"]["descriptor_clauses"][
            "worse" if descriptors_worse else "mixed"
        ],
        "full_clause": config["m8"]["full_clauses"]["better" if better else "mixed"],
    }
    return text.fill(config["m8"]["title"], values, config)


def strongest_sentences(tables: dict, config: dict) -> list[str]:
    best = strongest_form(tables, config["learners"]["primary"], config)
    lines = [
        text.fill(
            config["m8"]["strongest"],
            {
                "form": form_name(config, best.reference),
                "gain": text.number(best.gain, "gain", config),
            },
            config,
        )
    ]
    second = config["learners"]["second"]
    other = strongest_form(tables, second, config)
    if other.reference != best.reference or (other.mean_delta < 0) != (best.mean_delta < 0):
        lines.append(
            text.fill(
                config["m8"]["other_learner"],
                {
                    "learner": style.capitalised(frames.display(config, "learners", second)),
                    "form": form_name(config, other.reference),
                    "gain": text.number(other.gain, "gain", config),
                },
                config,
            )
        )
    return lines


def legend_text(
    title: str, tables: dict, gains: pd.DataFrame, matrix: pd.DataFrame, config: dict
) -> str:
    levels = set(gains["confidence_level"])
    if len(levels) != 1:
        raise frames.FrameError("the interval level differs between rows")
    turbidity, oxygen = config["targets"]["order"]
    body = text.fill(
        config["m8"]["legend"],
        {
            "n_groups_t": str(matrix[matrix["target"] == turbidity]["cv_group"].nunique()),
            "n_groups_d": str(matrix[matrix["target"] == oxygen]["cv_group"].nunique()),
            "ci_level": str(frames.level_percent(levels.pop())),
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
            "edges": panels.classed_edges_text(config),
        },
        config,
    )
    return text.legend(title, [*strongest_sentences(tables, config), body], "m8", config)


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings_m8 = config["m8"]
    layout = settings_m8["layout"]
    matrix = matrix_values(tables, config)
    gains = gain_values(tables, config)
    title = title_text(tables, matrix, gains, config)
    rows = max(matrix.groupby("target")["cv_group"].nunique())
    matrix_height = rows * layout["row_mm"]
    bar_top = layout["matrix_top_mm"] + matrix_height + layout["bar_gap_mm"]
    height = bar_top + config["classed_ratio"]["bar_height_mm"] + layout["bar_label_mm"]
    fig = style.new_figure(config, settings_m8["width"], height)
    width_mm, _ = style.figure_mm(fig)
    axes = gain_axes(fig, config)
    draw_gains(axes, gains, config)
    gain_label(fig, config)
    ax = style.axes_top_mm(fig, 0, layout["matrix_top_mm"], width_mm, matrix_height)
    ax.set_xlim(0, width_mm)
    ax.set_ylim(matrix_height, 0)
    ax.set_axis_off()
    pairs = draw_matrix(ax, matrix, config)
    draw_headers(ax, config)
    bar_left, bar_width = layout["bar_mm"]
    panels.classed_bar(
        fig,
        [bar_left, bar_top, bar_width, config["classed_ratio"]["bar_height_mm"]],
        settings_m8["axis_ratio"],
        config,
    )
    panels.learner_key(fig, layout["learner_key_x_mm"], layout["learner_key_top_mm"], config)
    style.letter_at(fig, layout["letter_x_mm"], layout["letter_a_top_mm"], "a", config)
    style.letter_at(fig, layout["letter_x_mm"], layout["letter_b_top_mm"], "b", config)
    plotted = set(matrix["cv_group"])
    return output.FigureSpec(
        name=settings_m8["name"],
        figure=fig,
        width_key=settings_m8["width"],
        title=title,
        legend=legend_text(title, tables, gains, matrix, config),
        source=pd.concat([matrix, gains], ignore_index=True),
        sources=SOURCES,
        status=text.figure_status("m8", config),
        input_groups=input_groups(tables, config),
        plotted_groups=plotted,
        series={"gains": ["Full"]},
        notes={
            "strongest_form": strongest_form(
                tables, config["learners"]["primary"], config
            ).reference
        },
        contrasts=pairs,
    )


def input_groups(tables: dict, config: dict) -> set:
    learner = config["learners"]["primary"]
    found = set(
        frames.select(
            tables["e1_groups"],
            learner=learner,
            scheme="headline",
            model="Full",
            reference=config["m8"]["forms"],
        )["cv_group"]
    )
    found |= set(
        frames.select(tables["e2_groups"], learner=learner, model="Full", reference=DESCRIPTORS)[
            "cv_group"
        ]
    )
    return found


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard), config)
