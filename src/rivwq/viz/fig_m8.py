from __future__ import annotations

import math

import pandas as pd

from rivwq.viz import frames, output, panels, style, text

SOURCES = ["e1", "e2"]
ROW_STEP = 1.0
CONTEXT_GAP = 0.8


def load(guard) -> dict:
    return {
        "e1": guard.csv("e1", "ext_e1_comparisons.csv"),
        "e1_groups": guard.csv("e1", "ext_e1_group_scores.csv"),
        "e2": guard.csv("e2", "ext_e2_comparisons.csv"),
        "e2_groups": guard.csv("e2", "ext_e2_group_scores.csv"),
    }


def groups_of(rows: pd.DataFrame) -> tuple[dict, set]:
    deltas = {row.cv_group: float(row.delta) for row in rows.itertuples()}
    if len(deltas) != len(rows):
        raise frames.FrameError("a river group appears twice in one comparison row")
    return deltas, {row.cv_group for row in rows.itertuples() if not bool(row.included)}


def e1_row(tables: dict, learner: str, model: str, form: str, y: float) -> panels.ForestRow:
    row = frames.one_row(
        tables["e1"], learner=learner, scheme="headline", comparison=f"{model}_vs_{form}"
    )
    frames.assert_gain_matches(row.mean_delta, row.gain, f"{model} vs {form}")
    groups, not_included = groups_of(
        frames.select(
            tables["e1_groups"], learner=learner, scheme="headline", model=model, reference=form
        )
    )
    return panels.ForestRow(
        y=y,
        set_name=model,
        learner=learner,
        mean_delta=float(row.mean_delta),
        gain=float(row.gain),
        lower=float(row.interval_lower),
        upper=float(row.interval_upper),
        groups=groups,
        not_included=not_included,
        key={
            "panel": "a",
            "target": "turbidity",
            "comparison": f"{model}_vs_{form}",
            "source_file": "e1/ext_e1_comparisons.csv; e1/ext_e1_group_scores.csv",
        },
    )


def e2_row(tables: dict, learner: str, target: str, comparison: str, y: float):
    row = frames.one_row(tables["e2"], learner=learner, target=target, comparison=comparison)
    frames.assert_gain_matches(row.mean_delta, row.gain, f"{comparison} {target}")
    model, reference = frames.comparison_parts(comparison)
    groups, not_included = groups_of(
        frames.select(
            tables["e2_groups"], learner=learner, target=target, model=model, reference=reference
        )
    )
    return panels.ForestRow(
        y=y,
        set_name=model,
        learner=learner,
        mean_delta=float(row.mean_delta),
        gain=float(row.gain),
        lower=float(row.interval_lower),
        upper=float(row.interval_upper),
        groups=groups,
        not_included=not_included,
        key={
            "panel": "b",
            "target": target,
            "comparison": comparison,
            "source_file": "e2/ext_e2_comparisons.csv; e2/ext_e2_group_scores.csv",
        },
    )


def comparison_label(config: dict, comparison: str) -> str:
    model, reference = frames.comparison_parts(comparison)
    return f"{frames.display(config, 'sets', model)} / {frames.display(config, 'sets', reference)}"


def panel_a_rows(tables: dict, config: dict) -> tuple[list, list, float]:
    learner = config["learners"]["primary"]
    forms = config["m8"]["forms"]
    rows = []
    labels = []
    for index, form in enumerate(forms):
        rows.append(e1_row(tables, learner, "Full", form, -index * ROW_STEP))
        labels.append(comparison_label(config, f"Full_vs_{form}"))
    gap_y = -len(forms) * ROW_STEP - CONTEXT_GAP + 1
    for index, form in enumerate(forms):
        y = gap_y - CONTEXT_GAP - index * ROW_STEP
        rows.append(e1_row(tables, learner, "R", form, y))
        labels.append(comparison_label(config, f"R_vs_{form}"))
    return rows, labels, gap_y


def panel_b_rows(tables: dict, config: dict) -> tuple[list, list]:
    learner = config["learners"]["primary"]
    rows = []
    labels = []
    y = 0.0
    for target in config["targets"]["order"]:
        for comparison in config["m8"]["e2_comparisons"]:
            rows.append(e2_row(tables, learner, target, comparison, y))
            target_name = frames.display(config, "targets", target)
            labels.append(f"{target_name}: {comparison_label(config, comparison)}")
            y -= ROW_STEP
    return rows, labels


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


def messages(tables: dict, config: dict) -> list[str]:
    primary = config["learners"]["primary"]
    second = config["learners"]["second"]
    templates = config["m8"]["messages"]
    best = strongest_form(tables, primary, config)
    lines = [
        text.fill(
            templates["strongest"],
            {
                "form": frames.display(config, "sets", best.reference),
                "ratio": text.number(math.exp(best.mean_delta), "ratio", config),
                "gain": text.number(best.gain, "gain", config),
                "learner": frames.display(config, "learners", primary),
            },
            config,
        )
    ]
    other = strongest_form(tables, second, config)
    differs_in_form = other.reference != best.reference
    differs_in_sign = (other.mean_delta < 0) != (best.mean_delta < 0)
    if differs_in_form or differs_in_sign:
        lines.append(
            text.fill(
                templates["other_learner"],
                {
                    "learner": frames.display(config, "learners", second),
                    "form": frames.display(config, "sets", other.reference),
                    "ratio": text.number(math.exp(other.mean_delta), "ratio", config),
                },
                config,
            )
        )
    turbidity, oxygen = config["targets"]["order"]

    def gain(target: str, comparison: str) -> str:
        row = frames.one_row(tables["e2"], learner=primary, target=target, comparison=comparison)
        return text.number(row.gain, "gain", config)

    lines.append(
        text.fill(
            templates["descriptors"],
            {
                "gain_rd_t": gain(turbidity, "R_D_vs_R"),
                "gain_rd_d": gain(oxygen, "R_D_vs_R"),
                "gain_f_t": gain(turbidity, "Full_vs_R_D"),
                "gain_f_d": gain(oxygen, "Full_vs_R_D"),
                "learner": frames.display(config, "learners", primary),
            },
            config,
        )
    )
    return lines


def caption_text(message_lines, tables: dict, rows_b: list, config: dict) -> str:
    primary = config["learners"]["primary"]
    turbidity, oxygen = config["targets"]["order"]
    levels = set(tables["e1"]["confidence_level"]) | set(tables["e2"]["confidence_level"])
    if len(levels) != 1:
        raise frames.FrameError("the interval level differs between rows")
    count = {
        target: len(
            {group for row in rows_b if row.key["target"] == target for group in row.groups}
        )
        for target in (turbidity, oxygen)
    }
    body = text.fill(
        config["m8"]["caption"],
        {
            "learner": frames.display(config, "learners", primary),
            "n_groups_t": str(count[turbidity]),
            "n_groups_d": str(count[oxygen]),
            "ci_level": str(frames.level_percent(levels.pop())),
        },
        config,
    )
    return text.caption([*message_lines, body], SOURCES, config)


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings = config["m8"]
    message_lines = messages(tables, config)
    rows_a, labels_a, gap_y = panel_a_rows(tables, config)
    rows_b, labels_b = panel_b_rows(tables, config)
    fig = style.new_figure(config, settings["width"], settings["height_mm"])
    limits = panels.ratio_limits(
        [value for row in [*rows_a, *rows_b] for value in panels.row_values(row)]
    )
    ax_a = style.axes_mm(fig, 72, 56, 82, 62)
    records = panels.draw_forest(ax_a, rows_a, config, height=0.7)
    panels.set_ratio_axis(ax_a, limits, config, "")
    ax_a.set_xticklabels([])
    ax_a.set_ylim(min(row.y for row in rows_a) - 0.6, 0.6)
    ax_a.axhline(gap_y + 0.4, color=config["palette"]["grid"], linewidth=0.8)
    panels.row_labels(
        ax_a,
        [row.y for row in rows_a] + [gap_y - 0.2],
        labels_a + [settings["context_label"]],
        config,
    )
    ax_a.set_title("turbidity, classic satellite forms", loc="left", pad=4)
    ax_b = style.axes_mm(fig, 72, 14, 82, 28)
    records += panels.draw_forest(ax_b, rows_b, config, height=0.7)
    panels.set_ratio_axis(ax_b, limits, config, "MSE ratio, first set / second set")
    ax_b.set_ylim(min(row.y for row in rows_b) - 0.6, 0.6)
    panels.row_labels(ax_b, [row.y for row in rows_b], labels_b, config)
    ax_b.set_title("R plus site descriptors", loc="left", pad=4)
    style.panel_letter(fig, ax_a, "a", config)
    style.panel_letter(fig, ax_b, "b", config)
    panels.takeaway(fig, message_lines, config)
    plotted = {group for row in [*rows_a, *rows_b] for group in row.groups}
    return output.FigureSpec(
        name=settings["name"],
        figure=fig,
        width_key=settings["width"],
        messages=message_lines,
        caption=caption_text(message_lines, tables, rows_b, config),
        source=pd.DataFrame(records),
        sources=SOURCES,
        input_groups=input_groups(tables, config),
        plotted_groups=plotted,
        series={
            "a": sorted({row.set_name for row in rows_a}),
            "b": sorted({row.set_name for row in rows_b}),
        },
    )


def input_groups(tables: dict, config: dict) -> set:
    learner = config["learners"]["primary"]
    forms = config["m8"]["forms"]
    found = set(
        frames.select(
            tables["e1_groups"],
            learner=learner,
            scheme="headline",
            model=["Full", "R"],
            reference=forms,
        )["cv_group"]
    )
    found |= set(frames.select(tables["e2_groups"], learner=learner)["cv_group"])
    return found


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard), config)
