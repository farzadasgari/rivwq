from __future__ import annotations

import math
import textwrap

import pandas as pd

from rivwq.viz import frames, output, panels, style, text

SOURCES = ["headline", "ladder", "oot_scoring"]
IN_SAMPLE = ["headline", "rung", "leave_year_out", "random_5_fold"]
SCENARIOS = ["a_all_labelled", "b_approved_only", "c_without_four_sites"]
OOT_STATISTIC = "mean_of_included_group_deltas"
LEARNER_OFFSET = 0.2
SUBROW_HEIGHT = 0.35
GAP = 0.9
COMPARISON = "Full_vs_R"
LABEL_CHARACTERS = 40


def load(guard) -> dict:
    return {
        "comparisons": guard.csv("headline", "comparisons.csv"),
        "fold_scores": guard.csv("headline", "fold_scores.csv"),
        "ladder_skill": guard.csv("ladder", "skill_summary.csv"),
        "ladder_groups": guard.csv("ladder", "group_scores.csv"),
        "ladder_spread": guard.csv("ladder", "split_seed_spread.csv"),
        "oot_results": guard.csv("oot_scoring", "results.csv"),
        "oot_groups": guard.csv("oot_scoring", "group_scores.csv"),
    }


def group_deltas(rows: pd.DataFrame) -> tuple[dict, set]:
    deltas = {row.cv_group: float(row.delta) for row in rows.itertuples()}
    not_included = {row.cv_group for row in rows.itertuples() if not bool(row.included)}
    if len(deltas) != len(rows):
        raise frames.FrameError("a river group appears twice in one design row")
    return deltas, not_included


def full_vs_r(frame: pd.DataFrame, **filters) -> pd.DataFrame:
    return frames.select(frame, model="Full", reference="R", **filters)


def headline_values(tables: dict, target: str, learner: str) -> dict:
    row = frames.one_row(
        tables["comparisons"], target=target, learner=learner, comparison=COMPARISON
    )
    frames.assert_gain_matches(row.mean_delta, row.gain, f"headline {target} {learner}")
    groups, not_included = group_deltas(
        full_vs_r(tables["fold_scores"], target=target, learner=learner)
    )
    return {
        "mean_delta": float(row.mean_delta),
        "gain": float(row.gain),
        "lower": float(row.interval_lower),
        "upper": float(row.interval_upper),
        "level": float(row.confidence_level),
        "groups": groups,
        "not_included": not_included,
        "source_file": "headline/comparisons.csv; headline/fold_scores.csv",
    }


def ladder_values(tables: dict, scheme: str, target: str, learner: str) -> dict:
    row = frames.one_row(
        full_vs_r(tables["ladder_skill"], role="main"),
        scheme=scheme,
        target=target,
        learner=learner,
    )
    frames.assert_gain_matches(row.mean_delta, row.gain, f"{scheme} {target} {learner}")
    groups, not_included = group_deltas(
        full_vs_r(
            tables["ladder_groups"], role="main", scheme=scheme, target=target, learner=learner
        )
    )
    return {
        "mean_delta": float(row.mean_delta),
        "gain": float(row.gain),
        "groups": groups,
        "not_included": not_included,
        "source_file": "ladder/skill_summary.csv; ladder/group_scores.csv",
    }


def spread_value(tables: dict, target: str, learner: str, statistic: str, summary: str) -> float:
    row = frames.one_row(
        full_vs_r(tables["ladder_spread"], role="main"),
        scheme="random_5_fold",
        target=target,
        learner=learner,
        statistic=statistic,
        split_seed_summary=summary,
    )
    return float(row.value)


def random_split_values(tables: dict, target: str, learner: str) -> dict:
    return {
        "mean_delta": spread_value(tables, target, learner, "mean_delta", "mean"),
        "gain": spread_value(tables, target, learner, "gain", "mean"),
        "seed_min": spread_value(tables, target, learner, "mean_delta", "min"),
        "seed_max": spread_value(tables, target, learner, "mean_delta", "max"),
        "groups": {},
        "not_included": set(),
        "source_file": "ladder/split_seed_spread.csv",
    }


def oot_values(tables: dict, code_name: str, target: str, learner: str) -> dict:
    row = frames.one_row(
        tables["oot_results"],
        target=target,
        learner=learner,
        code_name=code_name,
        statistic=OOT_STATISTIC,
        comparison=COMPARISON,
    )
    frames.assert_gain_matches(row.mean_delta, row.gain, f"out-of-time {code_name} {target}")
    groups, not_included = group_deltas(
        frames.select(
            tables["oot_groups"],
            comparison=COMPARISON,
            target=target,
            learner=learner,
            code_name=code_name,
        )
    )
    return {
        "mean_delta": float(row.mean_delta),
        "gain": float(row.gain),
        "lower": float(row.interval_lower),
        "upper": float(row.interval_upper),
        "level": float(row.confidence_level),
        "groups": groups,
        "not_included": not_included,
        "source_file": "oot_scoring/results.csv; oot_scoring/group_scores.csv",
    }


def design_values(tables: dict, design: str, target: str, learner: str) -> dict:
    if design == "headline":
        return headline_values(tables, target, learner)
    if design in ("rung", "leave_year_out"):
        return ladder_values(tables, design, target, learner)
    if design == "random_5_fold":
        return random_split_values(tables, target, learner)
    return oot_values(tables, design, target, learner)


def design_positions() -> dict[str, float]:
    positions = {design: -float(index) for index, design in enumerate(IN_SAMPLE)}
    gap_top = -float(len(IN_SAMPLE)) - GAP + 1
    positions["gap"] = gap_top
    for index, code_name in enumerate(SCENARIOS):
        positions[code_name] = gap_top - 0.8 - index
    return positions


def design_label(config: dict, design: str) -> str:
    labels = config["m3"]["row_labels"]
    if design in labels:
        return labels[design]
    scenario = frames.display(config, "scenarios", design.split("_")[0])
    filled = text.fill(labels["out_of_time"], {"scenario": scenario}, config)
    return "\n".join(textwrap.wrap(filled, LABEL_CHARACTERS))


def forest_rows(tables: dict, target: str, config: dict) -> tuple[list, dict]:
    positions = design_positions()
    rows = []
    values_by_key = {}
    for design in [*IN_SAMPLE, *SCENARIOS]:
        for index, learner in enumerate(config["learners"]["order"]):
            values = design_values(tables, design, target, learner)
            values_by_key[(design, learner)] = values
            rows.append(
                panels.ForestRow(
                    y=positions[design] + LEARNER_OFFSET * (1 - 2 * index),
                    set_name="Full",
                    learner=learner,
                    mean_delta=values["mean_delta"],
                    gain=values["gain"],
                    lower=values.get("lower"),
                    upper=values.get("upper"),
                    seed_min=values.get("seed_min"),
                    seed_max=values.get("seed_max"),
                    groups=values["groups"],
                    not_included=values["not_included"],
                    key={
                        "target": target,
                        "design": design,
                        "comparison": COMPARISON,
                        "source_file": values["source_file"],
                    },
                )
            )
    return rows, values_by_key


def ratio_text(mean_delta: float, config: dict) -> str:
    return text.number(math.exp(mean_delta), "ratio", config)


def messages(values: dict, config: dict) -> list[str]:
    learner = config["learners"]["primary"]
    turbidity, oxygen = config["targets"]["order"]
    head_t = values[turbidity][("headline", learner)]
    head_d = values[oxygen][("headline", learner)]
    templates = config["m3"]["messages"]
    filled = {
        "ratio_t": ratio_text(head_t["mean_delta"], config),
        "gain_t": text.number(head_t["gain"], "gain", config),
        "ratio_d": ratio_text(head_d["mean_delta"], config),
        "gain_d": text.number(head_d["gain"], "gain", config),
        "learner": frames.display(config, "learners", learner),
    }
    both_lower = head_t["mean_delta"] < 0 and head_d["mean_delta"] < 0
    first = text.fill(
        templates["headline_lower" if both_lower else "headline_plain"], filled, config
    )
    flips = 0
    total = 0
    for target in (turbidity, oxygen):
        head_sign = values[target][("headline", learner)]["mean_delta"] < 0
        for code_name in SCENARIOS:
            total += 1
            if (values[target][(code_name, learner)]["mean_delta"] < 0) != head_sign:
                flips += 1
    counts = {"n_rows": str(total), "k_rows": str(flips), "learner": filled["learner"]}
    second = text.fill(templates["oot_same" if flips == 0 else "oot_differs"], counts, config)
    return [first, second]


def caption_text(message_lines: list[str], values: dict, config: dict) -> str:
    learner = config["learners"]["primary"]
    turbidity, oxygen = config["targets"]["order"]
    level = values[turbidity][("headline", learner)]["level"]
    filled = {
        "target_t": frames.display(config, "targets", turbidity),
        "target_d": frames.display(config, "targets", oxygen),
        "n_groups_t": str(len(values[turbidity][("headline", learner)]["groups"])),
        "n_groups_d": str(len(values[oxygen][("headline", learner)]["groups"])),
        "ci_level": str(frames.level_percent(level)),
    }
    body = text.fill(config["m3"]["caption"], filled, config)
    return text.caption([*message_lines, body], SOURCES, config)


def all_ratios(rows) -> list[float]:
    return [value for row in rows for value in panels.row_values(row)]


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings = config["m3"]
    targets = config["targets"]["order"]
    rows_by_target = {}
    values = {}
    for target in targets:
        rows_by_target[target], values[target] = forest_rows(tables, target, config)
    message_lines = messages(values, config)
    fig = style.new_figure(config, settings["width"], settings["height_mm"])
    width_mm = config["sizes_mm"][settings["width"]]
    top_mm = panels.takeaway_height_mm(message_lines, config, width_mm) + 6
    bottom_mm = 12
    limits = panels.ratio_limits([v for rows in rows_by_target.values() for v in all_ratios(rows)])
    positions = design_positions()
    design_keys = [*IN_SAMPLE, *SCENARIOS]
    records = []
    lefts = [62, 124]
    letters = ["a", "b"]
    for index, target in enumerate(targets):
        ax = style.axes_mm(
            fig, lefts[index], bottom_mm, 42, settings["height_mm"] - top_mm - bottom_mm
        )
        records.extend(
            panels.draw_forest(
                ax, rows_by_target[target], config, height=SUBROW_HEIGHT, gain_prefix=""
            )
        )
        panels.set_ratio_axis(ax, limits, config, "MSE ratio Full / R")
        ax.set_ylim(min(positions.values()) - 0.6, 0.6)
        ax.axhline(positions["gap"] + 0.45, color=config["palette"]["grid"], linewidth=0.8)
        ax.set_title(frames.display(config, "targets", target), loc="left", pad=4)
        ax.text(1.01, 1.0, "gain", transform=ax.transAxes, ha="left", va="bottom")
        if index == 0:
            panels.row_labels(
                ax,
                [positions[key] for key in design_keys] + [positions["gap"]],
                [design_label(config, key) for key in design_keys]
                + [config["m3"]["row_labels"]["gap"]],
                config,
            )
        else:
            panels.row_labels(ax, [], [], config)
        style.panel_letter(fig, ax, letters[index], config)
    panels.takeaway(fig, message_lines, config)
    caption = caption_text(message_lines, values, config)
    groups = {group for rows in rows_by_target.values() for row in rows for group in row.groups}
    return output.FigureSpec(
        name=settings["name"],
        figure=fig,
        width_key=settings["width"],
        messages=message_lines,
        caption=caption,
        source=pd.DataFrame(records),
        sources=SOURCES,
        input_groups=input_groups(tables, config),
        plotted_groups=groups,
        series={target: ["Full"] for target in targets},
    )


def input_groups(tables: dict, config: dict) -> set:
    targets = config["targets"]["order"]
    found = set(full_vs_r(tables["fold_scores"], target=targets)["cv_group"])
    found |= set(
        full_vs_r(tables["ladder_groups"], role="main", scheme=["rung", "leave_year_out"]).pipe(
            frames.select, target=targets
        )["cv_group"]
    )
    found |= set(
        frames.select(
            tables["oot_groups"], comparison=COMPARISON, target=targets, code_name=SCENARIOS
        )["cv_group"]
    )
    return found


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard), config)
