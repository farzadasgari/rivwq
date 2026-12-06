from __future__ import annotations

import math

import pandas as pd

from rivwq.viz import frames, output, panels, settings, style, text

SOURCES = ["headline", "ladder", "oot_scoring"]
IN_SAMPLE = ["headline", "rung", "leave_year_out", "random_5_fold"]
SCENARIOS = ["a_all_labelled", "b_approved_only", "c_without_four_sites"]
SPACE_DESIGNS = ["headline", "rung", "leave_year_out", "random_5_fold"]
STRIPS = [("x_macro_skill_r_against_s", "R"), ("y_gain_full_over_r", "Full")]
STEP_TOLERANCE = 1e-9
WEAKER = ["leave_year_out", "random_5_fold"]
OOT_STATISTIC = "mean_of_included_group_deltas"
COMPARISON = "Full_vs_R"
SEED_PREFIX = "split_seed_"
SEEDS = 5
GAIN_TOLERANCE = 1e-9
OOT_SENTENCE_SHAPE = (2, 2, 3)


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


def ladder_row(tables: dict, scheme: str, target: str, learner: str, reference: str = "R"):
    rows = frames.select(
        tables["ladder_skill"],
        role="main",
        scheme=scheme,
        target=target,
        learner=learner,
        model="Full",
        reference=reference,
    )
    return frames.one_row(rows[rows["split_seed"].isna()])


def ladder_values(tables: dict, scheme: str, target: str, learner: str) -> dict:
    row = ladder_row(tables, scheme, target, learner)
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


def spread_value(tables, target, learner, statistic, summary, model="Full", reference="R"):
    row = frames.one_row(
        tables["ladder_spread"],
        role="main",
        scheme="random_5_fold",
        target=target,
        learner=learner,
        model=model,
        reference=reference,
        statistic=statistic,
        split_seed_summary=summary,
    )
    return float(row.value)


def random_split_values(tables: dict, target: str, learner: str) -> dict:
    return {
        "mean_delta": spread_value(tables, target, learner, "mean_delta", "mean"),
        "gain": spread_value(tables, target, learner, "gain", "mean"),
        "seeds": [
            spread_value(tables, target, learner, "mean_delta", f"{SEED_PREFIX}{seed}")
            for seed in range(SEEDS)
        ],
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


def row_positions(config: dict) -> tuple[dict, dict, float]:
    heights = config["m3"]["layout"]["row_mm"]
    positions, headers = {}, {}
    y = 0.0
    headers["in_sample"] = y + heights["header"] / 2
    y += heights["header"]
    for design in IN_SAMPLE:
        positions[design] = y + heights[design] / 2
        y += heights[design]
    y += heights["gap"]
    headers["out_of_time"] = y + heights["header"] / 2
    y += heights["header"]
    for design in SCENARIOS:
        positions[design] = y + heights[design] / 2
        y += heights[design]
    return positions, headers, y


def design_label(config: dict, design: str) -> str:
    labels = config["m3"]["row_labels"]
    label = labels[design] if design in labels else labels[design.split("_")[0]]
    return text.fill(label, settings.rule_values(config), config)


def forest_rows(tables: dict, target: str, config: dict, positions: dict):
    offset = config["m3"]["layout"]["learner_offset_mm"]
    rows, values_by_key = [], {}
    for design in [*IN_SAMPLE, *SCENARIOS]:
        for index, learner in enumerate(config["learners"]["order"]):
            values = design_values(tables, design, target, learner)
            values_by_key[(design, learner)] = values
            rows.append(
                panels.ForestRow(
                    y=positions[design] + offset * (2 * index - 1),
                    set_name="Full",
                    learner=learner,
                    mean_delta=values["mean_delta"],
                    gain=values["gain"],
                    lower=values.get("lower"),
                    upper=values.get("upper"),
                    seeds=values.get("seeds", []),
                    groups=values["groups"],
                    not_included=values["not_included"],
                    key={
                        "panel": "b",
                        "target": target,
                        "design": design,
                        "comparison": COMPARISON,
                        "source_file": values["source_file"],
                    },
                )
            )
    return rows, values_by_key


def assert_ladder_headline_agrees(tables: dict, config: dict) -> None:
    for target in config["targets"]["order"]:
        for learner in config["learners"]["order"]:
            ladder = ladder_row(tables, "headline", target, learner)
            headline = frames.one_row(
                tables["comparisons"], target=target, learner=learner, comparison=COMPARISON
            )
            if abs(float(ladder.gain) - float(headline.gain)) > GAIN_TOLERANCE:
                raise frames.FrameError(
                    f"the headline gain differs between the ladder and the headline files: "
                    f"{target} {learner}"
                )


def design_gain(tables: dict, design: str, target: str, learner: str) -> float:
    if design == "random_5_fold":
        return spread_value(tables, target, learner, "gain", "mean")
    return float(ladder_row(tables, design, target, learner).gain)


def band_values(tables: dict, config: dict) -> pd.DataFrame:
    records = []
    for target in config["targets"]["order"]:
        for learner in config["learners"]["order"]:
            headline = design_gain(tables, "headline", target, learner)
            for design in WEAKER:
                gain = design_gain(tables, design, target, learner)
                records.append(
                    {
                        "panel": "legend",
                        "target": target,
                        "learner": learner,
                        "design": design,
                        "gain_headline": headline,
                        "gain_design": gain,
                        "gain_change": gain - headline,
                        "source_file": "ladder/skill_summary.csv; ladder/split_seed_spread.csv",
                    }
                )
    return pd.DataFrame(records)


def band_text(bands: pd.DataFrame, config: dict) -> tuple[str, str]:
    largest = float(bands["gain_change"].abs().max())
    digits = config["digits"]["band"]
    band = math.ceil(largest * 10**digits) / 10**digits
    phrase = config["m3"]["band_phrases"]["below" if largest < band else "equal"]
    return phrase, text.number(band, "band", config)


def skill_against_s(tables: dict, target: str, design: str, model: str, learner: str) -> float:
    if design == "random_5_fold":
        return spread_value(tables, target, learner, "macro_skill", "mean", model, "S")
    rows = frames.select(
        tables["ladder_skill"],
        role="main",
        scheme=design,
        target=target,
        learner=learner,
        model=model,
        reference="S",
    )
    return float(frames.one_row(rows[rows["split_seed"].isna()]).macro_skill)


def space_points(tables: dict, config: dict) -> pd.DataFrame:
    records = []
    for target in config["targets"]["order"]:
        for learner in config["learners"]["order"]:
            for design in SPACE_DESIGNS:
                records.append(
                    {
                        "panel": "a",
                        "target": target,
                        "learner": learner,
                        "design": design,
                        "point": "summary",
                        "x_macro_skill_r_against_s": skill_against_s(
                            tables, target, design, "R", learner
                        ),
                        "y_gain_full_over_r": design_gain(tables, design, target, learner),
                        "source_file": "ladder/skill_summary.csv; ladder/split_seed_spread.csv",
                    }
                )
            for seed in range(SEEDS):
                summary = f"{SEED_PREFIX}{seed}"
                records.append(
                    {
                        "panel": "a",
                        "target": target,
                        "learner": learner,
                        "design": "random_5_fold",
                        "point": summary,
                        "x_macro_skill_r_against_s": spread_value(
                            tables, target, learner, "macro_skill", summary, "R", "S"
                        ),
                        "y_gain_full_over_r": spread_value(
                            tables, target, learner, "gain", summary
                        ),
                        "source_file": "ladder/split_seed_spread.csv",
                    }
                )
    return pd.DataFrame(records)


def skill_inflates(points: pd.DataFrame) -> bool:
    summary = points[points["point"] == "summary"]
    for (_, _), rows in summary.groupby(["target", "learner"]):
        values = rows.set_index("design")["x_macro_skill_r_against_s"]
        if not all(values[design] > values["headline"] for design in WEAKER):
            return False
    return True


def title_text(values: dict, bands: pd.DataFrame, points: pd.DataFrame, config: dict) -> str:
    learner = config["learners"]["primary"]
    turbidity, oxygen = config["targets"]["order"]
    head_t = values[turbidity][("headline", learner)]
    head_d = values[oxygen][("headline", learner)]
    phrase, band = band_text(bands, config)
    templates = config["m3"]["titles"]
    verbs = config["m3"]["skill_verbs"]
    filled = {
        "gain_t": text.number(head_t["gain"], "gain", config),
        "gain_d": text.number(head_d["gain"], "gain", config),
        "ratio_t": text.number(math.exp(head_t["mean_delta"]), "ratio", config),
        "ratio_d": text.number(math.exp(head_d["mean_delta"]), "ratio", config),
        "learner": frames.display(config, "learners", learner),
        "skill_verb": verbs["inflate" if skill_inflates(points) else "other"],
        "band_phrase": phrase,
        "band": band,
    }
    both_lower = head_t["mean_delta"] < 0 and head_d["mean_delta"] < 0
    return text.fill(templates["lower" if both_lower else "plain"], filled, config)


def oot_sentence(values: dict, config: dict) -> str:
    targets = config["targets"]["order"]
    learners = config["learners"]["order"]
    if (len(targets), len(learners), len(SCENARIOS)) != OOT_SENTENCE_SHAPE:
        raise frames.FrameError("the out-of-time sentence names two targets, learners, scenarios")
    for target in targets:
        for code_name in SCENARIOS:
            for learner in learners:
                if values[target][(code_name, learner)]["upper"] >= 0:
                    raise frames.FrameError(
                        f"out-of-time interval reaches 1: {target} {code_name} {learner}"
                    )
    return config["m3"]["oot_sentence"]


def legend_text(title: str, values: dict, config: dict) -> str:
    learner = config["learners"]["primary"]
    turbidity, oxygen = config["targets"]["order"]
    level = values[turbidity][("headline", learner)]["level"]
    filled = {
        "n_groups_t": str(len(values[turbidity][("headline", learner)]["groups"])),
        "n_groups_d": str(len(values[oxygen][("headline", learner)]["groups"])),
        "ci_level": str(frames.level_percent(level)),
        "learner": frames.display(config, "learners", learner),
        **{
            key: value
            for key, value in settings.rule_values(config).items()
            if key != "bootstrap_level"
        },
    }
    body = text.fill(config["m3"]["legend"], filled, config)
    return text.legend(title, [oot_sentence(values, config), body], "m3", config)


def all_ratios(rows) -> list[float]:
    return [value for row in rows for value in panels.row_values(row)]


def strip_values(points: pd.DataFrame, target: str, column: str) -> pd.Series:
    return points[points["target"] == target][column]


def strip_windows(points: pd.DataFrame, config: dict) -> dict:
    spec = config["m3"]["strips"]
    step, pad = spec["tick_step"], spec["pad"]
    own = {}
    for target in config["targets"]["order"]:
        for column, _ in STRIPS:
            values = strip_values(points, target, column)
            low = math.floor((float(values.min()) - pad) / step + STEP_TOLERANCE)
            high = math.ceil((float(values.max()) + pad) / step - STEP_TOLERANCE)
            own[(target, column)] = (low, high)
    span = max(high - low for low, high in own.values())
    windows = {}
    for key, (low, high) in own.items():
        first = low - (span - (high - low)) // 2
        windows[key] = (first * step, (first + span) * step)
    return windows


def learner_shift(config: dict, learner: str) -> float:
    index = config["learners"]["order"].index(learner)
    return config["m3"]["strips"]["learner_offset"] * (2 * index - 1)


def strip_summary(rows: pd.DataFrame, column: str) -> pd.Series:
    summary = rows[rows["point"] == "summary"].set_index("design")
    return summary.loc[SPACE_DESIGNS, column]


def draw_strip(ax, points: pd.DataFrame, target: str, column: str, set_name: str, config):
    colour = style.set_spec(config, set_name)["colour"]
    width = config["lines_pt"]["minimum"]
    chosen = points[points["target"] == target]
    for learner in config["learners"]["order"]:
        rows = chosen[chosen["learner"] == learner]
        values = strip_summary(rows, column)
        xs = [index + learner_shift(config, learner) for index in range(len(SPACE_DESIGNS))]
        ax.plot(xs, values.to_numpy(), color=colour, linewidth=width, zorder=2)
        seeds = rows[rows["point"] != "summary"][column]
        ax.plot(
            [xs[-1], xs[-1]],
            [seeds.min(), seeds.max()],
            color=colour,
            linewidth=width,
            solid_capstyle="butt",
            zorder=2,
        )
        ax.plot(
            xs,
            values.to_numpy(),
            zorder=4,
            **style.marker_style(config, set_name, learner, "summary"),
        )


def strip_axes(fig, config: dict) -> dict:
    layout = config["m3"]["layout"]
    found = {}
    for column_index, target in enumerate(config["targets"]["order"]):
        for row_index, (column, _) in enumerate(STRIPS):
            found[(target, column)] = style.axes_top_mm(
                fig,
                layout["strip_lefts_mm"][column_index],
                layout["strip_tops_mm"][row_index],
                layout["strip_width_mm"],
                layout["strip_height_mm"],
            )
    return found


def draw_strips(fig, points: pd.DataFrame, config: dict) -> dict:
    spec = config["m3"]["strips"]
    windows = strip_windows(points, config)
    axes = strip_axes(fig, config)
    for (target, column), ax in axes.items():
        set_name = dict(STRIPS)[column]
        draw_strip(ax, points, target, column, set_name, config)
        low, high = windows[(target, column)]
        ax.set_ylim(low, high)
        ticks = [
            round(low + index * spec["tick_step"], 6)
            for index in range(tick_count(low, high, spec))
        ]
        panels.plain_ticks(ax, "y", ticks)
        ax.set_xlim(-0.5, len(SPACE_DESIGNS) - 0.5)
        last = column == STRIPS[-1][0]
        ax.set_xticks(range(len(SPACE_DESIGNS)))
        ax.set_xticklabels(
            [spec["tick_labels"][design] for design in SPACE_DESIGNS] if last else []
        )
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_title(spec["titles"][column], loc="left", pad=3)
    return axes


def tick_count(low: float, high: float, spec: dict) -> int:
    return round((high - low) / spec["tick_step"]) + 1


def strip_callout(ax, anchor, place, label: str, config: dict, align: tuple) -> None:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    position = (x0 + place[0] * (x1 - x0), y0 + place[1] * (y1 - y0))
    panels.callout(ax, anchor, position, label, config, ha=align[0], va=align[1])


def draw_callouts(axes: dict, points: pd.DataFrame, bands: pd.DataFrame, config: dict) -> None:
    learner = config["learners"]["primary"]
    spec = config["m3"]["callouts"]
    skill_column, gain_column = (column for column, _ in STRIPS)
    turbidity = config["targets"]["order"][0]
    chosen = points[(points["learner"] == learner) & (points["target"] == turbidity)]
    skill = strip_summary(chosen, skill_column)
    shown = text.fill(
        spec["skill"]["text"],
        {
            "from": text.number(skill["headline"], "skill", config),
            "to": text.number(skill["random_5_fold"], "skill", config),
        },
        config,
    )
    last = len(SPACE_DESIGNS) - 1
    anchor = (last + learner_shift(config, learner), skill["random_5_fold"])
    strip_callout(
        axes[(turbidity, skill_column)],
        anchor,
        spec["skill"]["at"],
        shown,
        config,
        (spec["skill"]["ha"], spec["skill"]["va"]),
    )
    phrase, band = band_text(bands, config)
    band_shown = text.fill(spec["band"]["text"], {"phrase": phrase, "band": band}, config)
    for target in config["targets"]["order"]:
        chosen = points[(points["learner"] == learner) & (points["target"] == target)]
        gain = strip_summary(chosen, gain_column)
        middle = SPACE_DESIGNS.index(spec["band"]["design"])
        anchor = (middle + learner_shift(config, learner), gain[spec["band"]["design"]])
        strip_callout(
            axes[(target, gain_column)],
            anchor,
            spec["band"]["at"][target],
            band_shown,
            config,
            (spec["band"]["ha"], spec["band"]["va"]),
        )


def draw_column_titles(fig, config: dict) -> None:
    layout = config["m3"]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    for left, target in zip(layout["strip_lefts_mm"], config["targets"]["order"], strict=True):
        fig.text(
            left / width_mm,
            1 - layout["column_title_top_mm"] / height_mm,
            style.capitalised(frames.display(config, "targets", target)),
            ha="left",
            va="top",
        )


def draw_labels(fig, positions: dict, headers: dict, config: dict, top_mm: float) -> None:
    layout = config["m3"]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    right = layout["label_right_mm"] / width_mm
    for design in [*IN_SAMPLE, *SCENARIOS]:
        fig.text(
            right,
            1 - (top_mm + positions[design]) / height_mm,
            design_label(config, design),
            ha="right",
            va="center",
            linespacing=1.1,
            color=config["palette"]["ink"],
        )
    for key, y in headers.items():
        fig.text(
            layout["label_left_mm"] / width_mm,
            1 - (top_mm + y) / height_mm,
            text.fill(config["m3"]["block_headers"][key], settings.rule_values(config), config),
            ha="left",
            va="center",
            color=config["palette"]["ink_secondary"],
        )


def draw_forests(fig, rows_by_target, positions, total_mm, config) -> tuple[list, list]:
    layout = config["m3"]["layout"]
    targets = config["targets"]["order"]
    limits = panels.ratio_limits([v for rows in rows_by_target.values() for v in all_ratios(rows)])
    records, axes = [], []
    for index, target in enumerate(targets):
        ax = style.axes_top_mm(
            fig,
            layout["forest_lefts_mm"][index],
            layout["forest_top_mm"],
            layout["forest_width_mm"],
            total_mm,
        )
        records.extend(
            panels.draw_forest(
                ax,
                rows_by_target[target],
                config,
                height=layout["group_spread_mm"] / panels.GROUP_SPREAD,
            )
        )
        panels.set_ratio_axis(ax, limits, config, "")
        ax.set_ylim(total_mm, 0)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        gap_y = (positions["random_5_fold"] + positions["a_all_labelled"]) / 2
        ax.axhline(
            gap_y, color=config["palette"]["separator"], linewidth=config["lines_pt"]["minimum"]
        )
        ax.set_title(
            style.capitalised(frames.display(config, "targets", target)), loc="left", pad=3
        )
        ax.text(1.02, 1.0, config["m3"]["gain_header"], transform=ax.transAxes, va="bottom")
        axes.append(ax)
    width_mm, height_mm = style.figure_mm(fig)
    left = layout["forest_lefts_mm"][0]
    right = layout["forest_lefts_mm"][-1] + layout["forest_width_mm"]
    fig.text(
        (left + right) / 2 / width_mm,
        1 - layout["ratio_label_top_mm"] / height_mm,
        config["m3"]["axis_ratio"],
        ha="center",
        va="top",
        color=config["palette"]["ink"],
    )
    return records, axes


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings_m3 = config["m3"]
    layout = settings_m3["layout"]
    assert_ladder_headline_agrees(tables, config)
    positions, headers, total_mm = row_positions(config)
    rows_by_target, values = {}, {}
    for target in config["targets"]["order"]:
        rows_by_target[target], values[target] = forest_rows(tables, target, config, positions)
    bands = band_values(tables, config)
    points = space_points(tables, config)
    title = title_text(values, bands, points, config)
    fig = style.new_figure(config, settings_m3["width"], settings_m3["height_mm"])
    strip_axes_found = draw_strips(fig, points, config)
    draw_callouts(strip_axes_found, points, bands, config)
    draw_column_titles(fig, config)
    panels.learner_key(fig, layout["learner_key_x_mm"], layout["learner_key_top_mm"], config)
    records, forest_axes = draw_forests(fig, rows_by_target, positions, total_mm, config)
    draw_labels(fig, positions, headers, config, layout["forest_top_mm"])
    style.letter_at(fig, layout["letter_x_mm"], layout["letter_a_top_mm"], "a", config)
    style.letter_at(fig, layout["letter_x_mm"], layout["letter_b_top_mm"], "b", config)
    source = pd.concat([points, pd.DataFrame(records), bands], ignore_index=True)
    groups = {group for rows in rows_by_target.values() for row in rows for group in row.groups}
    return output.FigureSpec(
        name=settings_m3["name"],
        figure=fig,
        width_key=settings_m3["width"],
        title=title,
        legend=legend_text(title, values, config),
        source=source,
        sources=SOURCES,
        status=text.figure_status("m3", config),
        input_groups=input_groups(tables, config),
        plotted_groups=groups,
        series={"strips": ["R", "Full"], "forest": ["Full"]},
        notes={
            "axes": len(strip_axes_found) + len(forest_axes),
            "seeds_drawn": SEEDS,
            "strip_limits": {
                f"{target} {column}": list(ax.get_ylim())
                for (target, column), ax in strip_axes_found.items()
            },
        },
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
