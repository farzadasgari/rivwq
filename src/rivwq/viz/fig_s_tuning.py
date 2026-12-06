from __future__ import annotations

import io

import numpy as np
import pandas as pd

from rivwq.viz import figure_inputs as fi
from rivwq.viz import frames, output, panels, rows, style, text
from rivwq.viz.fig_s_sample import header, years


def percent_two(value: float) -> str:
    return f"{100 * float(value):.2f}%"


def percent_one(value: float) -> str:
    return f"{100 * float(value):.1f}%"


def s7_data(guard, config: dict) -> dict:
    content = guard.verified_bytes("convergence", "convergence_units.csv")
    units = pd.read_csv(io.BytesIO(content))
    return {
        "units": frames.select(units, kind=config["s7"]["kind"]),
        "gaps": fi.bound_diagnostic(guard, "part_c_units.csv"),
    }


def excess(units: pd.DataFrame, column: str, config: dict) -> pd.Series:
    final = units[config["s7"]["final"]]
    return (units[column] - final) / final


def late_gain(units: pd.DataFrame, config: dict) -> pd.Series:
    return excess(units, "best_so_far_after_25", config)


def bound_counts(units: pd.DataFrame, config: dict) -> pd.DataFrame:
    spec = config["s7"]
    records = []
    for learner, parameters in spec["parameters"].items():
        part = frames.select(units, learner=learner)
        for parameter, label in parameters.items():
            for side, side_label in spec["sides"].items():
                count = int((part[f"{parameter}_bound"] == side).sum())
                records.append(
                    {
                        "learner": learner,
                        "parameter": parameter,
                        "side": side,
                        "label": f"{label}, {side_label}",
                        "optimizations": count,
                    }
                )
    return pd.DataFrame(records)


def set_blocks(config: dict) -> list:
    spec = config["s7"]
    return [
        (
            style.capitalised(fi.target_name(config, target)),
            [
                (feature_set, frames.display(config, "sets", feature_set))
                for feature_set in spec["sets"]
            ],
        )
        for target in fi.targets(config)
    ]


def learner_marker(config: dict, learner: str, marker: str, size_key: str) -> dict:
    return style.marker_style(config, config["s7"]["set_colour"], learner, size_key) | {
        "marker": marker
    }


def draw_excess(ax, units, layout, config) -> list[dict]:
    spec = config["s7"]
    offsets = dict(zip(config["learners"]["order"], rows.offsets(2, spec["spread"]), strict=True))
    records = []
    for target in fi.targets(config):
        block = style.capitalised(fi.target_name(config, target))
        for feature_set in spec["sets"]:
            for learner in config["learners"]["order"]:
                part = frames.select(units, target=target, feature_set=feature_set, learner=learner)
                y = layout.positions[(block, feature_set)] + offsets[learner]
                small = style.group_point_style(config, spec["set_colour"], learner)
                values = 100 * excess(part, "best_so_far_after_25", config)
                ax.plot(values, [y] * len(values), zorder=2, **small)
                for column, marker in spec["checkpoint_markers"].items():
                    middle = 100 * float(excess(part, column, config).median())
                    ax.plot(
                        middle,
                        y,
                        zorder=3,
                        **learner_marker(config, learner, marker, "group_point_b"),
                    )
                    records.append(
                        {
                            "panel": "a",
                            "target": target,
                            "feature_set": feature_set,
                            "learner": learner,
                            "checkpoint": spec["checkpoints"][column],
                            "median_excess_percent": middle,
                            "units": len(part),
                        }
                    )
    return records


def draw_gaps(ax, gaps, layout, config) -> list[dict]:
    spec = config["s7"]
    offsets = dict(zip(config["learners"]["order"], rows.offsets(2, spec["spread"]), strict=True))
    hit = gaps[gaps["best_any_parameter_at_bound"]]
    records = []
    for target in fi.targets(config):
        block = style.capitalised(fi.target_name(config, target))
        for feature_set in spec["sets"]:
            for learner in config["learners"]["order"]:
                part = frames.select(hit, target=target, feature_set=feature_set, learner=learner)
                y = layout.positions[(block, feature_set)] + offsets[learner]
                marks = style.marker_style(config, spec["set_colour"], learner, "group_point")
                ax.plot(100 * part["bound_gap"], [y] * len(part), zorder=3, **marks)
                for value in part["bound_gap"]:
                    records.append(
                        {
                            "panel": "b",
                            "target": target,
                            "feature_set": feature_set,
                            "learner": learner,
                            "bound_gap_percent": 100 * float(value),
                        }
                    )
    return records


def draw_hits(fig, counts: pd.DataFrame, config: dict) -> list[dict]:
    spec = config["s7"]
    box = spec["layout"]
    records = []
    largest = max(int(counts["optimizations"].max()), 1)
    for index, learner in enumerate(config["learners"]["order"]):
        part = frames.select(counts, learner=learner)
        layout = rows.block_layout([("", list(zip(part["label"], part["label"], strict=True)))], 0)
        ax = style.axes_top_mm(
            fig,
            box["b_lefts_mm"][index],
            box["b_top_mm"],
            box["b_width_mm"],
            layout.total * box["b_row_mm"],
        )
        rows.apply_rows(ax, layout, box["b_lefts_mm"][index])
        marks = style.marker_style(config, spec["set_colour"], learner, "group_point_b")
        for row in part.itertuples():
            y = layout.positions[("", row.label)]
            ax.plot(row.optimizations, y, zorder=3, **marks)
            ax.text(
                row.optimizations + spec["count_pad"] * largest * 1.4,
                y,
                str(row.optimizations),
                ha="left",
                va="center",
                color=config["palette"]["ink"],
            )
            records.append(
                {
                    "panel": "c",
                    "learner": learner,
                    "parameter": row.parameter,
                    "side": row.side,
                    "optimizations": row.optimizations,
                }
            )
        ax.set_xlim(-0.06 * largest, largest * 1.4)
        ticks = [value for value in panels_ticks(largest)]
        panels.plain_ticks(ax, "x", ticks)
        ax.set_xlabel(spec["axis_hits"])
        title = style.capitalised(frames.display(config, "learners", learner))
        if index == 0:
            header(fig, box["b_header_x_mm"][index], box["b_header_top_mm"], "c", title, config)
        else:
            width_mm, height_mm = style.figure_mm(fig)
            fig.text(
                box["b_header_x_mm"][index] / width_mm,
                1 - box["b_header_top_mm"] / height_mm,
                title,
                ha="left",
                va="top",
            )
    return records


def panels_ticks(largest: int) -> list[int]:
    step = 25 if largest > 60 else 10
    return list(range(0, largest + 1, step))


def s7_values(units: pd.DataFrame, gaps: pd.DataFrame, config: dict) -> dict:
    spec = config["s7"]
    gain = late_gain(units, config)
    by_learner = gain.groupby(units["learner"]).median()
    hit = gaps[gaps["best_any_parameter_at_bound"]]
    if int(units["any_parameter_at_bound"].sum()) != len(hit):
        raise frames.FrameError("S7: bound hits differ between the convergence and gap files")
    return {
        "n_opt": str(len(units)),
        "n_late": str(int((units["best_trial_number"] >= spec["last_ten_from"]).sum())),
        "gain_median": percent_two(gain.median()),
        "gain_p95": percent_one(gain.quantile(0.95)),
        "n_large": str(int((gain > spec["late_gain_limit"]).sum())),
        "gain_rf": percent_two(by_learner["random_forest"]),
        "gain_gb": percent_two(by_learner["hist_gradient_boosting"]),
        "n_hit": str(len(hit)),
        "gap_median": percent_two(hit["bound_gap"].median()),
        "gap_q25": percent_two(hit["bound_gap"].quantile(0.25)),
        "gap_q75": percent_two(hit["bound_gap"].quantile(0.75)),
        "gap_max": percent_one(hit["bound_gap"].max()),
    }


def learner_checkpoint(config: dict, learner: str, checkpoint: int) -> str:
    name = style.capitalised(frames.display(config, "learners", learner))
    return f"{name}, {checkpoint} trials"


def draw_s7(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s7"]
    box = spec["layout"]
    units = data["units"]
    layout = rows.block_layout(set_blocks(config), config["rows"]["block_gap"])
    counts = bound_counts(units, config)
    longest = max(
        len(frames.select(counts, learner=learner)) for learner in config["learners"]["order"]
    )
    height = box["b_top_mm"] + longest * box["b_row_mm"] + box["bottom_mm"]
    fig = fi.figure_for(config, "s7", height)
    axes = []
    for index in range(2):
        ax = style.axes_top_mm(
            fig,
            box["lefts_mm"][index],
            box["top_mm"],
            box["width_mm"],
            layout.total * box["row_mm"],
        )
        rows.apply_rows(ax, layout, box["header_x_mm"] if index == 0 else None)
        rows.separators(ax, layout, config)
        axes.append(ax)
    records = draw_excess(axes[0], units, layout, config)
    records += draw_gaps(axes[1], data["gaps"], layout, config)
    excess_values = [
        100 * value for column in spec["checkpoints"] for value in excess(units, column, config)
    ]
    panels.set_linear_x(axes[0], panels.padded(excess_values), config)
    axes[0].set_xlabel(spec["axis_excess"])
    hit = data["gaps"][data["gaps"]["best_any_parameter_at_bound"]]
    panels.set_linear_x(axes[1], panels.padded(list(100 * hit["bound_gap"])), config)
    axes[1].set_xlabel(spec["axis_gap"])
    for ax in axes:
        ax.grid(axis="x")
        ax.set_axisbelow(True)
    records += draw_hits(fig, counts, config)
    for letter, (x, top) in zip("ab", box["letters_mm"], strict=True):
        style.letter_at(fig, x, top, letter, config)
    entries = [
        (
            learner_marker(config, learner, marker, "group_point_b"),
            learner_checkpoint(config, learner, checkpoint),
        )
        for learner in config["learners"]["order"]
        for column, marker in spec["checkpoint_markers"].items()
        for checkpoint in [spec["checkpoints"][column]]
    ]
    for line, learner_entries in enumerate((entries[:2], entries[2:])):
        top = box["key_top_mm"] + line * box["key_row_mm"]
        panels.marker_key(fig, box["key_x_mm"], top, learner_entries, config)
    title = spec["title"]
    body = text.fill(spec["legend"], s7_values(units, data["gaps"], config), config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s7", config),
        source=pd.DataFrame(records),
        sources=["convergence", "figure_inputs"],
        status=text.figure_status("s7", config),
    )


def build_s7(guard, config: dict) -> output.FigureSpec:
    return draw_s7(s7_data(guard, config), config)


def s8_data(guard, config: dict) -> dict:
    spec = config["s8"]
    verdict = fi.audit(guard, "06e_op_gate_a_verdict.csv")
    summary = fi.audit(guard, "06_full_variant_summary.csv")
    counts = fi.audit(guard, "06_full_variant_counts.csv")
    return {
        "verdict": frames.select(verdict, configuration=list(spec["units"])),
        "summary": frames.select(summary, site_layer=spec["layer"]),
        "counts": frames.select(counts, site_layer=spec["layer"]),
        "rules": fi.rule_config(guard, "gate_a.yaml"),
    }


def criteria_outcomes(target: str, values: dict, rules: dict) -> dict:
    if target == "fchl":
        found = {
            "pooled_rows": fi.fchl_rows_outcome(values["pooled_rows"], rules["fchl"]),
            "stations": fi.fchl_stations_outcome(values["stations"], rules["fchl"]),
        }
    else:
        group_rules = rules["turbidity_do"]
        found = {
            "pooled_rows": fi.pooled_rows_outcome(values["pooled_rows"], group_rules),
            "evaluable_groups": fi.groups_outcome(
                values["evaluable_groups"], values["required"], group_rules
            ),
            "largest_share": fi.largest_share_outcome(values["largest_share"], group_rules),
        }
    found["overall"] = fi.overall_outcome(found.values())
    return found


def primary_values(verdict: pd.DataFrame, unit: str, target: str, rules: dict) -> dict:
    row = frames.one_row(verdict, configuration=unit, target=target)
    values = {
        "pooled_rows": int(row["pooled_rows"]),
        "evaluable_groups": int(row["evaluable_groups"])
        if pd.notna(row["evaluable_groups"])
        else 0,
        "largest_share": float(row["largest_group_share"])
        if pd.notna(row["largest_group_share"])
        else 0.0,
        "stations": int(row["stations_with_enough_rows"])
        if pd.notna(row["stations_with_enough_rows"])
        else 0,
        "verdict": row["verdict"],
    }
    if target != "fchl":
        required = fi.required_groups(int(row["core_bearing_groups"]), rules["turbidity_do"])
        if required != int(row["required_evaluable_groups"]):
            raise frames.FrameError(f"S8: required groups for {target} differ from the source")
        values["required"] = required
    return values


def variant_values(data: dict, factor: str, level: str, target: str, required: int) -> dict:
    rules = data["rules"]
    row = frames.one_row(data["summary"], factor=factor, level=level, target=target)
    if target == "fchl":
        counts = frames.select(data["counts"], factor=factor, level=level, target=target)
        pooled = counts[counts["site_no"].isin(rules["fchl"]["pooled_stations"])]
        enough = int((pooled["rows_gate"] >= rules["fchl"]["station_min_rows"]).sum())
        return {"pooled_rows": int(row["rows_gate"]), "stations": enough}
    return {
        "pooled_rows": int(row["rows_gate"]),
        "evaluable_groups": int(row["evaluable_groups"]),
        "largest_share": float(row["largest_group_share"]),
        "required": required,
    }


def configuration_rows(data: dict, config: dict) -> list[dict]:
    spec = config["s8"]
    rules = data["rules"]
    targets = fi.targets(config)
    found = []
    required = {}
    for unit, label in spec["units"].items():
        outcomes = {}
        for target in targets:
            values = primary_values(data["verdict"], unit, target, rules)
            required.setdefault(target, values.get("required", 0))
            outcomes[target] = criteria_outcomes(target, values, rules)
            if outcomes[target]["overall"] != fi.verdict_outcome(values["verdict"], config):
                raise frames.FrameError(
                    f"S8: the outcome for {target} ({unit}) differs from the source"
                )
        found.append(
            {"block": spec["primary_header"], "key": unit, "label": label, "outcomes": outcomes}
        )
    for factor, look in spec["factors"].items():
        primary_level = str(spec["primary_levels"][factor])
        for target in targets:
            primary = variant_values(data, factor, primary_level, target, required[target])
            scene = primary_values(data["verdict"], "row_unit_registered", target, rules)
            if primary["pooled_rows"] != scene["pooled_rows"]:
                raise frames.FrameError(
                    f"S8: the primary {factor} level differs from the primary rows"
                )
        for level, label in look["levels"].items():
            outcomes = {
                target: criteria_outcomes(
                    target,
                    variant_values(data, factor, str(level), target, required[target]),
                    rules,
                )
                for target in targets
            }
            found.append(
                {
                    "block": look["header"],
                    "key": f"{factor}:{level}",
                    "label": label,
                    "outcomes": outcomes,
                }
            )
    return found


def column_positions(config: dict) -> list[tuple[str, str, float]]:
    spec = config["s8"]
    found = []
    x = 0.0
    for target in fi.targets(config):
        for criterion in spec["criteria"][target]:
            found.append((target, criterion, x))
            x += 1.0
        x += spec["column_gap"]
    return found


def outcome_marker(config: dict, outcome: str) -> dict:
    spec = config["s8"]
    look = spec["outcome_styles"][outcome]
    face = look["colour"] if look["fill"] == "filled" else config["palette"]["surface"]
    return {
        "marker": look["marker"],
        "markersize": spec["marker_pt"],
        "markerfacecolor": face,
        "markeredgecolor": look["colour"],
        "markeredgewidth": config["lines_pt"]["data"]
        if look["marker"] == "x"
        else config["markers_pt"]["edge"],
        "linestyle": "none",
    }


def draw_s8(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s8"]
    box = spec["layout"]
    configurations = configuration_rows(data, config)
    blocks = []
    for item in configurations:
        if not blocks or blocks[-1][0] != item["block"]:
            blocks.append((item["block"], []))
        blocks[-1][1].append((item["key"], item["label"]))
    layout = rows.block_layout(blocks, config["rows"]["block_gap"])
    height = box["top_mm"] + layout.total * box["row_mm"] + box["bottom_mm"]
    fig = fi.figure_for(config, "s8", height)
    width_mm, height_mm = style.figure_mm(fig)
    columns = column_positions(config)
    ax = style.axes_top_mm(
        fig, box["left_mm"], box["top_mm"], box["width_mm"], layout.total * box["row_mm"]
    )
    rows.apply_rows(ax, layout, box["header_x_mm"])
    rows.separators(ax, layout, config)
    ax.set_xlim(-0.6, columns[-1][2] + 0.6)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    records = []
    for item in configurations:
        y = layout.positions[(item["block"], item["key"])]
        for target, criterion, x in columns:
            outcome = item["outcomes"][target][criterion]
            ax.plot(x, y, zorder=3, **outcome_marker(config, outcome))
            records.append(
                {
                    "configuration": item["key"],
                    "target": target,
                    "criterion": criterion,
                    "outcome": outcome,
                }
            )
    left = box["left_mm"]
    scale = box["width_mm"] / (columns[-1][2] + 1.2)
    for target in fi.targets(config):
        xs = [x for name, _, x in columns if name == target]
        centre = left + (np.mean(xs) + 0.6) * scale
        fig.text(
            centre / width_mm,
            1 - box["target_top_mm"] / height_mm,
            spec["target_titles"][target],
            ha="center",
            va="top",
            linespacing=1.05,
        )
    for target, criterion, x in columns:
        centre = left + (x + 0.6) * scale
        fig.text(
            centre / width_mm,
            1 - (box["top_mm"] - 1.5) / height_mm,
            spec["criteria"][target][criterion],
            ha="center",
            va="bottom",
            rotation=90,
        )
    words = config["methods"]["outcome_words"]
    entries = [
        (outcome_marker(config, outcome), style.capitalised(words[outcome]))
        for outcome in spec["outcome_styles"]
    ]
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    title = spec["title"]
    body = text.fill(spec["legend"], s8_values(data, config), config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s8", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs", "rule_configs"],
        status=text.figure_status("s8", config),
    )


def s8_values(data: dict, config: dict) -> dict:
    rules = data["rules"]
    group_rules = rules["turbidity_do"]
    verdict = data["verdict"]
    shares = {}
    for unit, suffix in (("overpass_unit", "op"), ("row_unit_registered", "scene")):
        for target, short in (("turbidity", "t"), ("dissolved_oxygen", "d")):
            row = frames.one_row(verdict, configuration=unit, target=target)
            shares[f"share_{short}_{suffix}"] = f"{100 * float(row['largest_group_share']):.1f}%"
    required = {
        short: str(primary_values(verdict, "overpass_unit", target, rules)["required"])
        for target, short in (("turbidity", "t"), ("dissolved_oxygen", "d"))
    }
    return {
        "go_rows": text.count(group_rules["go_pooled_min_rows"], config),
        "no_go_rows": text.count(group_rules["no_go_pooled_below_rows"], config),
        "group_rows": str(rules["evaluable_group_min_rows"]),
        "required_t": required["t"],
        "required_d": required["d"],
        "no_go_groups": str(group_rules["no_go_groups_below"]),
        "max_share": f"{round(100 * group_rules['max_group_share'])}%",
        "fchl_rows": str(rules["fchl"]["go_pooled_min_rows"]),
        "fchl_stations": str(rules["fchl"]["go_min_stations"]),
        **shares,
        **years(config),
    }


def build_s8(guard, config: dict) -> output.FigureSpec:
    return draw_s8(s8_data(guard, config), config)
