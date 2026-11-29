from __future__ import annotations

import numpy as np
import pandas as pd
import yaml

from rivwq.viz import frames, output, panels, style, text

POOLED = "pooled"
UNDEFINED_X = -0.1
UNDEFINED_LABEL = "n.d."
MODELS = ["R", "Full"]


def load(guard) -> dict:
    return {
        "events": guard.csv("e3", "ext_e3_events.csv"),
        "scores": guard.csv("e3", "ext_e3_scores.csv"),
        "summary": guard.csv("e3", "ext_e3_summary.csv"),
        "coverage": guard.csv("e4", "ext_e4_coverage.csv"),
        "width": guard.csv("e4", "ext_e4_width.csv"),
        "e4_summary": guard.csv("e4", "ext_e4_summary.csv"),
    }


def rule_numbers(config: dict, repo_root) -> dict:
    files = config["m9"]["rule_files"]
    extension = yaml.safe_load((repo_root / files["extension"]).read_text(encoding="utf-8"))
    validation = yaml.safe_load((repo_root / files["validation"]).read_text(encoding="utf-8"))
    value = validation
    for part in config["m9"]["min_rows_pointer"].split("."):
        value = value[part]
    return {
        "min_rows": str(value),
        "min_events": str(extension["e3"]["min_events"]),
        "min_non_events": str(extension["e3"]["min_non_events"]),
        "bins": str(extension["e4"]["bins"]),
    }


def event_groups(tables: dict, config: dict) -> tuple[list, list]:
    settings = config["m9"]
    rows = frames.select(
        tables["events"], target=settings["target_a"], threshold=settings["threshold_a"]
    )
    evaluable = sorted(rows[rows["evaluable"].astype(bool)]["cv_group"])
    not_evaluable = sorted(rows[~rows["evaluable"].astype(bool)]["cv_group"])
    return evaluable, not_evaluable


def event_scores(tables: dict, config: dict) -> pd.DataFrame:
    settings = config["m9"]
    learner = config["learners"]["primary"]
    scores = frames.select(
        tables["scores"],
        target=settings["target_a"],
        threshold=settings["threshold_a"],
        learner=learner,
        model=MODELS,
    )
    evaluable, _ = event_groups(tables, config)
    if sorted(set(scores["cv_group"])) != evaluable:
        raise frames.FrameError("scored groups differ from the evaluable groups")
    return scores


def pairs(scores: pd.DataFrame) -> pd.DataFrame:
    wide = scores.pivot(index="cv_group", columns="model", values=["hit_rate", "false_alarm_ratio"])
    wide.columns = [f"{metric}_{model}" for metric, model in wide.columns]
    return wide


def summary_row(tables: dict, config: dict, metric: str) -> pd.Series:
    settings = config["m9"]
    return frames.one_row(
        tables["summary"],
        target=settings["target_a"],
        threshold=settings["threshold_a"],
        learner=config["learners"]["primary"],
        comparison="Full_vs_R",
        metric=metric,
    )


def event_counts(tables: dict, config: dict, scores: pd.DataFrame) -> dict:
    wide = pairs(scores)
    hit = wide.dropna(subset=["hit_rate_Full", "hit_rate_R"])
    far = wide.dropna(subset=["false_alarm_ratio_Full", "false_alarm_ratio_R"])
    counts = {
        "k_hit": int((hit["hit_rate_Full"] > hit["hit_rate_R"]).sum()),
        "n_groups": len(wide),
        "k_far": int((far["false_alarm_ratio_Full"] < far["false_alarm_ratio_R"]).sum()),
        "n_far": len(far),
    }
    hit_summary = summary_row(tables, config, "hit_rate")
    if int(hit_summary.groups_first_higher) != counts["k_hit"]:
        raise frames.FrameError("hit-rate count differs from the summary table")
    if int(summary_row(tables, config, "false_alarm_ratio").groups_used) != counts["n_far"]:
        raise frames.FrameError("false-alarm group count differs from the summary table")
    return counts


def draw_events(ax, scores: pd.DataFrame, config: dict) -> list[dict]:
    learner = config["learners"]["primary"]
    wide = pairs(scores)
    records = []
    for group, row in wide.iterrows():
        points = {}
        for model in MODELS:
            far = row[f"false_alarm_ratio_{model}"]
            x = UNDEFINED_X if np.isnan(far) else far
            points[model] = (x, row[f"hit_rate_{model}"])
            records.append(
                {
                    "panel": "a",
                    "learner": learner,
                    "cv_group": group,
                    "model": model,
                    "hit_rate": row[f"hit_rate_{model}"],
                    "false_alarm_ratio": far,
                    "source_file": "e3/ext_e3_scores.csv",
                }
            )
        ax.annotate(
            "",
            xy=points["Full"],
            xytext=points["R"],
            arrowprops={
                "arrowstyle": "-|>",
                "color": config["palette"]["ink_secondary"],
                "linewidth": 0.6,
                "shrinkA": 3,
                "shrinkB": 3,
            },
        )
        for model in MODELS:
            ax.plot(
                *points[model],
                clip_on=False,
                **style.marker_style(config, model, learner, "summary"),
            )
    ax.set_xlim(UNDEFINED_X - 0.03, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([UNDEFINED_X, 0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels([UNDEFINED_LABEL, "0", "0.25", "0.5", "0.75", "1"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.axvline(0, color=config["palette"]["grid"], linewidth=0.6)
    ax.set_xlabel("false-alarm ratio (lower is better)")
    ax.set_ylabel("hit rate (higher is better)")
    ax.grid(True)
    ax.set_axisbelow(True)
    return records


def build_events(tables: dict, config: dict, repo_root) -> output.FigureSpec:
    settings = config["m9"]
    learner = config["learners"]["primary"]
    learner_name = frames.display(config, "learners", learner)
    scores = event_scores(tables, config)
    counts = event_counts(tables, config, scores)
    threshold = text.count(settings["threshold_a"], config)
    message = text.fill(
        settings["messages"]["events"],
        {
            "threshold": threshold,
            "k_hit": str(counts["k_hit"]),
            "n_groups": str(counts["n_groups"]),
            "k_far": str(counts["k_far"]),
            "n_far": str(counts["n_far"]),
            "learner": learner_name,
        },
        config,
    )
    fig = style.new_figure(config, settings["width"], settings["height_a_mm"])
    width_mm = config["sizes_mm"][settings["width"]]
    top = settings["height_a_mm"] - panels.takeaway_height_mm([message], config, width_mm) - 4
    ax = style.axes_mm(fig, 16, 12, 66, top - 12)
    records = draw_events(ax, scores, config)
    panels.takeaway(fig, [message], config)
    _, not_evaluable = event_groups(tables, config)
    undefined = int((scores["false_alarm_ratio_not_defined_seeds"] > 0).sum())
    note = settings["undefined_note"] if undefined else settings["undefined_none"]
    hit = summary_row(tables, config, "hit_rate")
    far = summary_row(tables, config, "false_alarm_ratio")
    body = text.fill(
        settings["caption_a"],
        {
            **rule_numbers(config, repo_root),
            "threshold": threshold,
            "learner": learner_name,
            "n_groups": str(counts["n_groups"]),
            "not_evaluable": ", ".join(
                frames.display(config, "groups", group)
                for group in frames.group_order(config, not_evaluable)
            )
            or "none",
            "macro_hit_full": text.number(hit.macro_first, "hit_rate", config),
            "macro_hit_r": text.number(hit.macro_second, "hit_rate", config),
            "macro_far_full": text.number(far.macro_first, "false_alarm_ratio", config),
            "macro_far_r": text.number(far.macro_second, "false_alarm_ratio", config),
            "undefined_note": text.fill(note, {"n_undefined": str(undefined)}, config),
        },
        config,
    )
    return output.FigureSpec(
        name=settings["name_a"],
        figure=fig,
        width_key=settings["width"],
        messages=[message],
        caption=text.caption([message, body], ["e3"], config),
        source=pd.DataFrame(records),
        sources=["e3"],
        input_groups=set(scores["cv_group"]),
        plotted_groups=set(pairs(scores).index),
        series={"a": MODELS},
    )


def coverage_rows(tables: dict, config: dict, target: str) -> pd.DataFrame:
    return frames.select(
        tables["coverage"],
        target=target,
        learner=config["learners"]["primary"],
        method=config["m9"]["method_b"],
        feature_set=MODELS,
    )


def width_rows(tables: dict, config: dict, target: str) -> pd.DataFrame:
    return frames.select(
        tables["width"],
        target=target,
        learner=config["learners"]["primary"],
        method=config["m9"]["method_b"],
    )


def level_rows(frame: pd.DataFrame, level: float) -> pd.DataFrame:
    return frame[[frames.same_level(value, level) for value in frame["level"]]]


def draw_coverage_block(axes, tables, config, target, y0) -> tuple[list, list, list]:
    learner = config["learners"]["primary"]
    levels = config["m9"]["levels_b"]
    coverage = coverage_rows(tables, config, target)
    widths = width_rows(tables, config, target)
    groups = frames.group_order(config, coverage["cv_group"])
    positions = {group: y0 - index for index, group in enumerate(groups)}
    pooled_y = y0 - len(groups) - 0.3
    records = []
    for column, level in enumerate(levels):
        ax = axes[column]
        rows = level_rows(coverage, level)
        for row in rows.itertuples():
            ax.plot(
                row.coverage,
                positions[row.cv_group],
                **style.marker_style(config, row.feature_set, learner, "group_point"),
            )
            records.append(
                {
                    "panel": "b",
                    "target": target,
                    "learner": learner,
                    "cv_group": row.cv_group,
                    "model": row.feature_set,
                    "level": float(row.level),
                    "coverage": row.coverage,
                    "test_rows": int(row.test_rows),
                    "source_file": "e4/ext_e4_coverage.csv",
                }
            )
        ax.axvline(
            level,
            color=config["palette"]["reference_line"],
            linestyle="--",
            linewidth=config["lines_pt"]["reference"],
        )
        width_ax = axes[len(levels) + column]
        level_widths = level_rows(widths, level)
        for row in level_widths.itertuples():
            y = pooled_y if row.cv_group == POOLED else positions[row.cv_group]
            marks = style.marker_style(config, "Full", learner, "group_point")
            if row.cv_group == POOLED:
                marks |= {
                    "marker": "D",
                    "markerfacecolor": config["palette"]["ink"],
                    "markeredgecolor": config["palette"]["ink"],
                    "markersize": config["markers_pt"]["summary"],
                }
            width_ax.plot(row.width_ratio_Full_over_R, y, **marks)
            records.append(
                {
                    "panel": "b",
                    "target": target,
                    "learner": learner,
                    "cv_group": row.cv_group,
                    "model": "Full_over_R",
                    "level": float(row.level),
                    "width_ratio": row.width_ratio_Full_over_R,
                    "source_file": "e4/ext_e4_width.csv",
                }
            )
    labels = [frames.display(config, "groups", group) for group in groups] + ["pooled"]
    return [*positions.values(), pooled_y], labels, records


def build_coverage(tables: dict, config: dict, repo_root) -> output.FigureSpec:
    settings = config["m9"]
    learner = config["learners"]["primary"]
    learner_name = frames.display(config, "learners", learner)
    message = coverage_message(tables, config, learner_name)
    height = settings["height_b_mm"]
    fig = style.new_figure(config, settings["width"], height)
    width_mm = config["sizes_mm"][settings["width"]]
    top = height - panels.takeaway_height_mm([message], config, width_mm) - 10
    levels = settings["levels_b"]
    lefts = [32, 45, 61, 74]
    axes = [style.axes_mm(fig, left, 14, 11.5, top - 14) for left in lefts]
    y = 0.0
    ticks = []
    labels = []
    records = []
    plotted = set()
    for target in config["targets"]["order"]:
        positions, names, block = draw_coverage_block(axes, tables, config, target, y)
        ticks += [y + 0.9]
        labels += [frames.display(config, "targets", target)]
        ticks += positions
        labels += names
        records += block
        plotted |= {record["cv_group"] for record in block if "coverage" in record}
        y = min(positions) - 2.2
    for index, ax in enumerate(axes):
        ax.set_ylim(y + 1.5, 1.6)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        if index < len(levels):
            ax.set_xlim(0, 1.05)
            ax.set_xticks([0, 0.5, 1])
            ax.set_xticklabels(["0", "0.5", "1"])
            ax.set_title(f"coverage\n{frames.level_text(levels[index])}", fontsize=7)
        else:
            values = [r["width_ratio"] for r in records if "width_ratio" in r]
            limits = (min(values) / 1.3, max(max(values) * 1.3, 1.3))
            panels.set_ratio_axis(ax, limits, config, "")
            ax.set_title(
                f"width ratio\n{frames.level_text(levels[index - len(levels)])}", fontsize=7
            )
        if index == 0:
            panels.row_labels(ax, ticks, labels, config)
            for tick in ax.get_yticklabels():
                if tick.get_text() in [
                    frames.display(config, "targets", t) for t in config["targets"]["order"]
                ]:
                    tick.set_fontweight("bold")
        else:
            panels.row_labels(ax, [], [], config)
    panels.takeaway(fig, [message], config)
    body = text.fill(
        settings["caption_b"],
        {
            **rule_numbers(config, repo_root),
            "learner": learner_name,
            "unit_t": config["units"]["turbidity"]["model_scale"],
            "unit_d": config["units"]["dissolved_oxygen"]["model_scale"],
        },
        config,
    )
    input_groups = set()
    for target in config["targets"]["order"]:
        input_groups |= set(coverage_rows(tables, config, target)["cv_group"])
    return output.FigureSpec(
        name=settings["name_b"],
        figure=fig,
        width_key=settings["width"],
        messages=[message],
        caption=text.caption([message, body], ["e4"], config),
        source=pd.DataFrame(records),
        sources=["e4"],
        input_groups=input_groups,
        plotted_groups=plotted,
        series={"coverage": MODELS, "width": ["Full"]},
    )


def coverage_message(tables: dict, config: dict, learner_name: str) -> str:
    settings = config["m9"]
    learner = config["learners"]["primary"]
    level = settings["levels_b"][0]
    turbidity, oxygen = config["targets"]["order"]

    def pooled(target: str, feature_set: str) -> str:
        rows = frames.select(
            tables["e4_summary"],
            target=target,
            learner=learner,
            method=settings["method_b"],
            feature_set=feature_set,
        )
        row = level_rows(rows, level)
        if len(row) != 1:
            raise frames.FrameError("expected one pooled coverage row")
        return text.number(row.iloc[0].pooled_coverage, "coverage", config)

    def width(target: str) -> str:
        rows = level_rows(width_rows(tables, config, target), level)
        row = frames.one_row(rows, cv_group=POOLED)
        return text.number(row.width_ratio_Full_over_R, "width_ratio", config)

    return text.fill(
        settings["messages"]["coverage"],
        {
            "level": frames.level_text(level),
            "coverage_full_t": pooled(turbidity, "Full"),
            "coverage_r_t": pooled(turbidity, "R"),
            "coverage_full_d": pooled(oxygen, "Full"),
            "coverage_r_d": pooled(oxygen, "R"),
            "width_t": width(turbidity),
            "width_d": width(oxygen),
            "learner": learner_name,
        },
        config,
    )


def build(guard, config: dict) -> list[output.FigureSpec]:
    tables = load(guard)
    return [
        build_events(tables, config, guard.repo_root),
        build_coverage(tables, config, guard.repo_root),
    ]
