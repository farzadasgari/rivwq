from __future__ import annotations

import math

import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import yaml

from rivwq.viz import frames, output, panels, settings, style, text

SOURCES = ["e3", "e4", "headline"]
POOLED = "pooled"
MODELS = ["R", "Full"]
METRICS = ["hit_rate", "false_alarm_ratio"]
PANELS = {"turbidity": "b", "dissolved_oxygen": "c"}
E4_SOURCES = ("e4/ext_e4_coverage.csv", "e4/ext_e4_summary.csv")
POOLED_ZORDER = 6


def load(guard) -> dict:
    return {
        "events": guard.csv("e3", "ext_e3_events.csv"),
        "scores": guard.csv("e3", "ext_e3_scores.csv"),
        "summary": guard.csv("e3", "ext_e3_summary.csv"),
        "coverage": guard.csv("e4", "ext_e4_coverage.csv"),
        "e4_summary": guard.csv("e4", "ext_e4_summary.csv"),
        "folds": guard.csv("headline", "fold_scores.csv"),
    }


def rule_numbers(config: dict) -> dict:
    files = config["m9"]["rule_files"]
    root = settings.REPO_ROOT
    extension = yaml.safe_load((root / files["extension"]).read_text(encoding="utf-8"))
    validation = yaml.safe_load((root / files["validation"]).read_text(encoding="utf-8"))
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
    settings_m9 = config["m9"]
    rows = frames.select(
        tables["events"], target=settings_m9["target_a"], threshold=settings_m9["threshold_a"]
    )
    evaluable = sorted(rows[rows["evaluable"].astype(bool)]["cv_group"])
    not_evaluable = sorted(rows[~rows["evaluable"].astype(bool)]["cv_group"])
    return evaluable, not_evaluable


def event_scores(tables: dict, config: dict) -> pd.DataFrame:
    settings_m9 = config["m9"]
    scores = frames.select(
        tables["scores"],
        target=settings_m9["target_a"],
        threshold=settings_m9["threshold_a"],
        learner=config["learners"]["primary"],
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
    settings_m9 = config["m9"]
    return frames.one_row(
        tables["summary"],
        target=settings_m9["target_a"],
        threshold=settings_m9["threshold_a"],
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
    if int(summary_row(tables, config, "hit_rate").groups_first_higher) != counts["k_hit"]:
        raise frames.FrameError("hit-rate count differs from the summary table")
    if int(summary_row(tables, config, "false_alarm_ratio").groups_used) != counts["n_far"]:
        raise frames.FrameError("false-alarm group count differs from the summary table")
    return counts


def seed_count(scores: pd.DataFrame) -> int:
    totals = set(scores["hit_rate_seeds_averaged"] + scores["hit_rate_not_defined_seeds"])
    totals |= set(
        scores["false_alarm_ratio_seeds_averaged"] + scores["false_alarm_ratio_not_defined_seeds"]
    )
    if len(totals) != 1:
        raise frames.FrameError("the number of learner seeds differs between rows")
    return int(totals.pop())


def undefined_counts(scores: pd.DataFrame) -> dict:
    some = scores["false_alarm_ratio_not_defined_seeds"] > 0
    undefined = scores["false_alarm_ratio"].isna()
    return {
        "n_rows": len(scores),
        "n_partial": int((some & ~undefined).sum()),
        "n_none": int(undefined.sum()),
    }


def undefined_rows(scores: pd.DataFrame, config: dict) -> dict:
    rows = scores[scores["false_alarm_ratio"].isna()]
    models = sorted(set(rows["model"]))
    if len(models) > 1:
        raise frames.FrameError("undefined false-alarm ratios for more than one model")
    groups = frames.group_order(config, rows["cv_group"])
    return {
        "model": models[0],
        "groups": group_list([frames.display(config, "groups", group) for group in groups]),
    }


def undefined_note(scores: pd.DataFrame, config: dict) -> str:
    settings_m9 = config["m9"]
    counts = undefined_counts(scores)
    if counts["n_none"]:
        sentences = [
            text.fill(settings_m9["undefined_marker"], undefined_rows(scores, config), config)
        ]
        if counts["n_partial"]:
            sentences.append(settings_m9["undefined_elsewhere"])
        return " ".join(sentences)
    if counts["n_partial"]:
        return settings_m9["undefined_some"]
    return settings_m9["undefined_none"]


def group_list(names: list[str]) -> str:
    shown = [f"the {name} group" if " and " in name else name for name in names]
    if len(shown) < 2:
        return "".join(shown)
    return ", ".join(shown[:-1]) + " and " + shown[-1]


def ring(ax, offsets: list) -> list:
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return [(fx * (x1 - x0), fy * (y1 - y0), align) for fx, fy, align in offsets]


def arrow_long_enough(ax, start, end, config: dict) -> bool:
    first, second = ax.transData.transform([start, end])
    length_mm = float(np.hypot(*(second - first))) / ax.figure.dpi * style.MM_PER_INCH
    return length_mm >= config["m9"]["min_arrow_mm"]


def group_arrow(ax, start, end, config: dict, gid: str, pooled: bool = False) -> None:
    if not arrow_long_enough(ax, start, end, config):
        return
    colour = config["arrows"]["colour"] if pooled else config["arrows"]["quiet_colour"]
    arrow = panels.change_arrow(ax, start, end, config, colour, zorder=5 if pooled else 2)
    arrow.set_gid(gid)


def event_order(tables: dict, config: dict, groups) -> list[str]:
    folds = frames.select(
        tables["folds"],
        model="Full",
        reference="R",
        target=config["m9"]["order_target"],
        learner=config["learners"]["primary"],
    )
    names = folds["cv_group"].map(lambda group: frames.display(config, "groups", group).lower())
    ordered = list(folds.assign(name=names).sort_values(["delta", "name"])["cv_group"])
    missing = sorted(set(groups) - set(ordered))
    if missing:
        raise frames.FrameError(f"evaluable groups without a headline score: {missing}")
    return [group for group in ordered if group in set(groups)]


def mean_values(tables: dict, config: dict) -> dict:
    found = {}
    for metric in METRICS:
        row = summary_row(tables, config, metric)
        if (row["first"], row["second"]) != ("Full", "R"):
            raise frames.FrameError("the summary row does not compare Full with R")
        found[metric] = {"Full": float(row.macro_first), "R": float(row.macro_second)}
    return found


def event_x(value: float, config: dict) -> float:
    return config["m9"]["layout"]["undefined_x"] if np.isnan(value) else float(value)


def draw_event_row(axes: dict, values: dict, y: float, config: dict, gid: str, mean: bool):
    learner = config["learners"]["primary"]
    for metric, ax in axes.items():
        points = {model: (event_x(values[metric][model], config), y) for model in MODELS}
        if all(np.isfinite(values[metric][model]) for model in MODELS):
            group_arrow(ax, points["R"], points["Full"], config, f"{gid}:{metric}", pooled=mean)
        for model in MODELS:
            ax.plot(
                *points[model], zorder=3, **style.marker_style(config, model, learner, "summary")
            )


def mean_text(ax, values: dict, y: float, config: dict) -> None:
    shown = text.fill(
        config["m9"]["mean_values"],
        {
            "r": text.number(values["R"], "hit_rate", config),
            "full": text.number(values["Full"], "hit_rate", config),
        },
        config,
    )
    ax.text(0.5, y, shown, ha="center", va="center", color=config["palette"]["ink"])


def event_axis(ax, metric: str, any_undefined: bool, config: dict) -> None:
    settings_m9 = config["m9"]
    undefined_x = settings_m9["layout"]["undefined_x"]
    ticks = settings_m9["event_ticks"]
    pad = settings_m9["layout"]["event_pad"]
    if metric == "false_alarm_ratio" and any_undefined:
        ax.set_xlim(undefined_x - pad, 1 + pad)
        ax.set_xticks([undefined_x, *ticks])
        ax.set_xticklabels([settings_m9["undefined_label"], *[text.tick(tick) for tick in ticks]])
        ax.axvline(
            undefined_x / 2,
            color=config["palette"]["separator"],
            linewidth=config["lines_pt"]["minimum"],
        )
    else:
        ax.set_xlim(-pad, 1 + pad)
        panels.plain_ticks(ax, "x", ticks)
    ax.set_xlabel(settings_m9["axis_names"][metric])
    ax.grid(axis="x")
    ax.set_axisbelow(True)


def draw_events(axes: dict, tables: dict, scores: pd.DataFrame, config: dict) -> list[dict]:
    layout = config["m9"]["layout"]
    learner = config["learners"]["primary"]
    wide = pairs(scores)
    order = event_order(tables, config, wide.index)
    records = []
    for y, group in enumerate(order):
        row = wide.loc[group]
        values = {
            metric: {model: row[f"{metric}_{model}"] for model in MODELS} for metric in METRICS
        }
        draw_event_row(axes, values, y, config, f"arrow:a:{group}", mean=False)
        for model in MODELS:
            records.append(
                {
                    "panel": "a",
                    "learner": learner,
                    "cv_group": group,
                    "row": y,
                    "model": model,
                    "hit_rate": values["hit_rate"][model],
                    "false_alarm_ratio": values["false_alarm_ratio"][model],
                    "plotted_false_alarm_x": event_x(values["false_alarm_ratio"][model], config),
                    "source_file": "e3/ext_e3_scores.csv",
                }
            )
    means = mean_values(tables, config)
    mean_y = len(order) - 1 + layout["mean_gap"]
    draw_event_row(axes, means, mean_y, config, "arrow:a:mean", mean=True)
    for metric, ax in axes.items():
        mean_text(ax, means[metric], mean_y + layout["mean_text_dy"], config)
        ax.set_ylim(mean_y + layout["mean_text_dy"] + layout["bottom_pad"], -layout["top_pad"])
        ax.set_yticks([*range(len(order)), mean_y])
        labels = [frames.display(config, "groups", group) for group in order]
        ax.set_yticklabels([*labels, config["m9"]["mean_label"]] if metric == METRICS[0] else [])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        columns = [f"false_alarm_ratio_{model}" for model in MODELS]
        event_axis(ax, metric, bool(wide[columns].isna().to_numpy().any()), config)
    for model in MODELS:
        records.append(
            {
                "panel": "a",
                "learner": learner,
                "cv_group": "mean_over_groups",
                "model": model,
                "hit_rate": means["hit_rate"][model],
                "false_alarm_ratio": means["false_alarm_ratio"][model],
                "source_file": "e3/ext_e3_summary.csv",
            }
        )
    return records


def level_rows(frame: pd.DataFrame, level: float) -> pd.DataFrame:
    return frame[[frames.same_level(value, level) for value in frame["level"]]]


def coverage_rows(tables: dict, config: dict, target: str, learner: str) -> pd.DataFrame:
    rows = frames.select(
        tables["coverage"],
        target=target,
        learner=learner,
        method=config["m9"]["method_b"],
        feature_set=MODELS,
    )
    return level_rows(rows, config["m9"]["level_b"])


def pooled_rows(tables: dict, config: dict, target: str, learner: str) -> pd.DataFrame:
    rows = frames.select(
        tables["e4_summary"],
        target=target,
        learner=learner,
        method=config["m9"]["method_b"],
        feature_set=MODELS,
    )
    rows = level_rows(rows, config["m9"]["level_b"])
    if sorted(rows["feature_set"]) != sorted(MODELS):
        raise frames.FrameError(f"{target}: expected one pooled row per model")
    return rows


def pooled_width_ratio(pooled: pd.DataFrame) -> float:
    widths = pooled.set_index("feature_set")["pooled_mean_width"].astype(float)
    return float(widths["Full"] / widths["R"])


def interval_points(
    tables: dict, config: dict, target: str, learner: str, panel: str, sources: tuple[str, str]
) -> pd.DataFrame:
    rows = coverage_rows(tables, config, target, learner)
    if rows[["cv_group", "feature_set"]].duplicated().any():
        raise frames.FrameError(f"{target}: duplicated coverage rows")
    if not np.isfinite(rows[["mean_width", "coverage"]].to_numpy(dtype=float)).all():
        raise frames.FrameError(f"{target}: a coverage or width value is not finite")
    counts = rows.groupby("cv_group")["feature_set"].nunique()
    if (counts != len(MODELS)).any():
        raise frames.FrameError(f"{target}: a river group lacks R or Full")
    records = [
        {
            "panel": panel,
            "target": target,
            "learner": row.learner,
            "cv_group": row.cv_group,
            "model": row.feature_set,
            "level": float(row.level),
            "mean_width": float(row.mean_width),
            "coverage": float(row.coverage),
            "test_rows": int(row.test_rows),
            "source_file": sources[0],
        }
        for row in rows.itertuples()
    ]
    records += [
        {
            "panel": panel,
            "target": target,
            "learner": row.learner,
            "cv_group": POOLED,
            "model": row.feature_set,
            "level": float(row.level),
            "mean_width": float(row.pooled_mean_width),
            "coverage": float(row.pooled_coverage),
            "source_file": sources[1],
        }
        for row in pooled_rows(tables, config, target, learner).itertuples()
    ]
    return pd.DataFrame(records)


def coverage_limits(points: pd.DataFrame, config: dict) -> tuple[float, float]:
    step = config["m9"]["coverage_floor_step"]
    low = min(points["coverage"].min(), config["m9"]["level_b"])
    return math.floor(low / step) * step - step / 4, 1 + step / 4


def coverage_ticks(limits: tuple[float, float], config: dict) -> list[float]:
    step = config["m9"]["coverage_floor_step"]
    first = math.ceil(limits[0] / step)
    last = math.floor(limits[1] / step)
    return [round(index * step, 10) for index in range(first, last + 1)]


def width_ticks(points: pd.DataFrame, config: dict) -> tuple[list[float], float]:
    locator = ticker.MaxNLocator(config["m9"]["width_tick_count"])
    top = float(points["mean_width"].max())
    values = [float(value) for value in locator.tick_values(0, top) if value >= 0]
    return values, max(values[-1], top * 1.04)


def draw_interval_panel(ax, points: pd.DataFrame, target: str, config: dict) -> None:
    settings_m9 = config["m9"]
    learner = str(points["learner"].iloc[0])
    panel = str(points["panel"].iloc[0])
    ticks, right = width_ticks(points, config)
    ax.set_xlim(0, right)
    limits = coverage_limits(points, config)
    ax.set_ylim(*limits)
    panels.plain_ticks(ax, "x", ticks)
    panels.plain_ticks(ax, "y", coverage_ticks(limits, config))
    ax.axhline(
        settings_m9["level_b"],
        color=config["palette"]["reference_line"],
        linestyle="--",
        linewidth=config["lines_pt"]["reference"],
        zorder=1,
    )
    groups = points[points["cv_group"] != POOLED]
    for model in MODELS:
        chosen = groups[groups["model"] == model]
        ax.plot(
            chosen["mean_width"],
            chosen["coverage"],
            zorder=3,
            **style.marker_style(config, model, learner, "group_point_b"),
        )
    pooled = points[points["cv_group"] == POOLED].set_index("model")
    start = (pooled.loc["R", "mean_width"], pooled.loc["R", "coverage"])
    end = (pooled.loc["Full", "mean_width"], pooled.loc["Full", "coverage"])
    group_arrow(ax, start, end, config, f"arrow:{panel}:{POOLED}", pooled=True)
    for model, point in zip(MODELS, (start, end), strict=True):
        panels.outlined_marker(ax, point, model, learner, config, POOLED_ZORDER)
    ax.set_xlabel(
        text.fill(settings_m9["axis_width"], {"unit": settings_m9["width_units"][target]}, config)
    )
    ax.set_ylabel(settings_m9["axis_coverage"])
    ax.set_title(style.capitalised(frames.display(config, "targets", target)), loc="left", pad=3)
    ax.grid(True)
    ax.set_axisbelow(True)


def draw_callout(ax, points: pd.DataFrame, tables: dict, target: str, config) -> None:
    pooled = points[(points["cv_group"] == POOLED) & (points["model"] == "Full")].iloc[0]
    learner = config["learners"]["primary"]
    ratio = pooled_width_ratio(pooled_rows(tables, config, target, learner))
    label = text.fill(
        config["m9"]["callout"], {"ratio": text.number(ratio, "width_ratio", config)}, config
    )
    point = (pooled.mean_width, pooled.coverage)
    found = panels.place_label(
        ax,
        *point,
        label,
        ring(ax, config["m9"]["layout"]["callout_ring"]),
        config["palette"]["ink"],
        [],
    )
    place, align = found.get_position(), found.get_horizontalalignment()
    found.remove()
    panels.callout(ax, point, place, label, config, ha=align)


def pooled_text(tables: dict, config: dict, target: str, feature_set: str) -> str:
    learner = config["learners"]["primary"]
    row = frames.one_row(pooled_rows(tables, config, target, learner), feature_set=feature_set)
    return text.number(row.pooled_coverage, "coverage", config)


def width_text(tables: dict, config: dict, target: str) -> str:
    learner = config["learners"]["primary"]
    ratio = pooled_width_ratio(pooled_rows(tables, config, target, learner))
    return text.number(ratio, "width_ratio", config)


def title_text(counts: dict, config: dict) -> str:
    return text.fill(
        config["m9"]["title"],
        {
            "threshold": text.count(config["m9"]["threshold_a"], config),
            "k_hit": str(counts["k_hit"]),
            "n_groups": str(counts["n_groups"]),
            "k_far": str(counts["k_far"]),
            "n_far": str(counts["n_far"]),
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
        },
        config,
    )


def coverage_sentence(tables: dict, config: dict) -> str:
    turbidity, oxygen = config["targets"]["order"]
    return text.fill(
        config["m9"]["coverage_sentence"],
        {
            "level": frames.level_text(config["m9"]["level_b"]),
            "coverage_full_t": pooled_text(tables, config, turbidity, "Full"),
            "coverage_r_t": pooled_text(tables, config, turbidity, "R"),
            "coverage_full_d": pooled_text(tables, config, oxygen, "Full"),
            "coverage_r_d": pooled_text(tables, config, oxygen, "R"),
            "width_t": width_text(tables, config, turbidity),
            "width_d": width_text(tables, config, oxygen),
        },
        config,
    )


def legend_text(title: str, tables: dict, scores: pd.DataFrame, counts: dict, config) -> str:
    settings_m9 = config["m9"]
    _, not_evaluable = event_groups(tables, config)
    hit = summary_row(tables, config, "hit_rate")
    far = summary_row(tables, config, "false_alarm_ratio")
    body = text.fill(
        settings_m9["legend"],
        {
            **rule_numbers(config),
            "threshold": text.count(settings_m9["threshold_a"], config),
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
            "n_groups": str(counts["n_groups"]),
            "n_far": str(counts["n_far"]),
            "n_seeds": str(seed_count(scores)),
            "not_evaluable": group_list(
                [
                    frames.display(config, "groups", group)
                    for group in frames.group_order(config, not_evaluable)
                ]
            )
            or "none",
            "macro_hit_full": text.number(hit.macro_first, "hit_rate", config),
            "macro_hit_r": text.number(hit.macro_second, "hit_rate", config),
            "macro_far_full": text.number(far.macro_first, "false_alarm_ratio", config),
            "macro_far_r": text.number(far.macro_second, "false_alarm_ratio", config),
            "undefined_note": undefined_note(scores, config),
            "level": frames.level_text(settings_m9["level_b"]),
        },
        config,
    )
    return text.legend(title, [coverage_sentence(tables, config), body], "m9", config)


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings_m9 = config["m9"]
    layout = settings_m9["layout"]
    learner = config["learners"]["primary"]
    scores = event_scores(tables, config)
    counts = event_counts(tables, config, scores)
    title = title_text(counts, config)
    fig = style.new_figure(config, settings_m9["width"], settings_m9["height_mm"])
    event_axes = {
        metric: style.axes_top_mm(fig, *box)
        for metric, box in zip(METRICS, layout["event_boxes_mm"], strict=True)
    }
    records = draw_events(event_axes, tables, scores, config)
    width_mm, height_mm = style.figure_mm(fig)
    fig.text(
        layout["a_title_mm"][0] / width_mm,
        1 - layout["a_title_mm"][1] / height_mm,
        text.fill(
            settings_m9["a_label"],
            {"threshold": text.count(settings_m9["threshold_a"], config)},
            config,
        ),
        ha="left",
        va="top",
    )
    key_x, key_top = layout["a_key_mm"]
    entries = [(style.marker_style(config, model, learner, "summary"), model) for model in MODELS]
    panels.marker_key(fig, key_x, key_top, entries, config)
    interval_frames = []
    for target, box in zip(
        config["targets"]["order"], (layout["b_box_mm"], layout["c_box_mm"]), strict=True
    ):
        points = interval_points(tables, config, target, learner, PANELS[target], E4_SOURCES)
        interval_axes = style.axes_top_mm(fig, *box)
        draw_interval_panel(interval_axes, points, target, config)
        draw_callout(interval_axes, points, tables, target, config)
        interval_frames.append(points)
    for letter, (x, top) in zip("abc", layout["letters_mm"], strict=True):
        style.letter_at(fig, x, top, letter, config)
    intervals = pd.concat(interval_frames, ignore_index=True)
    groups = set(intervals["cv_group"]) - {POOLED}
    return output.FigureSpec(
        name=settings_m9["name"],
        figure=fig,
        width_key=settings_m9["width"],
        title=title,
        legend=legend_text(title, tables, scores, counts, config),
        source=pd.concat([pd.DataFrame(records), intervals], ignore_index=True),
        sources=SOURCES,
        status=text.figure_status("m9", config),
        input_groups=set(scores["cv_group"]) | groups,
        plotted_groups=set(pairs(scores).index) | groups,
        series={"a": MODELS, "b": MODELS, "c": MODELS},
    )


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard), config)
