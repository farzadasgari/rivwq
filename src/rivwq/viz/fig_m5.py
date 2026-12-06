from __future__ import annotations

import math

import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import gaussian_kde

from rivwq.viz import colour, frames, output, predictions, style, text

SOURCES = ["headline", "headline_predictions"]
SETS = ["R", "Full"]


def load(guard, config: dict) -> dict:
    learner = config["learners"]["primary"]
    comparisons = guard.csv("headline", "comparisons.csv")
    folds = guard.csv("headline", "fold_scores.csv")
    run = predictions.run_inputs()
    table = predictions.checked_table_path(guard, config)
    raw = predictions.observed_raw(table, run)
    rows = {}
    for target in config["targets"]["order"]:
        groups = sorted(
            frames.select(folds, model="Full", reference="R", target=target, learner=learner)[
                "cv_group"
            ]
        )
        found = predictions.target_rows(guard, config, target, learner, SETS, groups, run)
        rows[target] = predictions.with_observed(found, raw, target, run)
    return {"comparisons": comparisons, "folds": folds, "rows": rows}


def axis_limits(rows: pd.DataFrame, config: dict) -> tuple[float, float]:
    values = np.concatenate([rows[predictions.PREDICTION], rows[predictions.OBSERVED]])
    pad = config["m5"]["limit_pad"] * (values.max() - values.min())
    return float(values.min() - pad), float(values.max() + pad)


def log_ticks(limits: tuple[float, float]) -> list[float]:
    low, high = math.ceil(limits[0]), math.floor(limits[1])
    return [float(value) for value in range(low, high + 1)]


def linear_ticks(limits: tuple[float, float], step: float) -> list[float]:
    first = math.ceil(limits[0] / step) * step
    return [round(value, 6) for value in np.arange(first, limits[1] + 1e-9, step)]


def tick_values(target: str, limits, config: dict) -> tuple[list[float], list[str]]:
    if config["m5"]["log_targets"].get(target, False):
        ticks = log_ticks(limits)
        return ticks, [text.tick(10**value) for value in ticks]
    ticks = linear_ticks(limits, config["m5"]["linear_tick_step"][target])
    return ticks, [text.tick(value) for value in ticks]


def unit_label(target: str, config: dict) -> str:
    return config["units"][target]["label"]


def hex_records(collection, target: str, set_name: str) -> list[dict]:
    centres = collection.get_offsets()
    counts = collection.get_array()
    return [
        {
            "panel": f"{target}_{set_name}",
            "target": target,
            "model": set_name,
            "kind": "hexagon",
            "x_model_scale": float(x),
            "y_model_scale": float(y),
            "count": int(count),
        }
        for (x, y), count in zip(centres, counts, strict=True)
    ]


def histogram_records(counts, edges, target: str, set_name: str, axis: str) -> list[dict]:
    return [
        {
            "panel": f"{target}_{set_name}",
            "target": target,
            "model": set_name,
            "kind": f"histogram_{axis}",
            "bin_lower_model_scale": float(edges[index]),
            "bin_upper_model_scale": float(edges[index + 1]),
            "count": int(count),
        }
        for index, count in enumerate(counts)
    ]


def histogram(values, limits, config: dict) -> tuple[np.ndarray, np.ndarray]:
    bins = np.linspace(limits[0], limits[1], config["m5"]["histogram_bins"] + 1)
    return np.histogram(values, bins=bins)


def histogram_area(counts, edges) -> float:
    return float(np.sum(counts * np.diff(edges)))


def kde_curve(values, limits, counts, edges, config: dict) -> tuple[np.ndarray, np.ndarray]:
    density = gaussian_kde(np.asarray(values, dtype=float), bw_method=config["m5"]["kde_bandwidth"])
    grid = np.linspace(limits[0], limits[1], config["m5"]["kde_points"])
    shape = density(grid)
    return grid, shape * histogram_area(counts, edges) / float(np.trapezoid(shape, grid))


def area_ratio(counts, edges, grid, curve) -> float:
    return float(np.trapezoid(curve, grid)) / histogram_area(counts, edges)


def assert_areas_agree(counts, edges, grid, curve, config: dict) -> float:
    ratio = area_ratio(counts, edges, grid, curve)
    if abs(ratio - 1) > config["m5"]["kde_area_tolerance"]:
        raise frames.FrameError("the observed density and the histogram differ in area")
    return ratio


def draw_marginal(ax, predicted, observed, limits, config: dict, colours: tuple) -> dict:
    counts, edges = histogram(predicted, limits, config)
    grid, curve = kde_curve(observed, limits, counts, edges, config)
    ratio = assert_areas_agree(counts, edges, grid, curve, config)
    fill, edge = colours
    ax.stairs(counts, edges, fill=True, color=fill, linewidth=0, zorder=1)
    ax.stairs(
        counts, edges, fill=False, color=edge, linewidth=config["lines_pt"]["minimum"], zorder=2
    )
    ax.plot(
        grid,
        curve,
        color=config["m5"]["observed_line"],
        linewidth=config["lines_pt"]["minimum"],
        zorder=3,
    )
    ax.set_xlim(*limits)
    ax.set_axis_off()
    return {"counts": counts, "edges": edges, "grid": grid, "curve": curve, "area_ratio": ratio}


def draw_threshold(ax, target: str, limits, config: dict) -> None:
    level = config["m5"]["threshold_fnu"].get(target)
    if level is None:
        return
    value = math.log10(level)
    if not limits[0] < value < limits[1]:
        return
    for draw_line in (ax.axhline, ax.axvline):
        draw_line(
            value,
            color=config["palette"]["reference_line"],
            linestyle="--",
            linewidth=config["lines_pt"]["reference"],
            zorder=3,
        )
    ax.text(
        limits[0] + config["m5"]["threshold_label_dx"] * (limits[1] - limits[0]),
        value + config["m5"]["threshold_label_dy"] * (limits[1] - limits[0]),
        text.fill(config["m5"]["threshold_label"], {"level": text.count(level, config)}, config),
        ha="left",
        va="bottom",
        color=config["palette"]["ink"],
        zorder=4,
    )


def density_records(marginal: dict, target: str, set_name: str) -> list[dict]:
    return [
        {
            "panel": f"{target}_{set_name}",
            "target": target,
            "model": set_name,
            "kind": "observed_density",
            "x_model_scale": float(x),
            "density_scaled": float(y),
            "area_ratio_to_histogram": marginal["area_ratio"],
        }
        for x, y in zip(marginal["grid"], marginal["curve"], strict=True)
    ]


def share_marginal_heights(marginals: list, config: dict) -> None:
    top = max(max(found["counts"].max(), found["curve"].max()) for _, found in marginals)
    for ax, _ in marginals:
        ax.set_ylim(0, top * config["m5"]["marginal_headroom"])


def draw_key(fig, config: dict) -> None:
    layout = config["m5"]["layout"]
    width_mm, height_mm = style.figure_mm(fig)
    fig.text(
        layout["key_x_mm"] / width_mm,
        1 - layout["key_top_mm"] / height_mm,
        config["m5"]["marginal_key"],
        ha="left",
        va="top",
    )


def draw_panel(fig, rows, target, set_name, left, top, limits, norm, cmap, config):
    layout = config["m5"]["layout"]
    size = layout["panel_mm"]
    margin = layout["marginal_mm"]
    gap = layout["marginal_gap_mm"]
    ax = style.axes_top_mm(fig, left, top, size, size)
    chosen = rows[rows["set_name"] == set_name]
    collection = ax.hexbin(
        chosen[predictions.PREDICTION],
        chosen[predictions.OBSERVED],
        gridsize=config["m5"]["gridsize"],
        extent=(*limits, *limits),
        mincnt=1,
        cmap=cmap,
        norm=norm,
        linewidths=0,
        edgecolors="none",
        rasterized=True,
        zorder=2,
    )
    ax.plot(
        limits,
        limits,
        color=config["palette"]["ink"],
        linewidth=config["lines_pt"]["reference"],
        zorder=3,
    )
    draw_threshold(ax, target, limits, config)
    ax.set_xlim(*limits)
    ax.set_ylim(*limits)
    ax.set_aspect("equal", adjustable="box")
    ticks, labels = tick_values(target, limits, config)
    ax.xaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(ticker.FixedFormatter(labels))
    ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(ticker.FixedFormatter(labels))
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    name = frames.display(config, "targets", target)
    ax.set_xlabel(
        text.fill(
            config["m5"]["axis_x"], {"target": name, "unit": unit_label(target, config)}, config
        )
    )
    top_ax = style.axes_top_mm(fig, left, top - margin - gap, size, margin)
    spec = style.set_spec(config, set_name)
    marginal = draw_marginal(
        top_ax,
        chosen[predictions.PREDICTION],
        chosen[predictions.OBSERVED],
        limits,
        config,
        (spec["tint"], spec["colour"]),
    )
    records = hex_records(collection, target, set_name)
    records += histogram_records(
        marginal["counts"], marginal["edges"], target, set_name, "predicted"
    )
    records += density_records(marginal, target, set_name)
    return ax, collection, records, (top_ax, marginal)


def gains(tables: dict, config: dict) -> dict:
    learner = config["learners"]["primary"]
    found = {}
    for target in config["targets"]["order"]:
        row = frames.one_row(
            tables["comparisons"], target=target, learner=learner, comparison="Full_vs_R"
        )
        frames.assert_gain_matches(row.mean_delta, row.gain, f"m5 {target}")
        found[target] = float(row.gain)
    return found


def title_text(tables: dict, config: dict) -> str:
    turbidity, oxygen = config["targets"]["order"]
    found = gains(tables, config)
    rows = tables["rows"]
    return text.fill(
        config["m5"]["title"],
        {
            "n_t": text.count(rows[turbidity][predictions.ROW_INDEX].nunique(), config),
            "n_d": text.count(rows[oxygen][predictions.ROW_INDEX].nunique(), config),
            "gain_t": text.number(found[turbidity], "gain", config),
            "gain_d": text.number(found[oxygen], "gain", config),
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
        },
        config,
    )


def legend_text(title: str, tables: dict, config: dict) -> str:
    turbidity, oxygen = config["targets"]["order"]
    rows = tables["rows"]
    body = text.fill(
        config["m5"]["legend"],
        {
            "g_t": str(rows[turbidity][predictions.GROUP].nunique()),
            "g_d": str(rows[oxygen][predictions.GROUP].nunique()),
            "level": text.count(config["m5"]["threshold_fnu"][turbidity], config),
            "unit_d": config["units"][oxygen]["raw"],
        },
        config,
    )
    return text.legend(title, [body], "m5", config)


def draw_colour_bar(fig, collection, top: float, config: dict) -> None:
    layout = config["m5"]["layout"]
    ax = style.axes_top_mm(
        fig,
        layout["bar_left_mm"],
        top + layout["bar_offset_mm"],
        layout["bar_width_mm"],
        layout["bar_height_mm"],
    )
    bar = fig.colorbar(collection, cax=ax)
    bar.outline.set_visible(False)
    norm = collection.norm
    ticks = [value for value in config["m5"]["bar_ticks"] if norm.vmin <= value <= norm.vmax]
    bar.set_ticks(ticks)
    bar.set_ticklabels([text.count(value, config) for value in ticks])
    bar.ax.minorticks_off()
    width_mm, height_mm = style.figure_mm(fig)
    fig.text(
        layout["bar_left_mm"] / width_mm,
        1 - (top + layout["bar_offset_mm"] - layout["bar_label_gap_mm"]) / height_mm,
        config["m5"]["bar_label"],
        ha="left",
        va="bottom",
    )


def draw(tables: dict, config: dict) -> output.FigureSpec:
    settings_m5 = config["m5"]
    layout = settings_m5["layout"]
    title = title_text(tables, config)
    fig = style.new_figure(config, settings_m5["width"], settings_m5["height_mm"])
    width_mm, height_mm = style.figure_mm(fig)
    cmap = colour.sequential_map(config)
    records = []
    for row_index, target in enumerate(config["targets"]["order"]):
        rows = tables["rows"][target]
        limits = axis_limits(rows, config)
        top = layout["row_tops_mm"][row_index]
        provisional = LogNorm(vmin=1, vmax=1)
        drawn = []
        marginals = []
        for column, set_name in enumerate(SETS):
            ax, collection, found, marginal = draw_panel(
                fig,
                rows,
                target,
                set_name,
                layout["panel_lefts_mm"][column],
                top,
                limits,
                provisional,
                cmap,
                config,
            )
            drawn.append((ax, collection))
            marginals.append(marginal)
            records += found
        share_marginal_heights(marginals, config)
        vmax = max(float(collection.get_array().max()) for _, collection in drawn)
        norm = LogNorm(vmin=1, vmax=vmax)
        for _, collection in drawn:
            collection.set_norm(norm)
        name = frames.display(config, "targets", target)
        drawn[0][0].set_ylabel(
            text.fill(
                settings_m5["axis_y"], {"target": name, "unit": unit_label(target, config)}, config
            )
        )
        draw_colour_bar(fig, drawn[-1][1], top, config)
        style.letter_at(
            fig,
            layout["letter_x_mm"],
            top - layout["marginal_mm"] - layout["marginal_gap_mm"],
            "ab"[row_index],
            config,
        )
    for column, set_name in enumerate(SETS):
        fig.text(
            (layout["panel_lefts_mm"][column] + layout["panel_mm"] / 2) / width_mm,
            1 - layout["column_title_top_mm"] / height_mm,
            frames.display(config, "sets", set_name),
            ha="center",
            va="top",
            color=style.set_spec(config, set_name)["colour"]
            if set_name == "Full"
            else config["palette"]["ink"],
        )
    draw_key(fig, config)
    groups = set()
    for rows in tables["rows"].values():
        groups |= set(rows[predictions.GROUP])
    input_groups = set(
        frames.select(
            tables["folds"],
            model="Full",
            reference="R",
            learner=config["learners"]["primary"],
            target=config["targets"]["order"],
        )["cv_group"]
    )
    return output.FigureSpec(
        name=settings_m5["name"],
        figure=fig,
        width_key=settings_m5["width"],
        title=title,
        legend=legend_text(title, tables, config),
        source=pd.DataFrame(records),
        sources=SOURCES,
        input_groups=input_groups,
        plotted_groups=groups,
        series={},
        status=text.figure_status("m5", config),
        notes={
            "rows": {
                target: int(rows[predictions.ROW_INDEX].nunique())
                for target, rows in tables["rows"].items()
            }
        },
    )


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard, config), config)
