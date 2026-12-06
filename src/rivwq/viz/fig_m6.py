from __future__ import annotations

import math

import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import yaml

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_inputs as ei
from rivwq.validation import ext_oot_inputs as eo
from rivwq.validation import runner_guards, scoring
from rivwq.validation import splits as sp
from rivwq.viz import frames, maps, output, panels, settings, style, text

SOURCES = ["oot_scoring"]
PRIMARY = "core"
SERIES = ["Full", "R"]
SPACECRAFT = "spacecraft"


def main_scenario(config: dict) -> str:
    settings_m6 = config["m6"]
    extension = yaml.safe_load(
        (settings.REPO_ROOT / settings_m6["rule_file"]).read_text(encoding="utf-8")
    )
    return extension[settings_m6["package"].removesuffix("_oot")]["out_of_time"]["scenario"]


def station_counts(guard, config: dict) -> pd.DataFrame:
    settings_m6 = config["m6"]
    frame = guard.csv_columns(
        "oot_scoring", settings_m6["count_file"], settings_m6["count_columns"]
    )
    frame = frame[frame["scenario"] == main_scenario(config)]
    counts = frame.drop_duplicates()
    if counts[["site_no", "target"]].duplicated().any():
        raise frames.FrameError("a station has more than one out-of-time row count")
    return counts.drop(columns="scenario").reset_index(drop=True)


def primary_groups(stations: pd.DataFrame) -> pd.Series:
    primary = stations[stations["layer"] == PRIMARY]
    return primary.set_index("site_no")["cv_group"]


def ranked(counts: pd.DataFrame, groups: pd.Series, target: str) -> pd.DataFrame:
    rows = counts[(counts["target"] == target) & counts["site_no"].isin(groups.index)].copy()
    rows["cv_group"] = rows["site_no"].map(groups)
    rows["station_number"] = rows["site_no"].astype(int)
    return rows.sort_values(["test_rows", "station_number"], ascending=[False, True])


def select_stations(
    counts: pd.DataFrame, groups: pd.Series, target: str, wanted: int
) -> pd.DataFrame:
    chosen = []
    used = set()
    for row in ranked(counts, groups, target).itertuples():
        if row.cv_group in used:
            continue
        chosen.append(row.Index)
        used.add(row.cv_group)
        if len(chosen) == wanted:
            break
    if len(chosen) < wanted:
        raise frames.FrameError(f"{target}: fewer than {wanted} river groups have test rows")
    rows = ranked(counts, groups, target).loc[chosen]
    return rows.assign(rank=range(1, wanted + 1))[
        ["target", "rank", "site_no", "cv_group", "test_rows"]
    ].reset_index(drop=True)


def selection(guard, config: dict) -> pd.DataFrame:
    counts = station_counts(guard, config)
    groups = primary_groups(maps.station_frame(guard, config))
    return pd.concat(
        [
            select_stations(counts, groups, target, config["m6"]["stations_per_target"])
            for target in config["targets"]["order"]
        ],
        ignore_index=True,
    )


def context() -> ei.Context:
    found, extension = ech.load_all()
    values = ec.assert_config(extension)
    paths = ec.configured_paths(sp.REPO_ROOT, extension, values)
    return ei.Context(paths, None, found, extension, values, ())


def check_lines(config: dict) -> list[str]:
    package = config["m6"]["package"]
    try:
        checked = eo.assert_run(context(), package)
    except (runner_guards.GuardError, FileNotFoundError) as error:
        return [f"FAIL out-of-time run for {package}: {type(error).__name__}"]
    return [
        f"PASS out-of-time run for {package}: hashed {checked['hashed_files']} files and the ledger"
    ]


def spacecraft(ctx: ei.Context, package: str) -> pd.Series:
    path = ctx.paths.oot_run_dir / ctx.values["out_of_time"]["test_rows"]
    with eo.guard(ctx, package):
        frame = pd.read_parquet(path, columns=[sp.ROW_INDEX, SPACECRAFT])
    if not frame[sp.ROW_INDEX].is_unique:
        raise frames.FrameError("the spacecraft read repeats a row index")
    return frame.set_index(sp.ROW_INDEX)[SPACECRAFT].astype(str)


def station_rows(
    rows: pd.DataFrame, predicted: dict, craft: pd.Series, sites: list[str]
) -> pd.DataFrame:
    chosen = rows[rows[sp.SITE].isin(sites)]
    frame = pd.DataFrame(
        {
            "site_no": chosen[sp.SITE].astype(str),
            "date": pd.to_datetime(chosen[sp.DATE]).dt.tz_localize(None).dt.normalize(),
            "approval": chosen[eo.APPROVAL].astype(str),
            "observed": chosen[scoring.OBSERVED].astype(float),
            **{name: values.reindex(chosen.index) for name, values in predicted.items()},
            SPACECRAFT: craft.reindex(chosen.index),
        },
        index=chosen.index,
    )
    if frame[["site_no", "date"]].duplicated().any():
        raise frames.FrameError("a station has two test rows on one overpass date")
    if frame[SPACECRAFT].isna().any():
        raise frames.FrameError("a test row has no spacecraft")
    return frame.sort_values(["site_no", "date"])


def load(guard, config: dict) -> dict:
    chosen = selection(guard, config)
    package = config["m6"]["package"]
    ctx = context()
    if ctx.config[eo.section(package)]["out_of_time"]["scenario"] != main_scenario(config):
        raise frames.FrameError("the wrapper scenario differs from the selection scenario")
    checked = eo.assert_run(ctx, package)
    rows = eo.scenario_rows(ctx, package)
    craft = spacecraft(ctx, package)
    learner = config["learners"]["primary"]
    found = {}
    for target in config["targets"]["order"]:
        target_rows = eo.target_rows(rows, target)
        predicted = {
            name: eo.unit_predictions(ctx, package, target, learner, name, target_rows).mean(axis=1)
            for name in SERIES
        }
        sites = list(chosen[chosen["target"] == target]["site_no"])
        found[target] = station_rows(target_rows, predicted, craft, sites)
    last = max(pd.to_datetime(rows[sp.DATE]).dt.tz_localize(None).dt.normalize())
    return {
        "selection": chosen,
        "rows": found,
        "last_date": last,
        "seeds": len(ctx.seeds()),
        "wording": eo.wording(checked),
    }


def is_log(target: str, config: dict) -> bool:
    return target in config["m6"]["log_targets"]


def value_limits(rows: pd.DataFrame, config: dict) -> tuple[float, float]:
    values = rows[["observed", *SERIES]].to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    low, high = float(values.min()), float(values.max())
    span = high - low if high > low else 1.0
    pad = config["m6"]["limit_pad"] * span
    strip = config["m6"]["strip_fraction"]
    top = high + pad
    bottom = low - pad
    bottom -= strip * (top - bottom) / (1 - strip)
    return bottom, top


def log_ticks(limits: tuple[float, float], mantissas: list[int]) -> list[float]:
    found = []
    for power in range(math.floor(limits[0]), math.ceil(limits[1]) + 1):
        for mantissa in mantissas:
            value = math.log10(mantissa) + power
            if limits[0] <= value <= limits[1]:
                found.append(value)
    return found


def data_floor(limits: tuple[float, float], config: dict) -> float:
    return limits[0] + config["m6"]["strip_fraction"] * (limits[1] - limits[0])


def value_ticks(target: str, limits, config: dict) -> tuple[list[float], list[str]]:
    settings_m6 = config["m6"]
    shown = (data_floor(limits, config), limits[1])
    if is_log(target, config):
        for mantissas in settings_m6["log_mantissas"]:
            ticks = log_ticks(shown, mantissas)
            if len(ticks) <= settings_m6["max_value_ticks"]:
                break
        return ticks, [text.tick(round(10**value, 10)) for value in ticks]
    locator = ticker.MaxNLocator(settings_m6["max_value_ticks"] - 1)
    ticks = [float(value) for value in locator.tick_values(*shown) if shown[0] <= value <= shown[1]]
    return ticks, [text.tick(value) for value in ticks]


def date_ticks(start, end, config: dict) -> tuple[list, list[str]]:
    settings_m6 = config["m6"]
    months = pd.date_range(start, end, freq="MS")
    chosen = [month for month in months if month.month in settings_m6["tick_months"]]
    labels = [
        month.strftime(
            settings_m6["year_format"] if month.month == 1 else settings_m6["month_format"]
        )
        for month in chosen
    ]
    return chosen, labels


def line_style(config: dict, name: str) -> dict:
    spec = config["m6"]["lines"][name]
    return {
        "color": spec["colour"],
        "linewidth": config["lines_pt"][spec["width"]],
        "linestyle": "-",
        "marker": "none",
    }


def observed_style(config: dict, provisional: bool) -> dict:
    ink = config["palette"]["ink"]
    return {
        "marker": "o",
        "markersize": config["m6"]["observed_pt"],
        "markerfacecolor": config["palette"]["surface"] if provisional else ink,
        "markeredgecolor": ink,
        "markeredgewidth": config["markers_pt"]["edge"],
        "linestyle": "none",
    }


def spacecraft_style(config: dict) -> dict:
    return {
        "color": config["m6"]["strip_colour"],
        "linewidth": config["lines_pt"]["minimum"],
        "linestyle": "-",
        "marker": "none",
    }


def segments(rows: pd.DataFrame, max_gap_days: int) -> list[pd.DataFrame]:
    ordered = rows.sort_values("date")
    gaps = ordered["date"].diff() > pd.Timedelta(days=max_gap_days)
    return [part for _, part in ordered.groupby(gaps.cumsum(), sort=True)]


def draw_station(ax, rows: pd.DataFrame, target: str, dates: tuple, config: dict) -> None:
    settings_m6 = config["m6"]
    for part in segments(rows, settings_m6["max_gap_days"]):
        for name in ("R", "Full"):
            ax.plot(
                part["date"],
                part[name],
                zorder=settings_m6["lines"][name]["zorder"],
                **line_style(config, name),
            )
    for provisional in (False, True):
        part = rows[(rows["approval"] == settings_m6["provisional"]) == provisional]
        ax.plot(part["date"], part["observed"], zorder=4, **observed_style(config, provisional))
    marked = rows[rows[SPACECRAFT] == settings_m6["marked_spacecraft"]]["date"]
    strip = ax.get_xaxis_transform()
    for date in marked:
        ax.plot(
            [date, date],
            [0, settings_m6["strip_height"]],
            transform=strip,
            **spacecraft_style(config),
        )
    limits = value_limits(rows, config)
    ax.set_ylim(*limits)
    ticks, labels = value_ticks(target, limits, config)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.set_xlim(*dates)
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def panel_label(row, config: dict) -> str:
    return text.fill(
        config["m6"]["panel_label"],
        {"group": frames.display(config, "groups", row.cv_group), "site": row.site_no},
        config,
    )


def draw_key(fig, config: dict) -> None:
    settings_m6 = config["m6"]
    labels = settings_m6["key_labels"]
    entries = [
        (observed_style(config, False), labels["approved"]),
        (observed_style(config, True), labels["provisional"]),
        (line_style(config, "Full"), "Full"),
        (line_style(config, "R"), "R"),
    ]
    layout = settings_m6["layout"]
    end = panels.marker_key(fig, layout["key_x_mm"], layout["key_top_mm"], entries, config)
    tick = spacecraft_style(config) | {"marker": "|", "linestyle": "none"}
    tick["markersize"] = config["markers_pt"]["seed_tick"]
    tick["markeredgecolor"] = tick.pop("color")
    tick["markeredgewidth"] = tick.pop("linewidth")
    panels.marker_key(fig, end, layout["key_top_mm"], [(tick, labels["spacecraft"])], config)


def draw(data: dict, config: dict) -> output.FigureSpec:
    settings_m6 = config["m6"]
    layout = settings_m6["layout"]
    fig = style.new_figure(config, settings_m6["width"], settings_m6["height_mm"])
    width_mm, height_mm = style.figure_mm(fig)
    start = pd.Timestamp(settings_m6["start_date"])
    pad = pd.Timedelta(days=settings_m6["date_pad_days"])
    dates = (start - pad, data["last_date"] + pad)
    ticks, labels = date_ticks(start, data["last_date"], config)
    letters = iter("abcdef")
    records = []
    for column, target in enumerate(config["targets"]["order"]):
        left = layout["column_lefts_mm"][column]
        fig.text(
            (left + layout["panel_width_mm"] / 2) / width_mm,
            1 - layout["column_title_top_mm"] / height_mm,
            settings_m6["column_titles"][target],
            ha="center",
            va="top",
        )
        chosen = data["selection"][data["selection"]["target"] == target].sort_values("rank")
        for row_index, row in enumerate(chosen.itertuples()):
            top = layout["row_tops_mm"][row_index]
            ax = style.axes_top_mm(
                fig, left, top, layout["panel_width_mm"], layout["panel_height_mm"]
            )
            rows = data["rows"][target]
            rows = rows[rows["site_no"] == row.site_no]
            draw_station(ax, rows, target, dates, config)
            ax.set_xticks(ticks)
            last_row = row_index == len(chosen) - 1
            ax.set_xticklabels(labels if last_row else [])
            ax.set_ylabel(config["units"][target]["label"])
            ax.set_title(panel_label(row, config), loc="left", pad=3)
            style.letter_at(
                fig,
                layout["letter_x_mm"][column],
                top - layout["letter_above_mm"],
                next(letters),
                config,
            )
            records.append(
                rows.assign(
                    panel=target, cv_group=row.cv_group, learner=config["learners"]["primary"]
                )
            )
    draw_key(fig, config)
    title = title_text(data, config)
    plotted = set(data["selection"]["cv_group"])
    return output.FigureSpec(
        name=settings_m6["name"],
        figure=fig,
        width_key=settings_m6["width"],
        title=title,
        legend=legend_text(title, data, config),
        source=pd.concat(records, ignore_index=True),
        sources=SOURCES,
        status=text.figure_status("m6", config),
        input_groups=plotted,
        plotted_groups=plotted,
        series={"lines": SERIES},
        notes={
            "out_of_time_inputs": data.get("wording", ""),
            "stations": list(data["selection"]["site_no"]),
        },
    )


def title_text(data: dict, config: dict) -> str:
    settings_m6 = config["m6"]
    return text.fill(
        settings_m6["title"],
        {
            "start": pd.Timestamp(settings_m6["start_date"]).strftime(
                settings_m6["title_date_format"]
            ),
            "end": data["last_date"].strftime(settings_m6["title_date_format"]),
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
        },
        config,
    )


def legend_text(title: str, data: dict, config: dict) -> str:
    rules = settings.rule_values(config)
    body = text.fill(
        config["m6"]["legend"],
        {
            "train_start": str(rules["train_start"]),
            "train_end": str(rules["train_end"]),
            "learner": frames.display(config, "learners", config["learners"]["primary"]),
            "n_seeds": str(data["seeds"]),
            "unit_t": config["units"]["turbidity"]["model_scale"],
            "unit_d": config["units"]["dissolved_oxygen"]["model_scale"],
            "max_gap_days": str(config["m6"]["max_gap_days"]),
        },
        config,
    )
    return text.legend(title, [body], "m6", config)


def build(guard, config: dict) -> output.FigureSpec:
    return draw(load(guard, config), config)
