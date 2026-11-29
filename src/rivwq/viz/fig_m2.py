from __future__ import annotations

import subprocess

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from rivwq.viz import frames, output, panels, settings, style, text

SOURCES = ["git_tags"]
TAG_FORMAT = "%(refname:short)|%(taggerdate:short)|%(*objectname)%(objectname)"
BOX_GAP_MM = 3.0
DAY_PAD = 0.6


def tag_table(repo_root) -> pd.DataFrame:
    shown = subprocess.run(
        ["git", "for-each-ref", f"--format={TAG_FORMAT}", "refs/tags"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    rows = []
    for line in shown.stdout.splitlines():
        if not line.strip():
            continue
        name, date, objects = line.split("|")
        rows.append({"tag": name, "date": date, "commit": objects[:40]})
    return pd.DataFrame(rows, columns=["tag", "date", "commit"])


def events(tags: pd.DataFrame, config: dict) -> pd.DataFrame:
    configured = config["m2"]["events"]
    unknown = sorted(set(tags["tag"]) - set(configured))
    missing = sorted(set(configured) - set(tags["tag"]))
    if unknown or missing:
        raise frames.FrameError(f"tags and configured events differ: {unknown} {missing}")
    frame = tags.copy()
    frame["event_text"] = [configured[tag]["text"] for tag in frame["tag"]]
    frame["kind"] = [configured[tag]["kind"] for tag in frame["tag"]]
    frame["config_order"] = [list(configured).index(tag) for tag in frame["tag"]]
    frame = frame.sort_values(["date", "config_order"]).reset_index(drop=True)
    frame["event_order"] = range(1, len(frame) + 1)
    return frame.drop(columns="config_order")


def message(frame: pd.DataFrame, config: dict) -> str:
    return text.fill(
        config["m2"]["message"],
        {
            "n_freezes": str(len(frame)),
            "first_date": frame["date"].min(),
            "last_date": frame["date"].max(),
            "n_after": str(int((frame["kind"] == "after").sum())),
        },
        config,
    )


def draw_pipeline(fig, config: dict, bottom: float, height: float) -> None:
    boxes = config["m2"]["pipeline_boxes"]
    width_mm = config["sizes_mm"][config["m2"]["width"]]
    box_width = (width_mm - 12 - BOX_GAP_MM * (len(boxes) - 1)) / len(boxes)
    ax = style.axes_mm(fig, 8, bottom, width_mm - 12, height)
    ax.set_xlim(0, width_mm - 12)
    ax.set_ylim(0, height)
    ax.axis("off")
    for index, label in enumerate(boxes):
        left = index * (box_width + BOX_GAP_MM)
        ax.add_patch(
            FancyBboxPatch(
                (left, 1),
                box_width,
                height - 2,
                boxstyle="round,pad=0,rounding_size=1.5",
                facecolor=config["palette"]["grid"],
                edgecolor=config["palette"]["ink_secondary"],
                linewidth=config["lines_pt"]["axis"],
            )
        )
        wrapped = panels.wrap_lines(
            [label], box_width - 2, config["type"]["sizes_pt"]["direct_label"]
        )
        ax.text(
            left + box_width / 2,
            height / 2,
            "\n".join(wrapped),
            ha="center",
            va="center",
            fontsize=config["type"]["sizes_pt"]["direct_label"],
            color=config["palette"]["ink"],
        )
        if index:
            ax.add_patch(
                FancyArrowPatch(
                    (left - BOX_GAP_MM + 0.3, height / 2),
                    (left - 0.3, height / 2),
                    arrowstyle="-|>",
                    mutation_scale=6,
                    color=config["palette"]["ink_secondary"],
                    linewidth=config["lines_pt"]["axis"],
                )
            )
    style.panel_letter(fig, ax, "a", config)


def draw_timeline(fig, frame: pd.DataFrame, config: dict, bottom: float, height: float) -> None:
    ax = style.axes_mm(fig, 22, bottom, 70, height)
    dates = pd.to_datetime(frame["date"])
    ink = config["palette"]["ink"]
    for row, date in zip(frame.itertuples(), dates, strict=True):
        filled = row.kind == "before"
        ax.plot(
            date,
            -row.event_order,
            marker="o",
            markersize=config["markers_pt"]["summary"],
            markerfacecolor=ink if filled else config["palette"]["surface"],
            markeredgecolor=ink,
            markeredgewidth=0.8,
            linestyle="none",
        )
        ax.text(
            1.03,
            -row.event_order,
            row.event_text,
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=config["type"]["sizes_pt"]["direct_label"],
            color=ink,
        )
    ax.set_ylim(-len(frame) - 0.7, -0.3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(dates.min() - pd.Timedelta(days=DAY_PAD), dates.max() + pd.Timedelta(days=DAY_PAD))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha("right")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    style.panel_letter(fig, ax, "b", config)


def draw(tags: pd.DataFrame, config: dict) -> output.FigureSpec:
    settings = config["m2"]
    frame = events(tags, config)
    line = message(frame, config)
    fig = style.new_figure(config, settings["width"], settings["height_mm"])
    width_mm = config["sizes_mm"][settings["width"]]
    top = settings["height_mm"] - panels.takeaway_height_mm([line], config, width_mm) - 5
    draw_pipeline(fig, config, top - 20, 18)
    draw_timeline(fig, frame, config, 20, top - 20 - 30)
    panels.takeaway(fig, [line], config)
    body = text.fill(
        settings["caption"],
        {
            "kind_before": settings["kinds"]["before"],
            "kind_after": settings["kinds"]["after"],
        },
        config,
    )
    return output.FigureSpec(
        name=settings["name"],
        figure=fig,
        width_key=settings["width"],
        messages=[line],
        caption=text.caption([line, body], SOURCES, config),
        source=frame,
        sources=SOURCES,
    )


def build(guard, config: dict) -> output.FigureSpec:
    return draw(tag_table(settings.REPO_ROOT), config)
