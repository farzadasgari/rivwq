from __future__ import annotations

from dataclasses import dataclass, field

from matplotlib.transforms import blended_transform_factory

from rivwq.viz import style


@dataclass
class RowLayout:
    positions: dict = field(default_factory=dict)
    labels: list = field(default_factory=list)
    headers: list = field(default_factory=list)
    total: float = 0.0
    gap: float = 0.0


def block_layout(
    blocks: list[tuple[str, list[tuple[object, str]]]], gap: float, header_rows: float = 1
) -> RowLayout:
    layout = RowLayout(gap=gap)
    y = 0.0
    for header, rows in blocks:
        if header:
            layout.headers.append((y + (header_rows - 1) / 2, header))
            y += header_rows
        for key, label in rows:
            layout.positions[(header, key)] = y
            layout.labels.append((y, label))
            y += 1
        y += gap
    layout.total = y - gap
    return layout


def offsets(count: int, spread: float) -> list[float]:
    if count == 1:
        return [0.0]
    step = 2 * spread / (count - 1)
    return [-spread + index * step for index in range(count)]


def apply_rows(ax, layout: RowLayout, header_x_mm: float | None) -> None:
    ax.set_ylim(layout.total - 0.5, -0.5)
    ax.set_yticks([y for y, _ in layout.labels])
    ax.set_yticklabels([label for _, label in layout.labels] if header_x_mm is not None else [])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    if header_x_mm is None:
        return
    width_mm, _ = style.figure_mm(ax.figure)
    transform = blended_transform_factory(ax.figure.transFigure, ax.transData)
    for y, header in layout.headers:
        ax.text(
            header_x_mm / width_mm,
            y,
            header,
            transform=transform,
            ha="left",
            va="center",
            linespacing=1.05,
        )


def separators(ax, layout: RowLayout, config: dict) -> None:
    for y, _ in layout.headers[1:]:
        ax.axhline(
            y - 0.5 - layout.gap / 2,
            color=config["palette"]["separator"],
            linewidth=config["lines_pt"]["minimum"],
            zorder=0,
        )
