from __future__ import annotations

import io
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from rivwq.validation.scoring import Progress
from rivwq.viz import colour, style


def image_at(path: Path, config: dict) -> np.ndarray:
    spec = config["contact"]
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        factor = config["build"]["raster_dpi"] / spec["image_dpi"]
        size = (round(rgb.width / factor), round(rgb.height / factor))
        return np.asarray(rgb.resize(size, Image.Resampling.LANCZOS), dtype=float) / 255


def legend_lines(legend: str, width_mm: float, config: dict) -> list[str]:
    spec = config["contact"]
    usable = width_mm - 2 * spec["page_gap_mm"]
    return textwrap.wrap(legend, int(usable / spec["legend_mm_per_character"]))


def page(name: str, png: Path, legend: str, config: dict):
    spec = config["contact"]
    gap = spec["page_gap_mm"]
    image = image_at(png, config)
    height_px, width_px = image.shape[:2]
    width_mm = width_px / spec["image_dpi"] * style.MM_PER_INCH
    height_mm = height_px / spec["image_dpi"] * style.MM_PER_INCH
    page_width = 2 * width_mm + 3 * gap
    lines = legend_lines(legend, page_width, config)
    legend_mm = (len(lines) + 2) * spec["legend_line_mm"]
    page_height = 2 * height_mm + 4 * gap + spec["title_mm"] * 2 + legend_mm
    fig = plt.figure(figsize=(style.inches(page_width), style.inches(page_height)))
    versions = colour.vision_versions(image, config)
    titles = spec["version_titles"]
    for index, version in enumerate(spec["versions"]):
        column, row = index % 2, index // 2
        left = gap + column * (width_mm + gap)
        top = gap + spec["title_mm"] + row * (height_mm + gap + spec["title_mm"])
        ax = style.axes_top_mm(fig, left, top, width_mm, height_mm)
        ax.imshow(np.clip(versions[version], 0, 1), interpolation="nearest")
        ax.set_axis_off()
        fig.text(
            left / page_width,
            1 - (top - 1.0) / page_height,
            f"{name}: {titles[version]}",
            ha="left",
            va="bottom",
        )
    legend_top = 2 * (height_mm + gap + spec["title_mm"]) + gap
    fig.text(
        gap / page_width,
        1 - legend_top / page_height,
        "\n".join(lines),
        ha="left",
        va="top",
        linespacing=1.3,
        family=[plt.rcParams["font.family"][0], spec["legend_fallback_family"]],
    )
    return fig


def note_page(entry: dict, config: dict):
    spec = config["contact"]
    width = spec["note_width_mm"]
    gap = spec["page_gap_mm"]
    lines = legend_lines(entry["legend"], width, config)
    height = 2 * gap + spec["title_mm"] + (len(lines) + 2) * spec["legend_line_mm"]
    fig = plt.figure(figsize=(style.inches(width), style.inches(height)))
    fig.text(gap / width, 1 - gap / height, entry["note"], ha="left", va="top")
    fig.text(
        gap / width,
        1 - (gap + spec["title_mm"] + spec["legend_line_mm"]) / height,
        "\n".join(lines),
        ha="left",
        va="top",
        linespacing=1.3,
        family=[plt.rcParams["font.family"][0], spec["legend_fallback_family"]],
    )
    return fig


def figure_pixels(fig, dpi: int) -> np.ndarray:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.asarray(image.convert("RGB"))


def stacked(pages: list[np.ndarray]) -> np.ndarray:
    width = max(pixels.shape[1] for pixels in pages)
    padded = [
        np.pad(pixels, ((0, 0), (0, width - pixels.shape[1]), (0, 0)), constant_values=255)
        for pixels in pages
    ]
    return np.concatenate(padded, axis=0)


def entry_page(out_dir: Path, entry, config: dict):
    if isinstance(entry, dict):
        return note_page(entry, config)
    png = out_dir / f"{entry}.{config['build']['raster_format']}"
    legend = (out_dir / f"{entry}{config['build']['legend_suffix']}").read_text(encoding="utf-8")
    return page(entry, png, legend.strip(), config)


def write(out_dir: Path, entries: list, config: dict, stem: str) -> list[Path]:
    style.apply(config)
    spec = config["contact"]
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    pixels = []
    with PdfPages(pdf_path) as pdf, Progress("contact sheet", len(entries)) as progress:
        for entry in entries:
            fig = entry_page(out_dir, entry, config)
            pdf.savefig(fig)
            pixels.append(figure_pixels(fig, spec["png_dpi"]))
            plt.close(fig)
            progress.step()
    Image.fromarray(stacked(pixels)).save(png_path)
    return [pdf_path, png_path]
