from __future__ import annotations

import matplotlib.pyplot as plt

MM_PER_INCH = 25.4
LINE_STYLES = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}


def inches(mm: float) -> float:
    return mm / MM_PER_INCH


def apply(config: dict) -> None:
    plt.switch_backend("Agg")
    sizes = config["type"]["sizes_pt"]
    lines = config["lines_pt"]
    palette = config["palette"]
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [config["type"]["family"]],
            "font.size": sizes["tick_label"],
            "pdf.fonttype": config["type"]["pdf_font_type"],
            "ps.fonttype": config["type"]["pdf_font_type"],
            "axes.titlesize": sizes["title"],
            "axes.labelsize": sizes["axis_label"],
            "axes.linewidth": lines["axis"],
            "axes.edgecolor": palette["ink"],
            "axes.labelcolor": palette["ink"],
            "axes.facecolor": palette["surface"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "grid.color": palette["grid"],
            "grid.linewidth": lines["grid"],
            "xtick.labelsize": sizes["tick_label"],
            "ytick.labelsize": sizes["tick_label"],
            "xtick.major.width": lines["axis"],
            "ytick.major.width": lines["axis"],
            "xtick.color": palette["ink"],
            "ytick.color": palette["ink"],
            "lines.linewidth": lines["data"],
            "figure.facecolor": palette["surface"],
            "savefig.facecolor": palette["surface"],
            "legend.fontsize": sizes["direct_label"],
            "legend.frameon": False,
            "figure.max_open_warning": 0,
        }
    )


def new_figure(config: dict, width_key: str, height_mm: float):
    apply(config)
    width_mm = config["sizes_mm"][width_key]
    return plt.figure(figsize=(inches(width_mm), inches(height_mm)))


def set_spec(config: dict, set_name: str) -> dict:
    sets = config["palette"]["sets"]
    key = set_name if set_name in sets else family_of(set_name)
    return sets[key]


def family_of(set_name: str) -> str:
    if set_name.startswith("F") and set_name[1:].isdigit():
        return "F"
    if set_name in ("training_mean", "linear_harmonic_regression_on_S"):
        return "floor"
    raise KeyError(f"no palette entry for {set_name}")


def line_style(config: dict, set_name: str) -> str:
    return LINE_STYLES[set_spec(config, set_name)["line"]]


def marker_style(config: dict, set_name: str, learner: str, size_key: str) -> dict:
    spec = set_spec(config, set_name)
    filled = config["palette"]["learners"][learner]["fill"] == "filled"
    marker = spec["marker"]
    edge = spec["colour"]
    face = spec["colour"] if filled or marker == "x" else config["palette"]["surface"]
    return {
        "marker": marker,
        "markersize": config["markers_pt"][size_key],
        "markerfacecolor": face,
        "markeredgecolor": edge,
        "markeredgewidth": config["markers_pt"]["edge"] * (1 if filled else 2),
        "linestyle": "none",
    }


def panel_letter(fig, ax, letter: str, config: dict) -> None:
    box = ax.get_position()
    fig.text(
        box.x0 - 0.01,
        box.y1 + 0.01,
        letter,
        fontsize=config["type"]["sizes_pt"]["panel_letter"],
        fontweight="bold",
        ha="right",
        va="bottom",
        color=config["palette"]["ink"],
    )


def srgb_to_linear(channel: float) -> float:
    if channel <= 0.04045:
        return channel / 12.92
    return ((channel + 0.055) / 1.055) ** 2.4


def lightness(colour: str) -> float:
    red, green, blue = (int(colour[index : index + 2], 16) / 255 for index in (1, 3, 5))
    luminance = (
        0.2126 * srgb_to_linear(red)
        + 0.7152 * srgb_to_linear(green)
        + 0.0722 * srgb_to_linear(blue)
    )
    if luminance > 216 / 24389:
        return 116 * luminance ** (1 / 3) - 16
    return luminance * 24389 / 27


def axes_mm(fig, left: float, bottom: float, width: float, height: float):
    fig_width, fig_height = (value * MM_PER_INCH for value in fig.get_size_inches())
    return fig.add_axes(
        [left / fig_width, bottom / fig_height, width / fig_width, height / fig_height]
    )
