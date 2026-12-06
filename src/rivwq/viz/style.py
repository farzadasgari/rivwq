from __future__ import annotations

import matplotlib.pyplot as plt

from rivwq.viz import colour, fonts

MM_PER_INCH = 25.4
POINTS_PER_INCH = 72.0
INSET_GID = "inset_axes"
SCALE_BAR_GID = "scale_bar"
LINE_STYLES = {"solid": "-", "dashed": "--", "dotted": ":", "dashdot": "-."}


def line_pattern(name: str, gap_first: bool = False):
    if not gap_first or name == "solid":
        return LINE_STYLES[name]
    pattern = tuple(plt.rcParams[f"lines.{name}_pattern"])
    return (pattern[0], pattern)


def inches(mm: float) -> float:
    return mm / MM_PER_INCH


def points_to_mm(points: float) -> float:
    return points * MM_PER_INCH / POINTS_PER_INCH


def size(config: dict) -> float:
    return config["type"]["size_pt"]


def apply(config: dict) -> fonts.ResolvedFont:
    plt.switch_backend("Agg")
    font = fonts.resolve(config)
    points = size(config)
    lines = config["lines_pt"]
    palette = config["palette"]
    plt.rcParams.update(
        {
            "font.family": [font.family],
            "font.size": points,
            "mathtext.fontset": "custom",
            "mathtext.rm": font.family,
            "mathtext.it": font.family,
            "mathtext.bf": f"{font.family}:bold",
            "mathtext.sf": font.family,
            "mathtext.default": "regular",
            "axes.unicode_minus": True,
            "pdf.fonttype": config["type"]["pdf_font_type"],
            "ps.fonttype": config["type"]["pdf_font_type"],
            "axes.titlesize": points,
            "axes.titleweight": "normal",
            "axes.labelsize": points,
            "axes.linewidth": lines["axis"],
            "axes.edgecolor": palette["ink"],
            "axes.labelcolor": palette["ink"],
            "axes.facecolor": palette["surface"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "axes.titlepad": 3.0,
            "axes.labelpad": 2.0,
            "grid.color": palette["grid"],
            "grid.linewidth": lines["grid"],
            "xtick.labelsize": points,
            "ytick.labelsize": points,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": lines["tick"],
            "ytick.major.width": lines["tick"],
            "xtick.minor.width": lines["tick"],
            "ytick.minor.width": lines["tick"],
            "xtick.major.size": lines["tick_length"],
            "ytick.major.size": lines["tick_length"],
            "xtick.minor.size": lines["tick_length"] * 0.6,
            "ytick.minor.size": lines["tick_length"] * 0.6,
            "xtick.major.pad": 2.0,
            "ytick.major.pad": 2.0,
            "xtick.color": palette["ink"],
            "ytick.color": palette["ink"],
            "lines.linewidth": lines["data"],
            "lines.markeredgewidth": config["markers_pt"]["edge"],
            "patch.linewidth": lines["minimum"],
            "hatch.linewidth": lines["minimum"],
            "hatch.color": palette["ink_secondary"],
            "figure.facecolor": palette["surface"],
            "savefig.facecolor": palette["surface"],
            "savefig.transparent": False,
            "legend.fontsize": points,
            "legend.frameon": False,
            "figure.max_open_warning": 0,
            "path.simplify": False,
        }
    )
    return font


def new_figure(config: dict, width_key: str, height_mm: float):
    apply(config)
    width_mm = config["sizes_mm"][width_key]
    return plt.figure(figsize=(inches(width_mm), inches(height_mm)))


def figure_mm(fig) -> tuple[float, float]:
    width, height = fig.get_size_inches()
    return width * MM_PER_INCH, height * MM_PER_INCH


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
    face = spec["colour"] if filled or marker == "x" else config["palette"]["surface"]
    return {
        "marker": marker,
        "markersize": config["markers_pt"][size_key],
        "markerfacecolor": face,
        "markeredgecolor": spec["colour"],
        "markeredgewidth": config["markers_pt"]["edge"],
        "linestyle": "none",
    }


def group_point_style(config: dict, set_name: str, learner: str) -> dict:
    spec = set_spec(config, set_name)
    filled = config["palette"]["learners"][learner]["fill"] == "filled"
    marks = {
        "marker": spec["marker"],
        "markersize": config["markers_pt"]["group_point"],
        "linestyle": "none",
    }
    if filled:
        return marks | {
            "markerfacecolor": spec["tint"],
            "markeredgecolor": "none",
            "markeredgewidth": 0.0,
        }
    return marks | {
        "markerfacecolor": "none",
        "markeredgecolor": spec["tint"],
        "markeredgewidth": config["markers_pt"]["edge"],
    }


def panel_letter(fig, ax, letter: str, config: dict, offset_mm=None) -> None:
    box = ax.get_position()
    width_mm, height_mm = figure_mm(fig)
    dx, dy = offset_mm or config["layout_mm"]["panel_letter_offset"]
    fig.text(
        box.x0 - dx / width_mm,
        box.y1 + dy / height_mm,
        letter,
        fontsize=size(config),
        fontweight=config["type"]["panel_letter_weight"],
        ha="left",
        va="bottom",
        color=config["palette"]["ink"],
    )


def letter_at(fig, x_mm: float, top_mm: float, letter: str, config: dict) -> None:
    width_mm, height_mm = figure_mm(fig)
    fig.text(
        x_mm / width_mm,
        1 - top_mm / height_mm,
        letter,
        fontsize=size(config),
        fontweight=config["type"]["panel_letter_weight"],
        ha="left",
        va="top",
        color=config["palette"]["ink"],
    )


def lightness(colour_hex: str) -> float:
    return colour.lightness(colour_hex)


def axes_mm(fig, left: float, bottom: float, width: float, height: float, **kwargs):
    fig_width, fig_height = figure_mm(fig)
    return fig.add_axes(
        [left / fig_width, bottom / fig_height, width / fig_width, height / fig_height], **kwargs
    )


def axes_top_mm(fig, left: float, top: float, width: float, height: float, **kwargs):
    _, fig_height = figure_mm(fig)
    return axes_mm(fig, left, fig_height - top - height, width, height, **kwargs)


def capitalised(text: str) -> str:
    return text[:1].upper() + text[1:]


def quiet_axis(ax) -> None:
    ax.set_axis_off()
