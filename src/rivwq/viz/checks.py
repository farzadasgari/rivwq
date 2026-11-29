from __future__ import annotations

from itertools import combinations

from matplotlib.text import Text

from rivwq.viz import style, text


class BuildCheckError(ValueError):
    pass


def visible_text_artists(fig) -> list[Text]:
    return [
        artist for artist in fig.findobj(Text) if artist.get_visible() and artist.get_text().strip()
    ]


def visible_texts(fig) -> list[str]:
    return [artist.get_text() for artist in visible_text_artists(fig)]


def small_texts(fig, config: dict) -> list[str]:
    minimum = config["type"]["minimum_pt"]
    return [
        f"{artist.get_text()!r} at {artist.get_fontsize()} pt"
        for artist in visible_text_artists(fig)
        if artist.get_fontsize() < minimum
    ]


def check_font_sizes(fig, config: dict) -> None:
    small = small_texts(fig, config)
    if small:
        raise BuildCheckError("text below the minimum size: " + "; ".join(small))


def check_size(fig, width_key: str, config: dict) -> None:
    width_mm, height_mm = (value * style.MM_PER_INCH for value in fig.get_size_inches())
    wanted = config["sizes_mm"][width_key]
    if abs(width_mm - wanted) > config["sizes_mm"]["width_tolerance"]:
        raise BuildCheckError(f"figure width {width_mm:.1f} mm is not {wanted} mm")
    if height_mm > config["sizes_mm"]["max_height"]:
        raise BuildCheckError(f"figure height {height_mm:.1f} mm is above the maximum")


def check_groups(input_groups, plotted_groups, config: dict) -> None:
    missing = sorted(set(input_groups) - set(plotted_groups))
    if missing:
        raise BuildCheckError(f"groups in the input are not drawn: {missing}")
    for group in config["always_drawn_groups"]:
        if group in set(input_groups) and group not in set(plotted_groups):
            raise BuildCheckError(f"{group} is in the input and is not drawn")


def close_pairs(set_names, config: dict) -> list[tuple[str, str]]:
    threshold = config["palette"]["close_grayscale_lstar"]
    pairs = []
    for first, second in combinations(sorted(set(set_names)), 2):
        one = style.set_spec(config, first)
        two = style.set_spec(config, second)
        if one["colour"] == two["colour"]:
            continue
        if abs(style.lightness(one["colour"]) - style.lightness(two["colour"])) < threshold:
            pairs.append((first, second))
    return pairs


def check_close_colours(series_by_axes: dict, config: dict) -> None:
    problems = []
    for axes_name, set_names in series_by_axes.items():
        for first, second in close_pairs(set_names, config):
            one = style.set_spec(config, first)
            two = style.set_spec(config, second)
            if one["marker"] == two["marker"] or one["line"] == two["line"]:
                problems.append(f"{first} and {second} in {axes_name}")
    if problems:
        raise BuildCheckError(
            "close grayscale colours share marker or line: " + "; ".join(problems)
        )


def check_text(fig, extra_texts, config: dict) -> None:
    try:
        text.assert_visible_clean([*visible_texts(fig), *extra_texts], config)
    except text.TextRuleError as error:
        raise BuildCheckError(str(error)) from error


def check_caption_status(caption_text: str, sources, config: dict) -> None:
    try:
        text.assert_status_present(caption_text, sources, config)
    except text.TextRuleError as error:
        raise BuildCheckError(str(error)) from error


def run_figure_checks(spec, config: dict) -> None:
    check_size(spec.figure, spec.width_key, config)
    check_font_sizes(spec.figure, config)
    check_text(spec.figure, [*spec.messages, spec.caption], config)
    check_caption_status(spec.caption, spec.sources, config)
    check_groups(spec.input_groups, spec.plotted_groups, config)
    check_close_colours(spec.series, config)
