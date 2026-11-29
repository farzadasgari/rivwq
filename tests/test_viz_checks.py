import pytest

from rivwq.viz import checks, settings, style

CONFIG = settings.load()


def figure(width_key="single", height=60):
    fig = style.new_figure(CONFIG, width_key, height)
    return fig, style.axes_mm(fig, 15, 12, 50, 40)


def test_small_text_is_refused():
    fig, ax = figure()
    ax.text(0.5, 0.5, "tiny", fontsize=5)
    with pytest.raises(checks.BuildCheckError):
        checks.check_font_sizes(fig, CONFIG)


def test_wrong_width_is_refused():
    fig, _ = figure()
    with pytest.raises(checks.BuildCheckError):
        checks.check_size(fig, "double", CONFIG)


def test_forbidden_axis_label_is_refused():
    fig, ax = figure()
    ax.set_xlabel("cv_group")
    with pytest.raises(checks.BuildCheckError):
        checks.check_text(fig, [], CONFIG)


def test_a_group_in_the_input_must_be_drawn():
    with pytest.raises(checks.BuildCheckError, match="taku"):
        checks.check_groups({"taku", "saginaw", "kansas"}, {"saginaw", "kansas"}, CONFIG)
    checks.check_groups({"taku", "saginaw"}, {"taku", "saginaw"}, CONFIG)


def test_close_grayscale_colours_differ_in_marker_and_line():
    assert checks.close_pairs(["F1", "R_D"], CONFIG) == [("F1", "R_D")]
    checks.check_close_colours({"panel": ["F1", "R_D", "Full"]}, CONFIG)


def test_close_grayscale_colours_with_the_same_marker_are_refused():
    config = {**CONFIG, "palette": {**CONFIG["palette"], "sets": dict(CONFIG["palette"]["sets"])}}
    config["palette"]["sets"]["R_D"] = {**config["palette"]["sets"]["R_D"], "marker": "D"}
    with pytest.raises(checks.BuildCheckError):
        checks.check_close_colours({"panel": ["F1", "R_D"]}, config)
