import pytest
from matplotlib.patches import Rectangle

from rivwq.viz import checks, fonts, settings, style

CONFIG = settings.load()
FONT = fonts.resolve(CONFIG)
STATUS = "Status: pre-specified validation protocol, frozen before any model was run."


def figure(width_key="single", height=60):
    fig = style.new_figure(CONFIG, width_key, height)
    return fig, style.axes_mm(fig, 18, 14, 50, 36)


def test_the_resolved_font_is_the_first_installed_candidate():
    assert FONT.family in CONFIG["type"]["candidates"]
    assert FONT.regular.is_file() and FONT.bold.is_file()


def test_a_missing_font_list_names_the_install_command():
    with pytest.raises(fonts.FontMissingError, match="apt install"):
        fonts.resolve_candidates(("No Such Font Family",), "sudo apt install fonts-liberation")


def test_text_at_another_size_is_refused():
    fig, ax = figure()
    ax.text(0.5, 0.5, "small", fontsize=8)
    with pytest.raises(checks.BuildCheckError, match="8"):
        checks.check_fonts(fig, FONT, CONFIG)


def test_text_in_another_family_is_refused():
    fig, ax = figure()
    ax.text(0.5, 0.5, "other", family="DejaVu Sans")
    with pytest.raises(checks.BuildCheckError, match="DejaVu"):
        checks.check_fonts(fig, FONT, CONFIG)


def test_bold_panel_letters_and_regular_text_pass():
    fig, ax = figure()
    ax.set_xlabel("Turbidity (FNU)")
    style.panel_letter(fig, ax, "a", CONFIG)
    checks.check_fonts(fig, FONT, CONFIG)
    checks.check_glyphs(fig, FONT, CONFIG)


def test_a_thin_line_is_refused_and_a_one_point_line_passes():
    fig, ax = figure()
    ax.plot([0, 1], [0, 1], linewidth=1.0)
    checks.check_line_widths(fig, CONFIG)
    ax.plot([0, 1], [1, 0], linewidth=0.5)
    with pytest.raises(checks.BuildCheckError, match="0.5"):
        checks.check_line_widths(fig, CONFIG)


def test_thin_ticks_and_thin_marker_edges_are_refused():
    fig, ax = figure()
    ax.tick_params(width=0.4)
    with pytest.raises(checks.BuildCheckError):
        checks.check_line_widths(fig, CONFIG)
    fig, ax = figure()
    ax.plot([0.5], [0.5], marker="o", markerfacecolor="none", markeredgewidth=0.3)
    with pytest.raises(checks.BuildCheckError, match="marker"):
        checks.check_line_widths(fig, CONFIG)


def test_partial_transparency_is_refused():
    fig, ax = figure()
    ax.plot([0, 1], [0, 1], alpha=0.5)
    with pytest.raises(checks.BuildCheckError, match="transparen"):
        checks.check_no_transparency(fig)


def test_text_outside_the_figure_is_refused():
    fig, ax = figure()
    fig.text(0.98, 0.5, "a label that runs off the right edge")
    with pytest.raises(checks.BuildCheckError, match="outside"):
        checks.check_layout(fig, CONFIG)


def test_overlapping_text_boxes_are_refused():
    fig, _ = figure()
    fig.text(0.3, 0.5, "first label")
    fig.text(0.32, 0.5, "second label")
    with pytest.raises(checks.BuildCheckError, match="overlaps"):
        checks.check_layout(fig, CONFIG)


def test_separate_text_boxes_pass():
    fig, ax = figure()
    ax.set_xticks([0.5])
    ax.set_yticks([0.5])
    ax.set_xlabel("Ratio")
    ax.set_ylabel("Rows")
    checks.check_layout(fig, CONFIG)


def test_a_legend_above_the_word_limit_is_refused():
    title = "One title sentence."
    legend = " ".join([title, *["word"] * CONFIG["legend"]["max_words"], STATUS])
    with pytest.raises(checks.BuildCheckError, match="words"):
        checks.check_legend(title, legend, [STATUS], CONFIG)


def test_a_title_of_two_sentences_is_refused():
    title = "First sentence. Second sentence."
    with pytest.raises(checks.BuildCheckError, match="one sentence"):
        checks.check_legend(title, f"{title} {STATUS}", [STATUS], CONFIG)


def test_a_legend_without_its_status_line_is_refused():
    title = "A title with a gain of 0.766."
    with pytest.raises(checks.BuildCheckError, match="status"):
        checks.check_legend(title, title, [STATUS], CONFIG)
    checks.check_legend(title, f"{title} {STATUS}", [STATUS], CONFIG)


def test_a_level_printed_as_a_fraction_with_a_percent_sign_is_refused():
    title = "A title."
    with pytest.raises(checks.BuildCheckError, match="fraction"):
        checks.check_legend(title, f"{title} A 0.95% interval. {STATUS}", [STATUS], CONFIG)
    checks.check_legend(title, f"{title} A 95% interval. {STATUS}", [STATUS], CONFIG)


def test_check_messages_mask_digits():
    assert checks.masked("Pooled 0.46") == "'Pooled #.##'"


def test_forbidden_axis_label_is_refused():
    fig, ax = figure()
    ax.set_xlabel("cv_group")
    with pytest.raises(checks.BuildCheckError):
        checks.check_text(fig, [], CONFIG)


def test_wrong_width_and_too_tall_figures_are_refused():
    fig, _ = figure()
    with pytest.raises(checks.BuildCheckError):
        checks.check_size(fig, "double", CONFIG)
    fig, _ = figure("double", CONFIG["sizes_mm"]["max_height"] + 5)
    with pytest.raises(checks.BuildCheckError, match="height"):
        checks.check_size(fig, "double", CONFIG)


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


NAMES = "R, the in-situ baseline; Full, R plus Sentinel-2."


def test_a_registered_short_form_must_be_defined_in_the_legend():
    found = checks.abbreviation_problems("m3", ["MSE ratio, Full / R"], NAMES, CONFIG)
    assert found == ["MSE is not defined in the legend"]
    legend = NAMES + " MSE, the mean squared error (MSE) of a model."
    assert checks.abbreviation_problems("m3", ["MSE ratio, Full / R"], legend, CONFIG) == []


@pytest.mark.parametrize("token", ["NIR", "DO", "L2A", "HUC", "AUC"])
def test_an_unregistered_capital_token_fails(token):
    found = checks.abbreviation_problems("m3", [f"Full {token} band"], NAMES, CONFIG)
    assert any(token in problem for problem in found)


@pytest.mark.parametrize("value", ["Red band (B4)", "Near-infrared band (B8A)", "B12 and B2"])
def test_band_names_pass_the_capital_token_rule(value):
    assert checks.abbreviation_problems("m3", [value], NAMES, CONFIG) == []


def test_rf_and_gb_are_allowed_only_in_m7():
    legend = NAMES + " random forest (RF) and gradient boosting (GB)."
    assert checks.abbreviation_problems("m7", ["RF", "GB"], legend, CONFIG) == []
    found = checks.abbreviation_problems("m3", ["RF", "GB"], legend, CONFIG)
    assert found == ["RF is not allowed in this figure", "GB is not allowed in this figure"]


def test_middle_rung_and_nd_need_their_definitions():
    texts = ["Middle\nrung", "n.d."]
    found = checks.abbreviation_problems("m3", texts, NAMES, CONFIG)
    assert found == [
        "middle rung is not defined in the legend",
        "n.d. is not defined in the legend",
    ]
    legend = NAMES + " The middle rung keeps the folds; n.d. (not defined): no event."
    assert checks.abbreviation_problems("m3", texts, legend, CONFIG) == []


@pytest.mark.parametrize("value", ["MSE ratio (below 1: Full better)", "higher is better"])
def test_direction_words_are_refused_in_figure_text(value):
    legend = NAMES + " the mean squared error (MSE)."
    found = checks.abbreviation_problems("m3", [value], legend, CONFIG)
    assert any("better" in problem for problem in found)


def test_f1_to_f4_labels_and_fchl_are_refused():
    found = checks.abbreviation_problems("s18", ["F1, red"], NAMES, CONFIG)
    assert any("F[" in problem for problem in found)
    found = checks.abbreviation_problems("s16", ["Full"], NAMES + " fChl.", CONFIG)
    assert any("fChl" in problem for problem in found)


def leader(ax, xs, ys):
    from matplotlib.lines import Line2D

    ax.add_line(Line2D(xs, ys, gid="map_leader", linewidth=1.0))


def test_crossing_leader_lines_are_refused():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    leader(ax, [0.1, 0.9], [0.1, 0.9])
    leader(ax, [0.1, 0.9], [0.9, 0.1])
    fig.canvas.draw()
    assert checks.crossing_problems(fig) == ["two leader lines cross in axes 0"]


def test_leaders_from_one_label_may_share_their_start():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    leader(ax, [0.5, 0.1], [0.9, 0.1])
    leader(ax, [0.5, 0.9], [0.9, 0.1])
    fig.canvas.draw()
    assert checks.crossing_problems(fig) == []


def test_a_marker_at_the_axes_edge_is_clipped_and_refused():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot(0.5, 0.5, marker="o", markersize=6)
    fig.canvas.draw()
    assert checks.clipped_marker_problems(fig, CONFIG) == []
    ax.plot(1.0, 0.5, marker="o", markersize=6)
    fig.canvas.draw()
    assert len(checks.clipped_marker_problems(fig, CONFIG)) == 1


def test_a_marker_drawn_without_clipping_is_not_clipped():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.plot(1.0, 0.5, marker="o", markersize=6, clip_on=False)
    fig.canvas.draw()
    assert checks.clipped_marker_problems(fig, CONFIG) == []


def test_low_text_contrast_on_a_cell_is_refused():
    with pytest.raises(checks.BuildCheckError, match="contrast"):
        checks.check_contrast([((0.6, 0.6, 0.6), (0.7, 0.7, 0.7))], CONFIG)
    checks.check_contrast([((0.1, 0.1, 0.1), (1.0, 1.0, 1.0))], CONFIG)


def station(ax, x, y, group):
    ax.plot(x, y, marker="o", markersize=8, linestyle="none", label=checks.group_tag(group))


def group_leader(ax, xs, ys, group):
    ax.plot(xs, ys, gid="map_leader", label=checks.group_tag(group))


def test_a_leader_ending_in_its_own_marker_passes():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    station(ax, 0.8, 0.8, "missouri")
    station(ax, 0.3, 0.3, "kansas")
    group_leader(ax, [0.6, 0.8], [0.9, 0.8], "missouri")
    fig.canvas.draw()
    assert checks.leader_end_problems(fig, CONFIG) == []


def test_a_leader_ending_in_another_groups_marker_is_refused():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    station(ax, 0.8, 0.8, "missouri")
    station(ax, 0.3, 0.3, "kansas")
    group_leader(ax, [0.1, 0.3], [0.1, 0.3], "missouri")
    fig.canvas.draw()
    assert checks.leader_end_problems(fig, CONFIG) == [
        "the leader of missouri does not end in its own marker",
        "the leader of missouri reaches a marker of kansas",
    ]


def test_a_leader_through_an_inset_frame_is_refused():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    station(ax, 0.8, 0.8, "missouri")
    ax.add_patch(Rectangle((0.4, 0.4), 0.3, 0.3, fill=False, gid=checks.FRAME_GID))
    group_leader(ax, [0.2, 0.8], [0.2, 0.8], "missouri")
    fig.canvas.draw()
    assert checks.leader_end_problems(fig, CONFIG) == [
        "the leader of missouri enters an inset frame"
    ]


def inset_figure():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_gid(style.INSET_GID)
    return fig, ax


def test_text_inside_an_inset_with_clearance_passes():
    fig, ax = inset_figure()
    ax.text(0.5, 0.5, "inside", ha="center", va="center")
    fig.canvas.draw()
    assert checks.inset_problems(fig, CONFIG) == []


def test_text_crossing_an_inset_frame_is_refused():
    fig, ax = inset_figure()
    ax.text(0.0, 0.5, "crossing", ha="center", va="center")
    fig.canvas.draw()
    assert checks.inset_problems(fig, CONFIG) == [
        "'crossing' is too close to or across its inset frame"
    ]


def test_text_closer_to_an_inset_frame_than_the_clearance_is_refused():
    fig, ax = inset_figure()
    ax.text(0.0, 0.5, "near", ha="left", va="center")
    fig.canvas.draw()
    assert checks.inset_problems(fig, CONFIG) == [
        "'near' is too close to or across its inset frame"
    ]


def test_a_scale_bar_across_an_inset_frame_is_refused():
    fig, ax = inset_figure()
    ax.add_patch(Rectangle((0.9, 0.5), 0.3, 0.02, gid=style.SCALE_BAR_GID))
    fig.canvas.draw()
    assert checks.inset_problems(fig, CONFIG) == [
        "'scale bar' is too close to or across its inset frame"
    ]


def test_text_outside_an_inset_is_not_checked():
    fig, ax = figure()
    ax.set_xlim(0, 1)
    ax.text(0.0, 0.5, "crossing", ha="center", va="center")
    fig.canvas.draw()
    assert checks.inset_problems(fig, CONFIG) == []


def target(ax, x, y, group, size=8):
    ax.plot(
        x,
        y,
        marker="o",
        markersize=size,
        linestyle="none",
        label=checks.group_tag(group),
        gid=checks.LABEL_TARGET_GID,
    )


def labelled(ax, xs, ys, group, text_at):
    ax.plot(xs, ys, gid="leader", label=checks.group_tag(group))
    shown = ax.text(*text_at, group, ha="right", va="center")
    shown.set_gid(checks.LEADER_LABEL_GID)
    shown.set_label(checks.group_tag(group))


def label_figure():
    fig = style.new_figure(CONFIG, "double", 100)
    ax = style.axes_mm(fig, 20, 10, 140, 80)
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 80)
    return fig, ax


def test_a_labelled_leader_within_the_rules_passes():
    fig, ax = label_figure()
    target(ax, 100, 40, "kansas")
    labelled(ax, [90, 100], [40, 40], "kansas", (89, 40))
    fig.canvas.draw()
    assert checks.leader_label_problems(fig, CONFIG) == []


def test_a_label_without_a_leader_and_a_long_leader_are_refused():
    fig, ax = label_figure()
    target(ax, 120, 40, "kansas")
    target(ax, 60, 20, "ohio")
    labelled(ax, [80, 120], [40, 40], "kansas", (79, 40))
    shown = ax.text(50, 60, "ohio")
    shown.set_gid(checks.LEADER_LABEL_GID)
    shown.set_label(checks.group_tag("ohio"))
    fig.canvas.draw()
    problems = checks.leader_label_problems(fig, CONFIG)
    assert "the label of ohio has no leader" in problems
    assert "the leader of kansas is longer than the limit" in problems


def test_a_leader_through_another_groups_marker_is_refused():
    fig, ax = label_figure()
    target(ax, 100, 40, "kansas")
    target(ax, 95, 40, "ohio")
    labelled(ax, [85, 100], [40, 40], "kansas", (84, 40))
    fig.canvas.draw()
    assert "the leader of kansas crosses a marker of ohio" in checks.leader_label_problems(
        fig, CONFIG
    )


def test_an_overlap_at_the_end_is_exempt_only_when_the_leader_leaves_away():
    fig, ax = label_figure()
    target(ax, 100, 40, "potomac")
    target(ax, 100.3, 40, "connecticut")
    labelled(ax, [90, 100], [40, 40], "potomac", (89, 40))
    fig.canvas.draw()
    assert checks.leader_label_problems(fig, CONFIG) == []
    assert checks.overlap_exemptions(fig) == [(0, "potomac")]
    fig, ax = label_figure()
    target(ax, 100, 40, "potomac")
    target(ax, 99.7, 40, "connecticut")
    labelled(ax, [90, 100], [40, 40], "potomac", (89, 40))
    fig.canvas.draw()
    problems = checks.leader_label_problems(fig, CONFIG)
    assert any(problem.startswith("the leader of potomac") for problem in problems)
    assert checks.overlap_exemptions(fig) == [(0, "potomac")]
