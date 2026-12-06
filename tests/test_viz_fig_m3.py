import math

import pandas as pd
import pytest
from matplotlib.colors import to_rgb

from rivwq.viz import checks, colour, fig_m3, frames, output, settings, style
from tests import support_viz as sv


def build(tmp_path, **options):
    config, tables = sv.write_world(tmp_path, **options)
    return fig_m3.build(sv.guard(tmp_path, config), config), config, tables


def test_plotted_ratio_and_printed_gain_equal_the_headline_file(tmp_path):
    spec, _, tables = build(tmp_path)
    for row in (
        tables["headline"]["comparisons.csv"].query("comparison == 'Full_vs_R'").itertuples()
    ):
        plotted = spec.source.query(
            "design == 'headline' and row_kind == 'summary' and target == @row.target "
            "and learner == @row.learner"
        ).iloc[0]
        assert plotted.ratio == pytest.approx(math.exp(row.mean_delta), abs=1e-15)
        assert plotted.gain == row.gain
        assert plotted.interval_lower_ratio == pytest.approx(math.exp(row.interval_lower))


def test_out_of_time_rows_use_the_results_file(tmp_path):
    spec, _, tables = build(tmp_path)
    for row in tables["oot_scoring"]["results.csv"].itertuples():
        plotted = spec.source.query(
            "design == @row.code_name and row_kind == 'summary' and target == @row.target "
            "and learner == @row.learner"
        ).iloc[0]
        assert plotted.gain == row.gain


def test_five_split_seeds_are_drawn_as_ticks_from_the_spread_file(tmp_path):
    spec, _, tables = build(tmp_path)
    seeds = spec.source.query("row_kind == 'split_seed'")
    assert len(seeds) == 5 * 2 * 2
    spread = tables["ladder"]["split_seed_spread.csv"]
    wanted = spread[spread["split_seed_summary"].str.startswith("split_seed_")]
    wanted = wanted.query("model == 'Full' and reference == 'R' and statistic == 'mean_delta'")
    assert sorted(seeds["delta"]) == pytest.approx(sorted(wanted["value"]))


def test_taku_and_saginaw_are_drawn_and_marked_when_not_included(tmp_path):
    spec, _, _ = build(tmp_path)
    assert {"taku", "saginaw"} <= spec.plotted_groups
    marked = spec.source.query("row_kind == 'group' and included == False")
    assert set(marked["cv_group"]) == {"taku"}


def test_title_leads_with_the_headline_and_out_of_time_is_the_second_sentence(tmp_path):
    spec, config, _ = build(tmp_path)
    assert spec.title.startswith("Under leave-one-river-group-out validation")
    assert spec.legend.startswith(spec.title)
    second = spec.legend[len(spec.title) :].strip()
    assert second.startswith("In the out-of-time years at the same stations")
    assert second.startswith(config["m3"]["oot_sentence"])
    assert "both targets, both learners and all three scenarios" in second
    assert "with every interval below 1." in second


def test_an_out_of_time_interval_reaching_one_stops_the_figure(tmp_path):
    with pytest.raises(frames.FrameError, match="out-of-time interval reaches 1"):
        build(tmp_path, flip=True)


def test_small_ticks_of_groups_left_out_are_drawn_in_the_pale_group_colour(tmp_path):
    spec, config, _ = build(tmp_path)
    pale = style.set_spec(config, "Full")["tint"]
    dark = style.set_spec(config, "Full")["colour"]
    ticks = [
        line
        for ax in spec.figure.axes
        for line in ax.get_lines()
        if line.get_marker() == config["palette"]["not_included_marker"]
        and line.get_markersize() == config["markers_pt"]["seed_tick"]
    ]
    assert ticks
    edges = {colour.rgb_to_hex(to_rgb(line.get_markeredgecolor())) for line in ticks}
    assert edges == {pale}
    assert dark not in edges


def test_panel_a_legend_says_the_seed_range_is_smaller_than_the_marker():
    config = settings.load()
    assert "(their range is smaller than the marker)" in config["m3"]["legend"]
    assert "with their range as a bar" not in config["m3"]["legend"]


def test_band_is_the_largest_gain_change_rounded_up(tmp_path):
    config, tables = sv.write_world(tmp_path)
    loaded = fig_m3.load(sv.guard(tmp_path, config))
    bands = fig_m3.band_values(loaded, config)
    changes = []
    for target in sv.TARGETS:
        for learner in sv.LEARNERS:
            delta = sv.base_delta(target, learner)
            changes += [
                sv.gain(delta - 0.03) - sv.gain(delta),
                sv.gain(delta - 0.1) - sv.gain(delta),
            ]
    assert sorted(bands["gain_change"]) == pytest.approx(sorted(changes))
    phrase, band = fig_m3.band_text(bands, config)
    assert float(band) == math.ceil(max(abs(value) for value in changes) * 100) / 100
    assert phrase == "less than"


def test_skill_space_points_equal_the_ladder_files(tmp_path):
    spec, _, tables = build(tmp_path)
    skill = tables["ladder"]["skill_summary.csv"]
    points = spec.source.query("panel == 'a' and point == 'summary'")
    for row in points.itertuples():
        if row.design == "random_5_fold":
            continue
        reference = skill.query(
            "scheme == @row.design and target == @row.target and learner == @row.learner "
            "and model == 'R' and reference == 'S'"
        ).iloc[0]
        assert row.x_macro_skill_r_against_s == reference.macro_skill
        gain_row = skill.query(
            "scheme == @row.design and target == @row.target and learner == @row.learner "
            "and model == 'Full' and reference == 'R'"
        ).iloc[0]
        assert row.y_gain_full_over_r == gain_row.gain
    assert len(spec.source.query("panel == 'a' and point != 'summary'")) == 5 * 2 * 2


def test_skill_inflation_is_read_from_the_files():
    rows = []
    for design, value in (
        ("headline", 0.1),
        ("rung", 0.12),
        ("leave_year_out", 0.3),
        ("random_5_fold", 0.2),
    ):
        rows.append(
            {
                "target": "t",
                "learner": "l",
                "design": design,
                "point": "summary",
                "x_macro_skill_r_against_s": value,
            }
        )
    points = pd.DataFrame(rows)
    assert fig_m3.skill_inflates(points)
    points.loc[2, "x_macro_skill_r_against_s"] = 0.05
    assert not fig_m3.skill_inflates(points)


def test_a_ladder_headline_gain_that_differs_from_the_headline_file_is_refused(tmp_path):
    config, _ = sv.write_world(tmp_path)
    loaded = fig_m3.load(sv.guard(tmp_path, config))
    skill = loaded["ladder_skill"]
    index = skill.query("scheme == 'headline' and model == 'Full' and reference == 'R'").index[0]
    skill.loc[index, "gain"] += 0.01
    with pytest.raises(frames.FrameError, match="differs"):
        fig_m3.assert_ladder_headline_agrees(loaded, config)


def test_middle_rung_label_and_status_text(tmp_path):
    spec, config, _ = build(tmp_path)
    visible = " ".join(text.replace("\n", " ") for text in checks.visible_texts(spec.figure))
    assert "Middle rung" in visible and "including the held-out group" not in visible
    assert "including the held-out group" in spec.legend
    assert "Same stations, 2025–2026" in visible
    assert spec.legend.endswith(config["status_texts"]["main_oot"])
    assert "0.95%" not in spec.legend and "95% interval" in spec.legend


def test_every_build_check_passes_and_outputs_are_written(tmp_path):
    spec, config, _ = build(tmp_path / "in")
    target = tmp_path / "out"
    target.mkdir()
    record = output.write_figure(spec, target, config)
    assert "m3_added_value_across_designs.eps" in record["files"]


def strip_axes(spec) -> list:
    return [ax for ax in spec.figure.axes if ax.get_title(loc="left") in STRIP_TITLES]


STRIP_TITLES = {"Macro skill of R against S", "Gain of Full over R"}


def test_all_four_strips_share_one_y_span_with_ticks_every_tenth(tmp_path):
    spec, config, _ = build(tmp_path)
    found = strip_axes(spec)
    assert len(found) == 4
    spans = {round(ax.get_ylim()[1] - ax.get_ylim()[0], 9) for ax in found}
    assert len(spans) == 1
    step = config["m3"]["strips"]["tick_step"]
    for ax in found:
        ticks = ax.get_yticks()
        assert all(abs(b - a - step) < 1e-9 for a, b in zip(ticks[:-1], ticks[1:], strict=True))


def test_strip_windows_hold_every_value_and_the_seed_range(tmp_path):
    spec, config, _ = build(tmp_path)
    tables = fig_m3.load(sv.guard(tmp_path, config))
    points = fig_m3.space_points(tables, config)
    windows = fig_m3.strip_windows(points, config)
    for (target, column), (low, high) in windows.items():
        values = points[points["target"] == target][column]
        assert low < values.min() and values.max() < high


def test_strip_windows_use_the_smallest_common_round_span():
    config = settings.load()
    values = {"turbidity": [0.06, 0.28], "dissolved_oxygen": [0.41, 0.43]}
    points = pd.DataFrame(
        [
            {"target": target, "x_macro_skill_r_against_s": value, "y_gain_full_over_r": value}
            for target, found in values.items()
            for value in found
        ]
    )
    windows = fig_m3.strip_windows(points, config)
    assert {round(high - low, 9) for low, high in windows.values()} == {0.4}
    low, high = windows[("dissolved_oxygen", "y_gain_full_over_r")]
    assert low < 0.41 and 0.43 < high


def test_panel_a_has_no_arrows_and_markers_equal_the_ladder_points(tmp_path):
    spec, config, _ = build(tmp_path)
    found = strip_axes(spec)
    assert not any(patch.get_gid() for ax in found for patch in ax.patches)
    tables = fig_m3.load(sv.guard(tmp_path, config))
    points = fig_m3.space_points(tables, config)
    drawn = set()
    for ax in found:
        for line in ax.get_lines():
            if line.get_marker() not in ("None", "none", ""):
                drawn |= {round(float(y), 9) for y in line.get_ydata()}
    summary = points[points["point"] == "summary"]
    wanted = {round(float(v), 9) for v in summary["x_macro_skill_r_against_s"]}
    wanted |= {round(float(v), 9) for v in summary["y_gain_full_over_r"]}
    assert wanted <= drawn
