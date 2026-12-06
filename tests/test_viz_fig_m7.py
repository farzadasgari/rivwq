import math

import pytest
from matplotlib.patches import FancyArrowPatch, Rectangle

from rivwq.viz import checks, fig_m7, frames, output, text
from tests import support_viz as sv


def tables_and_config(tmp_path):
    config, _ = sv.write_world(tmp_path)
    return fig_m7.load(sv.guard(tmp_path, config)), config


def test_cell_text_prints_the_true_value_while_the_colour_is_clipped(tmp_path):
    tables, config = tables_and_config(tmp_path)
    skill = tables["skill"]
    mask = (skill.model == "S") & (skill.target == "turbidity") & (skill.learner == "random_forest")
    skill.loc[mask & (skill.reference == "R"), "macro_skill"] = -5.0
    spec = fig_m7.draw(tables, config)
    assert "−5.00" in checks.visible_texts(spec.figure)
    colours, norm = fig_m7.skill_map(config)
    cells = [patch for patch in spec.figure.axes[0].patches if isinstance(patch, Rectangle)]
    low = config["m7"]["heat_scale"][0]
    assert any(patch.get_facecolor() == colours(norm(low)) for patch in cells)
    plotted = frames.one_row(
        spec.source,
        panel="a",
        model="S",
        target="turbidity",
        design="headline",
        learner="random_forest",
    )
    assert plotted.value == -5.0


def test_two_slope_scale_puts_white_at_zero():
    config = sv.settings.load()
    colours, norm = fig_m7.skill_map(config)
    assert norm(0.0) == 0.5
    assert norm(config["m7"]["heat_scale"][0]) == 0.0 and norm(config["m7"]["heat_scale"][2]) == 1.0
    centre = colours(norm(0.0))[:3]
    assert all(abs(channel - 1.0) < 0.02 for channel in centre)


def test_heatmap_shows_both_learners_and_both_designs(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    heat = spec.source.query("panel == 'a'")
    assert len(heat) == 2 * 2 * 2 * len(config["m7"]["heatmap_sets"])
    assert set(heat["learner"]) == set(sv.LEARNERS)


def test_title_names_the_sentinel_2_features_alone_and_the_removed_block(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    assert spec.title.startswith(
        "For turbidity, the Sentinel-2 features alone (O) reached a macro skill against R of "
    )
    heat = spec.source.query(
        "target == 'turbidity' and learner == 'random_forest' and design == 'headline'"
    )
    o_skill = heat.query("model == 'O'")["value"].iloc[0]
    assert f"of {text.number(o_skill, 'skill', config)} against" in spec.title
    assert "removing the spectral indices lowered the gain" in spec.title


def test_strip_uses_the_gain_and_its_interval_from_the_files(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    strip = spec.source.query("panel == 'b' and learner == 'random_forest'")
    full = strip.query("model == 'Full'").iloc[0]
    row = (
        tables["comparisons"]
        .query("comparison == 'Full_vs_R' and target == 'dissolved_oxygen'")
        .query("learner == 'random_forest'")
        .iloc[0]
    )
    assert full.value == row.gain
    assert full.interval_lower == pytest.approx(1 - math.exp(row.interval_upper))


def test_decile_sentence_counts_deciles_from_the_file(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    assert "in 9 of 10 turbidity deciles" in spec.legend


def test_deciles_with_an_interval_are_refused(tmp_path):
    tables, config = tables_and_config(tmp_path)
    tables["deciles"].loc[0, "interval"] = "bootstrap"
    with pytest.raises(frames.FrameError):
        fig_m7.draw(tables, config)


def test_build_checks_pass_on_synthetic_files(tmp_path):
    tables, config = tables_and_config(tmp_path / "in")
    target = tmp_path / "out"
    target.mkdir()
    output.write_figure(fig_m7.draw(tables, config), target, config)


def test_regime_level_comes_from_the_bootstrap_key_the_scoring_used(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    level = frames.level_percent(fig_m7.regime_level(config))
    assert f"with the {level}% bootstrap interval over river groups" in spec.legend
    assert spec.legend.endswith(config["status_texts"]["main_oot"])


def test_panel_b_draws_the_gain_of_full_as_lines_and_no_arrows(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    strip = fig_m7.strip_values(tables, config)
    ax = next(ax for ax in spec.figure.axes if ax.get_xlabel() == config["m7"]["strip_axis"])
    assert not [patch for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
    colour_value = config["palette"]["sets"]["Full"]["colour"]
    vertical = {
        (float(line.get_xdata()[0]), line.get_linestyle())
        for line in ax.get_lines()
        if line.get_color() == colour_value and line.get_xdata()[0] == line.get_xdata()[-1]
    }
    styles = {"solid": "-", "dashed": "--"}
    for learner in config["learners"]["order"]:
        full = float(frames.one_row(strip, learner=learner, model="Full").value)
        assert (full, styles[config["m7"]["full_lines"][learner]]) in vertical
    labels = [label.get_text() for label in ax.get_yticklabels()]
    names = config["m7"]["strip_labels"]
    assert labels == [
        config["m7"]["row_header"],
        *[names[model] for model in config["m7"]["removals_shown"]],
    ]


def test_panel_b_rows_hold_the_reduced_sets_and_the_callout_prints_rf(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    strip = fig_m7.strip_values(tables, config)
    ax = next(ax for ax in spec.figure.axes if ax.get_xlabel() == config["m7"]["strip_axis"])
    drawn = {
        round(float(line.get_xdata()[0]), 12) for line in ax.get_lines() if line.get_marker() == "o"
    }
    for model in config["m7"]["removals_shown"]:
        for value in frames.select(strip, model=model)["value"]:
            assert round(float(value), 12) in drawn
    rows = frames.select(strip, learner="random_forest").set_index("model")
    spec_callout = config["m7"]["callouts"]["removal"]
    wanted = text_number(rows.loc["Full", "value"], config) + "\n→ "
    wanted += text_number(rows.loc[spec_callout["model"], "value"], config)
    assert [item.get_text() for item in ax.texts if item.get_gid() == "callout"] == [wanted]


def text_number(value, config):
    from rivwq.viz import text

    return text.number(value, "gain", config)


def test_panel_c_ticks_are_decile_numbers_and_the_regime_column(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    ax = next(ax for ax in spec.figure.axes if ax.get_xlabel() == config["m7"]["decile_axis_x"])
    labels = [label.get_text() for label in ax.get_xticklabels()]
    deciles = sorted(set(fig_m7.decile_values(tables, config)["decile"]))
    assert labels[:-1] == [str(decile) for decile in deciles]
    assert labels[-1].startswith("≥") and labels[-1].endswith("FNU")
    assert "Table S10" in spec.legend
