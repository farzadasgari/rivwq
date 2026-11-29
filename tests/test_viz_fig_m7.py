import math

import pytest
from matplotlib.patches import Rectangle

from rivwq.viz import checks, fig_m7, frames, output
from tests import support_viz as sv


def tables_and_config(tmp_path):
    config, _ = sv.write_world(tmp_path)
    return fig_m7.load(sv.guard(tmp_path, config)), config


def test_cell_text_prints_the_true_value_while_the_colour_is_clipped(tmp_path):
    tables, config = tables_and_config(tmp_path)
    skill = tables["skill"]
    mask = (skill.model == "S") & (skill.target == "turbidity") & (skill.learner == "random_forest")
    skill.loc[mask & (skill.reference == "R"), "macro_skill"] = -2.5
    spec = fig_m7.draw(tables, config)
    assert "-2.50" in checks.visible_texts(spec.figure)
    colours, norm = fig_m7.skill_colours(config)
    cells = [patch for patch in spec.figure.axes[0].patches if isinstance(patch, Rectangle)]
    assert any(patch.get_facecolor() == colours(norm(-1.0)) for patch in cells)
    assert (
        frames.one_row(
            spec.source, panel="a", model="S", target="turbidity", design="headline"
        ).value
        == -2.5
    )


def test_strip_names_the_removed_block_with_the_largest_drop(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    assert spec.messages[1].startswith("Removing the spectral indices lowers")
    strip = spec.source.query("panel == 'b'")
    full = strip.query("model == 'Full'").iloc[0]
    row = (
        tables["comparisons"]
        .query("comparison == 'Full_vs_R' and target == 'dissolved_oxygen'")
        .query("learner == 'random_forest'")
        .iloc[0]
    )
    assert full.value == row.gain
    assert full.interval_lower == pytest.approx(1 - math.exp(row.interval_upper))


def test_decile_message_counts_deciles_from_the_file(tmp_path):
    tables, config = tables_and_config(tmp_path)
    spec = fig_m7.draw(tables, config)
    assert "in 9 of 10 turbidity deciles" in spec.messages[2]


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
    assert f"with its {level}% group bootstrap interval" in spec.caption
