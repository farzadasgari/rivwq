import math

import pytest

from rivwq.viz import fig_m8, output
from tests import support_viz as sv


def build(tmp_path, **options):
    config, tables = sv.write_world(tmp_path, **options)
    return fig_m8.build(sv.guard(tmp_path, config), config), config, tables


def test_strongest_form_is_the_largest_mean_delta(tmp_path):
    spec, config, tables = build(tmp_path)
    assert "(NDTI index)" in spec.messages[0]
    row = (
        tables["e1"]["ext_e1_comparisons.csv"]
        .query("comparison == 'Full_vs_F4' and learner == 'random_forest'")
        .iloc[0]
    )
    assert f"MSE ratio of {math.exp(row.mean_delta):.2f}" in spec.messages[0]
    assert len(spec.messages) == 2


def test_a_second_sentence_appears_when_the_other_learner_differs(tmp_path):
    spec, _, _ = build(tmp_path, best_second="F2")
    assert spec.messages[1].startswith("With gradient boosting the strongest form is near-infrared")


def test_plotted_ratio_and_gain_equal_the_files(tmp_path):
    spec, _, tables = build(tmp_path)
    for name, frame in (("e1", "ext_e1_comparisons.csv"), ("e2", "ext_e2_comparisons.csv")):
        for row in tables[name][frame].query("learner == 'random_forest'").itertuples():
            if row.comparison.startswith("O_"):
                continue
            plotted = spec.source.query(
                "row_kind == 'summary' and comparison == @row.comparison and target == @row.target"
            ).iloc[0]
            assert plotted.ratio == pytest.approx(math.exp(row.mean_delta), abs=1e-15)
            assert plotted.gain == row.gain


def test_colour_follows_the_numerator_and_groups_are_drawn(tmp_path):
    spec, _, _ = build(tmp_path)
    summary = spec.source.query("row_kind == 'summary'")
    assert set(summary.query("comparison == 'R_D_vs_R'")["set_colour"]) == {"R_D"}
    assert set(summary.query("comparison == 'Full_vs_R_D'")["set_colour"]) == {"Full"}
    assert set(summary.query("comparison == 'R_vs_F1'")["set_colour"]) == {"R"}
    assert {"taku", "saginaw"} <= spec.plotted_groups


def test_build_checks_pass(tmp_path):
    spec, config, _ = build(tmp_path / "in")
    target = tmp_path / "out"
    target.mkdir()
    output.write_figure(spec, target, config)
