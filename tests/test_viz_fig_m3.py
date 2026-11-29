import math

import pytest

from rivwq.viz import checks, fig_m3, output
from tests import support_viz as sv


def build(tmp_path, **options):
    config, tables = sv.write_world(tmp_path, **options)
    return fig_m3.build(sv.guard(tmp_path, config), config), config, tables


def test_plotted_ratio_and_printed_gain_equal_the_headline_file(tmp_path):
    spec, _, tables = build(tmp_path)
    source = spec.source
    for row in (
        tables["headline"]["comparisons.csv"].query("comparison == 'Full_vs_R'").itertuples()
    ):
        plotted = source.query(
            "design == 'headline' and row_kind == 'summary' and target == @row.target "
            "and learner == @row.learner"
        ).iloc[0]
        assert plotted.ratio == pytest.approx(math.exp(row.mean_delta), abs=1e-15)
        assert plotted.gain == row.gain
        assert plotted.interval_lower_ratio == pytest.approx(math.exp(row.interval_lower))


def test_out_of_time_rows_use_the_results_file(tmp_path):
    spec, _, tables = build(tmp_path)
    results = tables["oot_scoring"]["results.csv"]
    for row in results.itertuples():
        plotted = spec.source.query(
            "design == @row.code_name and row_kind == 'summary' and target == @row.target "
            "and learner == @row.learner"
        ).iloc[0]
        assert plotted.gain == row.gain


def test_taku_and_saginaw_are_drawn_and_marked_when_not_included(tmp_path):
    spec, _, _ = build(tmp_path)
    assert {"taku", "saginaw"} <= spec.plotted_groups
    marked = spec.source.query("row_kind == 'group' and included == False")
    assert set(marked["cv_group"]) == {"taku"}


def test_message_leads_with_the_headline_and_adds_the_same_direction_sentence(tmp_path):
    spec, config, _ = build(tmp_path)
    assert spec.messages[0].startswith("Under leave-one-river-group-out")
    assert spec.messages[1].startswith("Same direction in the out-of-time years")


def test_message_reports_rows_on_the_other_side_of_one(tmp_path):
    spec, _, _ = build(tmp_path, flip=True)
    assert "in 1 of 6 scenario and target rows" in spec.messages[1]


def test_middle_rung_label_and_status_lines(tmp_path):
    spec, config, _ = build(tmp_path)
    visible = " ".join(text.replace("\n", " ") for text in checks.visible_texts(spec.figure))
    assert "including the held-out group" in visible
    for key in ("headline", "ladder", "rung", "out_of_time", "out_of_time_run_mode"):
        assert config["status_lines"][key] in spec.caption


def test_every_build_check_passes_and_outputs_are_written(tmp_path):
    spec, config, _ = build(tmp_path / "in")
    target = tmp_path / "out"
    target.mkdir()
    record = output.write_figure(spec, target, config)
    assert "m3_headline_across_designs.pdf" in record["files"]


def test_caption_has_no_seed_range_bar_sentence_and_the_csv_keeps_the_range(tmp_path):
    spec, _, _ = build(tmp_path)
    assert "Grey bar" not in spec.caption
    random_rows = spec.source.query("design == 'random_5_fold' and row_kind == 'summary'")
    assert random_rows["seed_min_ratio"].notna().all()
