from rivwq.viz import fig_m9, output
from tests import support_viz as sv


def build(tmp_path):
    config, tables = sv.write_world(tmp_path)
    return fig_m9.build(sv.guard(tmp_path, config), config), config, tables


def test_event_message_counts_come_from_the_scores(tmp_path):
    (events, _), _, _ = build(tmp_path)
    assert "higher hit rate than R in 3 of 3 river groups" in events.messages[0]
    assert "lower false-alarm ratio in 2 of 3" in events.messages[0]


def test_event_panel_shows_full_and_r_only(tmp_path):
    (events, _), _, _ = build(tmp_path)
    assert set(events.source["model"]) == {"Full", "R"}
    assert "Rating baseline A is not part of this panel" in events.caption


def test_not_evaluable_groups_are_named_in_the_caption(tmp_path):
    (events, _), _, _ = build(tmp_path)
    assert "not evaluable: Broad" in events.caption


def test_pooled_width_is_not_a_group_and_every_group_is_drawn(tmp_path):
    (_, coverage), _, tables = build(tmp_path)
    assert "pooled" not in coverage.plotted_groups
    assert {"taku", "saginaw"} <= coverage.plotted_groups
    pooled = coverage.source.query("cv_group == 'pooled'")
    assert set(pooled["width_ratio"]) == {0.45}
    assert "pooled width ratio Full / R 0.45 and 0.45" in coverage.messages[0]


def test_each_panel_has_its_own_message_and_status(tmp_path):
    (events, coverage), config, _ = build(tmp_path)
    assert len(events.messages) == 1 and len(coverage.messages) == 1
    for spec in (events, coverage):
        assert config["status_lines"]["extension"] in spec.caption


def test_build_checks_pass(tmp_path):
    specs, config, _ = build(tmp_path / "in")
    target = tmp_path / "out"
    target.mkdir()
    for spec in specs:
        output.write_figure(spec, target, config)
