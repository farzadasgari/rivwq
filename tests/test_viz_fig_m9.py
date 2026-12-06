import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.patches import FancyArrowPatch

from rivwq.viz import fig_m9, output, panels, settings, style, text
from tests import support_viz as sv


def build(tmp_path, **options):
    config, tables = sv.write_world(tmp_path, **options)
    return fig_m9.build(sv.guard(tmp_path, config), config), config, tables


def arrows(spec) -> dict:
    return {
        patch.get_gid(): patch._posA_posB
        for ax in spec.figure.axes
        for patch in ax.patches
        if isinstance(patch, FancyArrowPatch) and (patch.get_gid() or "").startswith("arrow:")
    }


def test_title_counts_come_from_the_scores(tmp_path):
    spec, _, _ = build(tmp_path)
    assert "higher hit rate than R in 3 of 3 evaluable river groups" in spec.title
    assert "lower false-alarm ratio in 2 of the 3 groups" in spec.title


def event_axes(spec, config) -> dict:
    names = config["m9"]["axis_names"]
    return {
        metric: next(ax for ax in spec.figure.axes if ax.get_xlabel() == label)
        for metric, label in names.items()
    }


def headline_order(tables) -> list[str]:
    folds = tables["headline"]["fold_scores.csv"].query(
        "target == 'turbidity' and learner == 'random_forest'"
    )
    return list(folds.sort_values(["delta", "cv_group"])["cv_group"])


def test_event_rows_follow_the_turbidity_order_of_m4_and_end_with_the_mean(tmp_path):
    spec, config, tables = build(tmp_path)
    axes = event_axes(spec, config)
    labels = [label.get_text() for label in axes["hit_rate"].get_yticklabels()]
    evaluable = [group for group in headline_order(tables) if group in sv.GROUPS["turbidity"][1:]]
    names = [config["display_names"]["groups"][group] for group in evaluable]
    assert labels == [*names, config["m9"]["mean_label"]]


def test_event_arrows_run_from_r_to_full_on_one_row(tmp_path):
    spec, config, tables = build(tmp_path)
    scores = tables["e3"]["ext_e3_scores.csv"].query("learner == 'random_forest'")
    drawn = arrows(spec)
    for group in sv.GROUPS["turbidity"][1:]:
        rows = scores[scores["cv_group"] == group].set_index("model")
        for metric in fig_m9.METRICS:
            start, end = drawn[f"arrow:a:{group}:{metric}"]
            assert start[0] == rows.loc["R", metric] and end[0] == rows.loc["Full", metric]
            assert start[1] == end[1]


def test_mean_row_uses_the_summary_and_prints_r_then_full(tmp_path):
    spec, config, tables = build(tmp_path)
    summary = tables["e3"]["ext_e3_summary.csv"].query("learner == 'random_forest'")
    drawn = arrows(spec)
    axes = event_axes(spec, config)
    for metric in fig_m9.METRICS:
        row = summary[summary["metric"] == metric].iloc[0]
        start, end = drawn[f"arrow:a:mean:{metric}"]
        assert start[0] == row.macro_second and end[0] == row.macro_first
        shown = f"{text.number(row.macro_second, 'hit_rate', config)} → "
        shown += text.number(row.macro_first, "hit_rate", config)
        assert shown in [item.get_text() for item in axes[metric].texts]


def interval_axes(spec, config) -> list:
    return [ax for ax in spec.figure.axes if ax.get_ylabel() == config["m9"]["axis_coverage"]]


def test_interval_panels_draw_groups_without_arrows_and_one_pooled_arrow(tmp_path):
    spec, config, tables = build(tmp_path)
    coverage = tables["e4"]["ext_e4_coverage.csv"].query(
        "learner == 'random_forest' and method == 'binned' and level == 0.9"
    )
    drawn = arrows(spec)
    for letter in fig_m9.PANELS.values():
        assert [key for key in drawn if key.startswith(f"arrow:{letter}:")] == [
            f"arrow:{letter}:pooled"
        ]
    points = set()
    for ax in interval_axes(spec, config):
        for line in ax.get_lines():
            points |= set(zip(line.get_xdata(), line.get_ydata(), strict=True))
    for row in coverage.itertuples():
        assert (row.mean_width, row.coverage) in points
    assert config["m9"]["level_b"] == 0.9


def test_pooled_arrow_uses_the_summary_and_is_drawn_larger(tmp_path):
    spec, config, tables = build(tmp_path)
    summary = tables["e4"]["ext_e4_summary.csv"].query(
        "learner == 'random_forest' and method == 'binned' and level == 0.9"
    )
    drawn = arrows(spec)
    for target, letter in fig_m9.PANELS.items():
        rows = summary[summary["target"] == target].set_index("feature_set")
        start, end = drawn[f"arrow:{letter}:pooled"]
        assert start == (rows.loc["R", "pooled_mean_width"], rows.loc["R", "pooled_coverage"])
        assert end == (rows.loc["Full", "pooled_mean_width"], rows.loc["Full", "pooled_coverage"])
    sizes = {
        line.get_markersize()
        for ax in spec.figure.axes
        for line in ax.get_lines()
        if line.get_marker() not in (None, "None", "")
    }
    assert config["markers_pt"]["pooled_outlined"] in sizes
    assert config["markers_pt"]["pooled_outlined"] > config["markers_pt"]["group_point_b"]


def outlined_axes(spec) -> list:
    return [
        ax
        for ax in spec.figure.axes
        if any(line.get_gid() == panels.OUTLINED_GID for line in ax.get_lines())
    ]


def test_pooled_markers_are_outlined_and_drawn_above_every_group_marker(tmp_path):
    spec, config, _ = build(tmp_path)
    found = outlined_axes(spec)
    assert len(found) == 2
    for ax in found:
        pooled = [line for line in ax.get_lines() if line.get_gid() == panels.OUTLINED_GID]
        groups = [
            line
            for line in ax.get_lines()
            if line.get_gid() != panels.OUTLINED_GID and line.get_marker() not in (None, "None", "")
        ]
        assert groups
        lowest = min(line.get_zorder() for line in pooled)
        assert all(line.get_zorder() < lowest for line in groups)
        outer = [
            line
            for line in pooled
            if line.get_markersize() == config["markers_pt"]["pooled_outlined"]
        ]
        assert len(outer) == 2
        for line in outer:
            assert to_hex(line.get_markeredgecolor()) == config["palette"]["ink"]
            assert line.get_markeredgewidth() == config["markers_pt"]["edge"]
        arrow_z = [patch.get_zorder() for patch in ax.patches if isinstance(patch, FancyArrowPatch)]
        assert len(arrow_z) == 1
        assert arrow_z[0] < lowest


def test_open_pooled_markers_keep_a_ring_in_the_model_colour(tmp_path):
    config = settings.load()
    fig = style.new_figure(config, "single", 60)
    ax = style.axes_mm(fig, 18, 14, 50, 36)
    panels.outlined_marker(ax, (0.5, 0.5), "Full", "hist_gradient_boosting", config, 6)
    outer, inner = ax.get_lines()
    assert to_hex(outer.get_markeredgecolor()) == config["palette"]["ink"]
    assert to_hex(outer.get_markerfacecolor()) == config["palette"]["surface"]
    assert to_hex(inner.get_markeredgecolor()) == style.set_spec(config, "Full")["colour"]
    assert inner.get_markersize() < outer.get_markersize()


def test_width_ratio_is_the_ratio_of_the_pooled_mean_widths(tmp_path):
    spec, config, tables = build(tmp_path)
    summary = tables["e4"]["ext_e4_summary.csv"].query(
        "learner == 'random_forest' and method == 'binned' and level == 0.9"
    )
    for target in fig_m9.PANELS:
        widths = summary[summary["target"] == target].set_index("feature_set")
        wanted = widths.loc["Full", "pooled_mean_width"] / widths.loc["R", "pooled_mean_width"]
        assert fig_m9.pooled_width_ratio(summary[summary["target"] == target]) == wanted
    shown = text.number(wanted, "width_ratio", config)
    assert shown != text.number(0.45, "width_ratio", config)
    callouts = [
        item.get_text()
        for ax in interval_axes(spec, config)
        for item in ax.texts
        if item.get_gid() == "callout"
    ]
    assert callouts == [f"Pooled width,\nFull / R: {shown}"] * 2
    assert f"Full / R, of {shown} and {shown}" in spec.legend


def test_pooled_rows_are_not_groups_and_every_group_is_drawn(tmp_path):
    spec, _, _ = build(tmp_path)
    assert "pooled" not in spec.plotted_groups
    assert set(sv.GROUPS["turbidity"]) <= spec.plotted_groups
    assert set(spec.source["panel"]) == {"a", "b", "c"}


def test_not_evaluable_groups_are_named_in_the_legend(tmp_path):
    spec, _, _ = build(tmp_path)
    assert "not evaluable: Broad" in spec.legend
    assert "averaged over 5 learner seeds" in spec.legend


def test_defined_false_alarm_ratios_give_one_sentence_and_no_nd_column(tmp_path):
    spec, config, _ = build(tmp_path)
    assert config["m9"]["undefined_none"] in spec.legend
    far = event_axes(spec, config)["false_alarm_ratio"]
    labels = [label.get_text() for label in far.get_xticklabels()]
    assert config["m9"]["undefined_label"] not in labels


def test_undefined_false_alarm_ratio_is_drawn_at_nd_without_an_arrow(tmp_path):
    spec, config, _ = build(tmp_path, undefined=True)
    group = sv.GROUPS["turbidity"][1]
    name = config["display_names"]["groups"][group]
    assert (
        f"n.d. (not defined): R predicted no event in {name} with any seed, so its "
        "false-alarm ratio is undefined; this pair has no arrow."
    ) in spec.legend
    assert config["m9"]["undefined_elsewhere"] not in spec.legend
    assert config["m9"]["undefined_none"] not in spec.legend
    far = event_axes(spec, config)["false_alarm_ratio"]
    labels = [label.get_text() for label in far.get_xticklabels()]
    assert config["m9"]["undefined_label"] in labels
    assert f"arrow:a:{group}:false_alarm_ratio" not in arrows(spec)
    nd_x = config["m9"]["layout"]["undefined_x"]
    at_nd = [
        line
        for line in far.get_lines()
        if line.get_marker() not in (None, "None", "") and line.get_xdata()[0] == nd_x
    ]
    assert len(at_nd) == 1
    assert "lower false-alarm ratio in 1 of the 2 groups" in spec.title


def test_partly_undefined_seeds_add_the_elsewhere_sentence():
    config = settings.load()
    scores = pd.DataFrame(
        {
            "cv_group": ["kansas", "kansas", "missouri", "missouri"],
            "model": ["R", "Full", "R", "Full"],
            "false_alarm_ratio": [float("nan"), 0.2, 0.3, 0.4],
            "false_alarm_ratio_not_defined_seeds": [5, 0, 2, 0],
        }
    )
    note = fig_m9.undefined_note(scores, config)
    assert note.startswith("n.d. (not defined): R predicted no event in Kansas with any seed")
    assert note.endswith(config["m9"]["undefined_elsewhere"])
    assert fig_m9.undefined_counts(scores) == {"n_rows": 4, "n_partial": 1, "n_none": 1}
    scores.loc[2, "false_alarm_ratio_not_defined_seeds"] = 0
    assert not fig_m9.undefined_note(scores, config).endswith(config["m9"]["undefined_elsewhere"])


def test_a_group_name_with_and_is_written_as_a_group():
    assert fig_m9.group_list(["Connecticut", "Delaware and Schuylkill"]) == (
        "Connecticut and the Delaware and Schuylkill group"
    )
    assert fig_m9.group_list(["Broad"]) == "Broad"
    assert fig_m9.group_list(["A", "B", "C"]) == "A, B and C"


def test_build_checks_pass_with_the_extension_status(tmp_path):
    spec, config, _ = build(tmp_path / "in")
    assert spec.status == text.figure_status("m9", config)
    assert spec.legend.count(config["status_texts"]["main_extension"]) == 1
    target = tmp_path / "out"
    target.mkdir()
    output.write_figure(spec, target, config)
