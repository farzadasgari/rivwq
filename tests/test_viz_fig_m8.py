import math

import pytest

from rivwq.viz import checks, colour, fig_m8, output, text
from tests import support_viz as sv


def build(tmp_path, **options):
    config, tables = sv.write_world(tmp_path, **options)
    return fig_m8.build(sv.guard(tmp_path, config), config), config, tables


def matrix_of(spec):
    return spec.source[spec.source["panel"] == "b"]


def gains_of(spec):
    return spec.source[spec.source["panel"] == "a"]


def test_matrix_has_every_group_and_every_column(tmp_path):
    spec, config, _ = build(tmp_path)
    matrix = matrix_of(spec)
    columns = set(zip(matrix["target"], matrix["reference"], strict=True))
    assert columns == set(fig_m8.column_keys(config))
    for target, reference in fig_m8.column_keys(config):
        cells = matrix[(matrix["target"] == target) & (matrix["reference"] == reference)]
        assert sorted(cells["cv_group"]) == sorted(sv.GROUPS[target])
        assert sorted(cells["row"]) == list(range(len(sv.GROUPS[target])))
    assert spec.plotted_groups == set(sv.GROUPS["turbidity"])


def test_matrix_rows_follow_the_headline_order(tmp_path):
    spec, config, tables = build(tmp_path)
    matrix = matrix_of(spec)
    for target in config["targets"]["order"]:
        expected = fig_m8.group_order(
            {"folds": tables["headline"]["fold_scores.csv"]}, config, target
        )
        cells = matrix[matrix["target"] == target].drop_duplicates("cv_group").sort_values("row")
        assert list(cells["cv_group"]) == expected


def test_cell_ratios_equal_the_group_files(tmp_path):
    spec, _, tables = build(tmp_path)
    e1 = tables["e1"]["ext_e1_group_scores.csv"]
    e2 = tables["e2"]["ext_e2_group_scores.csv"]
    for cell in matrix_of(spec).itertuples():
        source = e2 if cell.reference == fig_m8.DESCRIPTORS else e1
        row = source[
            (source["model"] == "Full")
            & (source["reference"] == cell.reference)
            & (source["target"] == cell.target)
            & (source["learner"] == cell.learner)
            & (source["cv_group"] == cell.cv_group)
        ]
        assert len(row) == 1
        assert cell.delta == row.iloc[0]["delta"]
        assert cell.ratio == pytest.approx(math.exp(row.iloc[0]["delta"]), abs=1e-15)


def test_gains_equal_the_comparison_files_for_both_learners(tmp_path):
    spec, config, tables = build(tmp_path)
    gains = gains_of(spec)
    assert len(gains) == len(fig_m8.column_keys(config)) * len(config["learners"]["order"])
    for row in gains.itertuples():
        if row.reference == fig_m8.DESCRIPTORS:
            frame = tables["e2"]["ext_e2_comparisons.csv"]
            match = frame[(frame["target"] == row.target)]
        else:
            frame = tables["e1"]["ext_e1_comparisons.csv"]
            match = frame[frame["scheme"] == "headline"]
        match = match[
            (match["comparison"] == f"Full_vs_{row.reference}") & (match["learner"] == row.learner)
        ]
        assert len(match) == 1
        assert row.gain == match.iloc[0]["gain"]
        assert row.mean_delta == match.iloc[0]["mean_delta"]


def test_strongest_form_is_the_largest_mean_delta(tmp_path):
    spec, config, tables = build(tmp_path)
    assert spec.notes["strongest_form"] == "F4"
    row = (
        tables["e1"]["ext_e1_comparisons.csv"]
        .query("comparison == 'Full_vs_F4' and learner == 'random_forest'")
        .iloc[0]
    )
    sentence = text.fill(
        config["m8"]["strongest"],
        {
            "form": config["m8"]["form_names"]["F4"],
            "gain": text.number(row.gain, "gain", config),
        },
        config,
    )
    assert sentence in spec.legend
    assert "gave another strongest form" not in spec.legend


def test_a_second_sentence_appears_when_the_other_learner_differs(tmp_path):
    spec, config, _ = build(tmp_path, best_second="F2")
    assert "Gradient boosting gave another strongest form" in spec.legend
    assert config["m8"]["form_names"]["F2"] in spec.legend


def test_no_text_is_bold_outside_the_panel_letters(tmp_path):
    spec, _, _ = build(tmp_path)
    bold = [
        item.get_text()
        for item in spec.figure.findobj(lambda artist: hasattr(artist, "get_fontweight"))
        if hasattr(item, "get_text") and item.get_fontweight() == "bold"
    ]
    assert sorted(bold) == ["a", "b"]


def test_build_checks_pass_and_the_status_line_is_in_the_legend(tmp_path):
    spec, config, _ = build(tmp_path / "in")
    assert spec.status == text.figure_status("m8", config)
    assert config["status_texts"]["main_extension"] in spec.legend
    assert "Full / reference" in " ".join(checks.visible_texts(spec.figure))
    target = tmp_path / "out"
    target.mkdir()
    output.write_figure(spec, target, config)


@pytest.mark.parametrize(
    ("ratio", "index"), [(0.194, 1), (0.1996, 2), (0.204, 2), (0.999, 6), (1.3, 7)]
)
def test_cells_take_the_class_of_their_printed_ratio(ratio, index):
    config = sv.settings_load()
    fill, _ = fig_m8.cell_style(ratio, config)
    assert (fill == colour.classed_colours(config)[index]).all()


def test_every_cell_text_pair_is_checked_for_contrast(tmp_path):
    spec, config, _ = build(tmp_path)
    assert len(spec.contrasts) == len(matrix_of(spec))
    white = config["palette"]["surface"]
    shown = {colour.rgb_to_hex(ink) for ink, _ in spec.contrasts}
    assert shown <= {white, config["palette"]["ink"]}


def test_gain_strip_is_panel_a_above_the_matrix(tmp_path):
    spec, config, _ = build(tmp_path)
    letters = {
        item.get_text(): item.get_position()[1]
        for item in spec.figure.texts
        if item.get_fontweight() == "bold"
    }
    assert letters["a"] > letters["b"]
    strips = [
        ax for ax in spec.figure.axes if ax.get_title(loc="center") or ax.get_title(loc="right")
    ]
    matrix = min(spec.figure.axes, key=lambda ax: ax.get_position().y0)
    assert strips and all(ax.get_position().y0 > matrix.get_position().y1 for ax in strips)


def test_source_panel_letters_match_the_figure(tmp_path):
    spec, _, _ = build(tmp_path)
    assert set(matrix_of(spec).columns) >= {"cv_group", "ratio"}
    assert matrix_of(spec)["cv_group"].notna().all()
    assert gains_of(spec)["gain"].notna().all()
    assert set(spec.source["panel"]) == {"a", "b"}


def test_both_gain_strips_carry_their_own_tick_labels(tmp_path):
    spec, config, _ = build(tmp_path)
    strips = [
        ax for ax in spec.figure.axes if ax.get_title(loc="center") or ax.get_title(loc="right")
    ]
    assert len(strips) == 2
    wanted = [text.tick(value) for value in config["m8"]["layout"]["gain_yticks"]]
    for ax in strips:
        assert [label.get_text() for label in ax.get_yticklabels()] == wanted
