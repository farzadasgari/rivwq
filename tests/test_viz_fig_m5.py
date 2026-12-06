import pytest

from rivwq.viz import checks, fig_m5, frames, output, predictions, settings
from tests import support_viz as sv


@pytest.fixture
def built(tmp_path, monkeypatch):
    config, tables = sv.write_world(tmp_path / "in")
    config = sv.write_prediction_world(tmp_path / "in", config)
    monkeypatch.setattr(predictions, "observed_raw", lambda path, run: sv.observed_series())
    spec = fig_m5.build(sv.guard(tmp_path / "in", config), config)
    return spec, config, tables


def test_hexagon_counts_add_up_to_the_rows_of_each_panel(built):
    spec, _, _ = built
    hexagons = spec.source.query("kind == 'hexagon'")
    for (target, model), rows in hexagons.groupby(["target", "model"]):
        assert rows["count"].sum() == sv.PREDICTION_ROWS * len(sv.GROUPS[target]), (target, model)


def test_title_gains_come_from_the_headline_comparisons(built):
    spec, _, tables = built
    row = (
        tables["headline"]["comparisons.csv"]
        .query("comparison == 'Full_vs_R' and learner == 'random_forest'")
        .query("target == 'turbidity'")
        .iloc[0]
    )
    assert f"was {row.gain:.3f} and" in spec.title


def test_no_new_statistic_is_printed(built):
    spec, _, _ = built
    shown = " ".join([*checks.visible_texts(spec.figure), spec.legend])
    for word in ("R²", "RMSE", "R2 ", "NSE"):
        assert word not in shown


def test_every_group_is_drawn_and_the_build_checks_pass(built, tmp_path):
    spec, config, _ = built
    assert {"taku", "saginaw"} <= spec.plotted_groups
    target = tmp_path / "out"
    target.mkdir()
    record = output.write_figure(spec, target, config)
    assert "m5_observed_against_predicted.tiff" in record["files"]


def test_no_status_line_and_short_set_names_only(built):
    spec, config, _ = built
    assert spec.status == []
    for line in config["status_texts"].values():
        assert line not in spec.legend
    shown = checks.visible_texts(spec.figure)
    assert {"R", "Full"} <= set(shown)
    long_names = set(config["display_names"]["set_readable"].values())
    assert not long_names & set(shown)
    bold = [
        item.get_text()
        for item in spec.figure.findobj(lambda artist: hasattr(artist, "get_fontweight"))
        if hasattr(item, "get_text") and item.get_fontweight() == "bold"
    ]
    assert sorted(bold) == ["a", "b"]


def test_observed_density_has_the_area_of_the_histogram_within_one_percent(built):
    spec, config, _ = built
    densities = spec.source.query("kind == 'observed_density'")
    assert not densities.empty
    assert (densities["area_ratio_to_histogram"].sub(1).abs() <= 0.01).all()
    assert config["m5"]["kde_area_tolerance"] == 0.01


def test_density_scaling_on_known_values():
    import numpy as np

    config = settings.load()
    values = np.array([0.1, 0.4, 0.5, 0.55, 0.9, 1.3])
    counts, edges = fig_m5.histogram(values, (0.0, 1.5), config)
    grid, curve = fig_m5.kde_curve(values, (0.0, 1.5), counts, edges, config)
    assert fig_m5.area_ratio(counts, edges, grid, curve) == pytest.approx(1, abs=0.01)
    assert counts.sum() == len(values)


def test_a_density_with_a_different_area_is_refused():
    import numpy as np

    config = settings.load()
    counts, edges = np.array([2, 2]), np.array([0.0, 1.0, 2.0])
    grid = np.linspace(0, 2, 5)
    with pytest.raises(frames.FrameError):
        fig_m5.assert_areas_agree(counts, edges, grid, np.full(5, 3.0), config)


def test_no_right_marginal_and_the_key_is_drawn(built):
    spec, config, _ = built
    assert config["m5"]["marginal_key"] in checks.visible_texts(spec.figure)
    assert not spec.source["kind"].eq("histogram_observed").any()
