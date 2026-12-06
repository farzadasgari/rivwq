import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from rivwq.viz import colour, fig_m4, frames, maps, settings, style

CONFIG = settings.load()


def headline_tables(shift: float = 0.0) -> dict:
    groups = {"kansas": -1.2, "saginaw": 0.28, "taku": -0.18}
    folds, blocks = [], []
    for group, delta in groups.items():
        common = {
            "cv_group": group,
            "model": "Full",
            "reference": "R",
            "target": "turbidity",
            "learner": "random_forest",
        }
        folds.append({**common, "delta": delta, "included": True, "test_rows": 100})
        blocks.append(
            {
                **common,
                "delta": delta + shift,
                "interval_lower": delta - 0.2,
                "interval_upper": delta + 0.2,
            }
        )
    return {"folds": pd.DataFrame(folds), "blocks": pd.DataFrame(blocks)}


def test_group_scores_join_both_files_and_flag_groups_not_better():
    scores = fig_m4.group_scores(headline_tables(), CONFIG, "turbidity")
    assert set(scores.loc[scores["not_better"], "cv_group"]) == {"saginaw"}
    assert scores.set_index("cv_group").loc["kansas", "ratio"] == pytest.approx(math.exp(-1.2))


def test_a_delta_that_differs_between_the_two_files_is_refused():
    with pytest.raises(frames.FrameError, match="differs"):
        fig_m4.group_scores(headline_tables(shift=0.01), CONFIG, "turbidity")


def test_groups_are_sorted_by_ratio_then_name():
    scores = fig_m4.group_scores(headline_tables(), CONFIG, "turbidity")
    assert list(fig_m4.ordered(scores, CONFIG)["cv_group"]) == ["kansas", "taku", "saginaw"]


def test_each_scored_group_gets_one_basin_set():
    scores = fig_m4.group_scores(headline_tables(), CONFIG, "turbidity")
    stations = gpd.GeoDataFrame(
        {
            "cv_group": ["kansas", "kansas", "saginaw", "taku"],
            "basin_group": ["1027", "1027", "0408", "1901"],
            "layer": "core",
            "turbidity": True,
        },
        geometry=[Point(0, 0), Point(0.5, 0.5), Point(2, 0), Point(4, 0)],
        crs=maps.GEOGRAPHIC,
    )
    huc4 = gpd.GeoDataFrame(
        {"huc4": ["1027", "0408", "1901"]},
        geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1), box(4, 0, 5, 1)],
        crs=maps.GEOGRAPHIC,
    )
    tables = {"stations": stations, "layers": {"huc4": huc4}}
    basins, chosen = fig_m4.target_basins(tables, CONFIG, "turbidity", scores)
    assert sorted(basins["cv_group"]) == ["kansas", "saginaw", "taku"]
    assert len(basins) == 3 and basins["delta"].notna().all()


def test_a_scored_group_without_a_primary_station_is_refused():
    scores = fig_m4.group_scores(headline_tables(), CONFIG, "turbidity")
    stations = gpd.GeoDataFrame(
        {"cv_group": ["kansas"], "basin_group": ["1027"], "layer": "core", "turbidity": True},
        geometry=[Point(0, 0)],
        crs=maps.GEOGRAPHIC,
    )
    huc4 = gpd.GeoDataFrame({"huc4": ["1027"]}, geometry=[box(0, 0, 1, 1)], crs=maps.GEOGRAPHIC)
    with pytest.raises(maps.MapJoinError, match="without a primary station"):
        fig_m4.target_basins(
            {"stations": stations, "layers": {"huc4": huc4}}, CONFIG, "turbidity", scores
        )


def test_ratios_take_the_classed_colours_and_one_is_the_first_crimson_class():
    colours = colour.classed_colours(CONFIG)
    found = fig_m4.ratio_colours(np.log([0.05, 0.15, 0.999, 1.0, 1.3]), CONFIG)
    expected = [colours[0], colours[1], colours[5], colours[6], colours[7]]
    for shown, wanted in zip(found, expected, strict=True):
        assert np.allclose(shown[:3], wanted)


def test_each_interval_line_is_drawn_above_its_marker():
    scores = fig_m4.group_scores(headline_tables(), CONFIG, "turbidity")
    fig = style.new_figure(CONFIG, "double", CONFIG["m4"]["height_mm"])
    ax, rows = fig_m4.draw_caterpillar(fig, scores, 45.0, (0.1, 2.0), CONFIG, "Turbidity")
    intervals = [line for line in ax.get_lines() if line.get_gid() == fig_m4.INTERVAL_GID]
    points = [line for line in ax.get_lines() if line.get_marker() == "o"]
    assert len(intervals) == len(points) == len(rows)
    for interval in intervals:
        y = interval.get_ydata()[0]
        own = [point for point in points if point.get_ydata()[0] == y]
        assert len(own) == 1
        assert interval.get_zorder() > own[0].get_zorder()
        assert interval.get_linewidth() == CONFIG["lines_pt"]["minimum"]
        assert interval.get_color() == CONFIG["palette"]["ink_secondary"]
        assert interval.get_marker() == "|"
        assert own[0].get_markersize() < CONFIG["markers_pt"]["summary"]


def test_one_group_not_better_for_both_targets_is_named_once():
    frame = pd.DataFrame({"cv_group": ["saginaw", "kansas"], "not_better": [True, False]})
    sentence = fig_m4.not_better_sentence({"turbidity": frame, "dissolved_oxygen": frame}, CONFIG)
    assert sentence == "The ratio was 1 or more only in Saginaw, for both targets."


def test_different_groups_not_better_are_named_per_target():
    first = pd.DataFrame({"cv_group": ["saginaw", "kansas"], "not_better": [True, False]})
    second = pd.DataFrame({"cv_group": ["saginaw", "kansas"], "not_better": [False, True]})
    sentence = fig_m4.not_better_sentence({"turbidity": first, "dissolved_oxygen": second}, CONFIG)
    assert (
        sentence
        == "The ratio was 1 or more in Saginaw for turbidity and in Kansas for dissolved oxygen."
    )
