import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from rivwq.validation import ext_e5 as e5
from rivwq.validation import splits as sp
from tests import support_extension as sx

CONFIG = sx.config()
RADIUS = CONFIG["e5"]["earth_radius_km"]
CAVEAT = ["01463500", "040851385", "09180500"]
TAKU = "15041200"


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return sx.shared(tmp_path_factory)


@pytest.fixture(scope="module")
def tables(synthetic):
    return e5.e5_tables(sx.package_context(synthetic))


def points() -> dict:
    return e5.gauge_points(sx.REPO_ROOT / CONFIG["inputs"]["gauges"], "site_no")


def test_haversine_known_distances():
    assert e5.haversine_km(0.0, 0.0, 0.0, 1.0, RADIUS) == pytest.approx(2 * math.pi * RADIUS / 360)
    assert e5.haversine_km(0.0, 0.0, 1.0, 0.0, RADIUS) == pytest.approx(2 * math.pi * RADIUS / 360)
    assert e5.haversine_km(90.0, 0.0, -90.0, 0.0, RADIUS) == pytest.approx(math.pi * RADIUS)
    assert e5.haversine_km(0.0, 0.0, 0.0, 180.0, RADIUS) == pytest.approx(math.pi * RADIUS)
    assert e5.haversine_km(12.3, 45.6, 12.3, 45.6, RADIUS) == 0.0
    assert RADIUS == 6371.0088


def test_haversine_is_symmetric_and_uses_the_config_radius():
    first = e5.haversine_km(39.1, -96.3, 58.5, -133.7, RADIUS)
    assert first == pytest.approx(e5.haversine_km(58.5, -133.7, 39.1, -96.3, RADIUS))
    assert e5.haversine_km(39.1, -96.3, 58.5, -133.7, 2 * RADIUS) == pytest.approx(2 * first)


def test_gauge_distances_of_the_config_match_report_26():
    found = points()
    kansas_missouri = e5.haversine_km(*found["06892518"], *found["06818000"], RADIUS)
    assert kansas_missouri == pytest.approx(78.843284, abs=1e-5)
    taku_big_blue = e5.haversine_km(*found[TAKU], *found["06887000"], RADIUS)
    assert taku_big_blue == pytest.approx(3388.740756, abs=1e-5)


def test_spearman_equals_scipy_with_ties():
    rng = np.random.default_rng(5)
    for _ in range(20):
        first = rng.integers(0, 6, 13).astype(float)
        second = rng.normal(size=13)
        expected = stats.spearmanr(first, second).statistic
        assert e5.spearman(first, second) == pytest.approx(expected)


def test_spearman_is_not_defined_for_a_constant_side():
    assert math.isnan(e5.spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
    assert math.isnan(e5.spearman([1.0], [2.0]))


def test_group_distance_is_the_minimum_over_the_held_out_stations():
    stations = pd.DataFrame(
        {
            "fold": ["g"] * 4,
            "role": [sp.TEST, sp.TEST, sp.TRAIN, sp.TRAIN],
            sp.SITE: ["s1", "s2", "t1", "t2"],
        }
    )
    located = {"s1": (0.0, 0.0), "s2": (0.0, 10.0), "t1": (0.0, 12.0), "t2": (0.0, -5.0)}
    found = e5.group_distances(stations, located, RADIUS).iloc[0]
    assert found["held_out_station"] == "s2" and found["nearest_training_station"] == "t1"
    assert found["distance_km"] == pytest.approx(2 * math.pi * RADIUS / 360 * 2)
    assert (found["held_out_stations"], found["training_stations"]) == (2, 2)


def test_a_station_without_a_gauge_point_is_refused():
    stations = pd.DataFrame({"fold": ["g", "g"], "role": [sp.TEST, sp.TRAIN], sp.SITE: ["a", "b"]})
    with pytest.raises(e5.StationError, match="without a gauge point"):
        e5.group_distances(stations, {"a": (0.0, 0.0)}, RADIUS)


@pytest.mark.parametrize("target", ["turbidity", "dissolved_oxygen"])
def test_training_stations_are_read_from_the_split_file(synthetic, target):
    stations = e5.fold_stations(sx.package_context(synthetic), target)
    sites = sx.inputs()["sites"]
    for fold, part in stations.groupby("fold"):
        held = set(part.loc[part["role"] == sp.TEST, sp.SITE])
        training = set(part.loc[part["role"] == sp.TRAIN, sp.SITE])
        assert not held & training
        assert {sites[site][sp.CV_GROUP] for site in held} == {fold}
        assert not training & set(CAVEAT)
        assert (TAKU in training) == (fold != "taku")


def plot_frame(groups: list[str], target: str, included=True) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "target": target,
            "learner": "random_forest",
            sp.CV_GROUP: groups,
            "distance_km": np.arange(len(groups), dtype=float),
            "delta_full_vs_r": np.linspace(-1.0, 0.0, len(groups)),
            "skill_r_vs_s": np.linspace(0.0, 1.0, len(groups)) ** 2,
            "included": included,
        }
    )


def test_the_second_spearman_excludes_only_the_listed_groups_that_are_present():
    turbidity = plot_frame(["a", "b", "klamath", "taku", "c"], "turbidity")
    oxygen = plot_frame(["a", "b", "taku", "c"], "dissolved_oxygen")
    rows = pd.DataFrame(e5.spearman_rows(pd.concat([turbidity, oxygen]), CONFIG))
    second = rows[rows["version"] == "without klamath and taku"].set_index(["target", "statistic"])
    assert second.loc[("turbidity", "delta_full_vs_r"), "excluded_groups"] == "klamath;taku"
    assert second.loc[("turbidity", "delta_full_vs_r"), "n"] == 3
    assert second.loc[("dissolved_oxygen", "delta_full_vs_r"), "excluded_groups"] == "taku"
    assert second.loc[("dissolved_oxygen", "delta_full_vs_r"), "n"] == 3
    first = rows[rows["version"] == "all included groups"].set_index(["target", "statistic"])
    assert first.loc[("turbidity", "skill_r_vs_s"), "n"] == 5
    assert first.loc[("dissolved_oxygen", "skill_r_vs_s"), "excluded_groups"] == ""


def test_groups_below_the_row_rule_are_left_out_of_the_spearman():
    frame = plot_frame(["a", "b", "c", "d"], "turbidity")
    frame.loc[frame[sp.CV_GROUP] == "d", "included"] = False
    rows = pd.DataFrame(e5.spearman_rows(frame, CONFIG))
    assert (rows["n"] == 3).all()
    assert not rows["groups_used"].str.contains("d").any()


def test_no_p_value_column_anywhere(tables):
    for name, frame in tables.items():
        found = [column for column in frame.columns if "p_value" in column or "pvalue" in column]
        assert found == [], name


def test_e5_tables_on_synthetic_data(tables, synthetic):
    distance, plot, spearman = tables["distance"], tables["plot_data"], tables["spearman"]
    assert len(distance) == 13 + 11
    assert len(plot) == 2 * (13 + 11)
    assert len(spearman) == 2 * 2 * 2 * 2
    for frame in tables.values():
        assert (frame["status_line"] == CONFIG["extension"]["status_line"]).all()
    scores = pd.read_csv(synthetic.paths.fold_scores)
    row = plot.iloc[0]
    expected = scores[
        (scores["target"] == row["target"])
        & (scores["learner"] == row["learner"])
        & (scores["model"] == "Full")
        & (scores["reference"] == "R")
        & (scores[sp.CV_GROUP] == row[sp.CV_GROUP])
    ]["delta"].iloc[0]
    assert row["delta_full_vs_r"] == pytest.approx(expected)


def test_a_missing_fold_scores_row_is_refused(synthetic):
    ctx = sx.package_context(synthetic)
    scores = pd.read_csv(synthetic.paths.fold_scores)
    scores = scores[~((scores[sp.CV_GROUP] == "broad") & (scores["model"] == "R"))]
    distances = e5.group_distances(e5.fold_stations(ctx, "turbidity"), points(), RADIUS)
    with pytest.raises(e5.StationError, match="no skill_r_vs_s row"):
        e5.plot_rows(scores, distances, "turbidity", ctx)
