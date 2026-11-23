import math

import pytest

from rivwq.validation import out_of_time
from rivwq.validation import sensitivity_fchl as sfc
from rivwq.validation import sensitivity_scoring as ss
from tests import support_sensitivity_scoring as sss

RF = "random_forest"
HGB = "hist_gradient_boosting"
SIZES = {"S": 2.0, "S_H": 1.5, "R": 1.0, "O": 0.9, "O_S": 0.8, "Full": 0.5}
FLOORS = {"training_mean": 3.0, "linear_harmonic_regression_on_S": 2.5}


def fchl_data(scenario: str = "fchl_leave_year_out", count: int = 60) -> ss.ScenarioData:
    rows = sss.tiny_rows({"kansas": count}, "fchl")
    sites = ["06887500", "06888990", "06892350"]
    rows[ss.sp.SITE] = [sites[number % 3] for number in range(len(rows))]
    return sss.tiny_data(scenario, rows, SIZES, floors=FLOORS)


def tables(datas) -> dict:
    return sfc.fchl_tables(datas, sss.context())


def test_fchl_result_is_the_unchanged_scheme_result_for_each_learner():
    data = fchl_data()
    found = tables([data])[sfc.FCHL_RESULTS]
    frame = ss.error_frame(data, RF, sss.config()["feature_sets"])
    expected = out_of_time.fchl_scheme_result(
        frame, "leave_year_out", sss.settings(), sss.amendments()
    )
    first = found[found["learner"] == RF].iloc[0]
    assert first["scheme"] == "leave_year_out"
    assert (
        first["mean_delta"]
        == pytest.approx(expected["mean_delta"])
        == pytest.approx(math.log(0.25))
    )
    assert first["interval_lower"] == pytest.approx(expected["interval_lower"])
    assert first["reported_as"] == "within_river_exploratory"
    assert set(found["learner"]) == {RF, HGB}


def test_fchl_has_no_label_and_per_station_point_estimates():
    found = tables([fchl_data()])
    assert found[sfc.FCHL_RESULTS]["label"].isna().all()
    stations = found[sfc.FCHL_PER_STATION]
    assert len(stations) == 3 * 2
    assert set(stations.columns) >= {"site_no", "delta", "test_rows", "scheme", "learner"}
    assert stations["delta"].to_numpy() == pytest.approx([math.log(0.25)] * 6)


def test_floors_are_shown_against_r_and_s_without_an_interval():
    skill = tables([fchl_data()])[sfc.FCHL_SKILL]
    floor = skill[
        (skill["model"] == "training_mean") & (skill["reference"] == "R") & (skill["learner"] == RF)
    ].iloc[0]
    assert floor["model_kind"] == sfc.FLOOR_KIND
    assert floor["mse_model"] == pytest.approx(9.0)
    assert floor["macro_skill"] == pytest.approx(1 - 9.0)
    assert floor["floors_interval"] == "none"
    full = skill[(skill["model"] == "Full") & (skill["reference"] == "S")].iloc[0]
    assert full["macro_skill"] == pytest.approx(1 - 0.25 / 4)
    assert len(skill) == 2 * (8 * 2 - 2)


def test_both_schemes_are_scored_and_a_small_scheme_is_flagged():
    found = tables([fchl_data("fchl_leave_one_station_out"), fchl_data(count=20)])
    results = found[sfc.FCHL_RESULTS]
    assert set(results["scheme"]) == {"leave_one_station_out", "leave_year_out"}
    small = results[results["scheme"] == "leave_year_out"].iloc[0]
    assert small["flag_below_min_rows"]
    assert math.isnan(small["mean_delta"])


def test_fchl_data_without_both_floors_is_refused():
    data = fchl_data()
    data.floors.pop("training_mean")
    with pytest.raises(ss.SensitivityAlignmentError, match="floors"):
        tables([data])
