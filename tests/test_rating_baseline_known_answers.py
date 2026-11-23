import math

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import rating_baseline as rb
from tests import support_rating_baseline as srb

CONFIG = srb.config()
HARMONICS = CONFIG["harmonics"]


def fit(frame, option="A", target="turbidity"):
    return rb.fit_station(frame, target, option, frame[rb.SITE].iloc[0], CONFIG)


def test_option_a_recovers_an_exact_line():
    result = fit(srb.station_frame(40, 1.5, 2.0))
    assert result.status == "fitted"
    assert result.n_train == 40
    assert result.coefficients["intercept"] == pytest.approx(1.5, abs=1e-12)
    assert result.coefficients["slope_log_q_spec"] == pytest.approx(2.0, abs=1e-12)
    assert set(result.coefficients) == {"intercept", "slope_log_q_spec"}


def test_option_b_recovers_six_known_parameters():
    frame = srb.station_frame(50, 0.3, -0.7)
    weights = [0.4, -0.2, 0.1, 0.05]
    for name, weight in zip(HARMONICS, weights, strict=True):
        frame[rb.OBSERVED] += weight * frame[name]
    result = fit(frame, "B")
    assert result.status == "fitted"
    expected = {"intercept": 0.3, "slope_log_q_spec": -0.7}
    expected.update({f"coef_{name}": w for name, w in zip(HARMONICS, weights, strict=True)})
    assert result.coefficients == pytest.approx(expected, abs=1e-12)


def test_fit_equals_the_closed_form_least_squares_line():
    frame = srb.station_frame(60, 0.0, 0.0)
    frame[rb.OBSERVED] = np.random.default_rng(7).normal(size=60)
    result = fit(frame)
    x, y = frame["log_q_spec"].to_numpy(), frame[rb.OBSERVED].to_numpy()
    slope = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    assert result.coefficients["slope_log_q_spec"] == pytest.approx(slope, rel=1e-12)
    assert result.coefficients["intercept"] == pytest.approx(y.mean() - slope * x.mean())


def test_row_order_does_not_change_the_fit():
    frame = srb.station_frame(45, 1.0, 0.5)
    frame[rb.OBSERVED] += np.random.default_rng(3).normal(size=45)
    shuffled = frame.sample(frac=1.0, random_state=1)
    assert fit(frame).coefficients == fit(shuffled).coefficients


def test_thirty_rows_fit_and_twenty_nine_do_not():
    assert fit(srb.station_frame(30, 1.0, 1.0)).status == "fitted"
    short = fit(srb.station_frame(29, 1.0, 1.0))
    assert short.status == "too_few_rows"
    assert short.n_train == 29
    assert short.coefficients == {}


def test_constant_x_is_degenerate_for_both_options():
    frame = srb.station_frame(40, 1.0, 1.0)
    frame["log_q_spec"] = 0.25
    for option in ("A", "B"):
        result = fit(frame, option)
        assert result.status == "degenerate"
        assert result.coefficients == {}
        assert result.x_range == 0.0


def test_constant_harmonic_is_degenerate_for_b_only():
    frame = srb.station_frame(40, 1.0, 1.0)
    frame[HARMONICS[0]] = 0.0
    assert fit(frame, "A").status == "fitted"
    assert fit(frame, "B").status == "degenerate"


def test_too_few_rows_is_checked_before_degenerate():
    frame = srb.station_frame(10, 1.0, 1.0)
    frame["log_q_spec"] = 1.0
    assert fit(frame).status == "too_few_rows"


def test_descriptive_columns_are_x_range_and_the_two_norm_condition_number():
    frame = srb.station_frame(40, 1.0, 1.0)
    result = fit(frame)
    x = frame["log_q_spec"].to_numpy()
    assert result.x_min == x.min()
    assert result.x_max == x.max()
    assert result.x_range == x.max() - x.min()
    design = np.column_stack([np.ones(40), x])
    assert result.condition_number == np.linalg.cond(design, 2)


def test_missing_training_value_raises():
    frame = srb.station_frame(40, 1.0, 1.0)
    frame.loc[3, "log_q_spec"] = np.nan
    with pytest.raises(rb.RatingInputError, match="not finite"):
        fit(frame)


def test_station_without_rows_is_listed_with_zero_rows():
    frame = srb.station_frame(40, 1.0, 1.0, site_no="00000001")
    fits = rb.fit_target(frame, "turbidity", ["00000001", "00000002"], CONFIG)
    empty = [item for item in fits if item.site_no == "00000002"]
    assert [item.status for item in empty] == ["too_few_rows", "too_few_rows"]
    assert [item.n_train for item in empty] == [0, 0]


def test_rows_at_a_station_outside_the_list_raise():
    frame = srb.station_frame(40, 1.0, 1.0, site_no="00000009")
    with pytest.raises(rb.RatingInputError, match="outside the list"):
        rb.fit_target(frame, "turbidity", ["00000001"], CONFIG)


def coefficient_line(tmp_path, frame, mode="final"):
    fits = rb.fit_target(frame, "turbidity", ["00000001"], CONFIG)
    path = tmp_path / "coefficients_A.csv"
    rb.write_table(
        rb.coefficient_rows(fits, CONFIG, mode, "A"),
        CONFIG["columns"]["coefficients"],
        path,
        CONFIG,
    )
    return path.read_bytes().decode("utf-8").split("\n")


def test_exact_text_of_one_coefficient_line(tmp_path):
    frame = pd.DataFrame(
        {
            rb.ROW_INDEX: np.arange(30),
            rb.SITE: "00000001",
            "log_q_spec": np.arange(30, dtype=float) / 4.0,
        }
    )
    for name in HARMONICS:
        frame[name] = 0.0
    frame[rb.OBSERVED] = 0.0
    lines = coefficient_line(tmp_path, frame)
    assert lines[0] == ",".join(CONFIG["columns"]["coefficients"])
    assert lines[1] == (
        "final,turbidity,A,00000001,30,fitted,0.0,0.0,,,,,0.0,7.25,"
        "per-station log-log rating curve on specific discharge,"
        '"rating baseline, added after the headline and ladder results were known, '
        'before the out-of-time run"'
    )
    assert lines[2] == ""
    assert len(lines) == 3


def test_numbers_are_written_with_python_float_repr(tmp_path):
    frame = srb.station_frame(40, 1.0 / 3.0, math.pi)
    text = "\n".join(coefficient_line(tmp_path, frame))
    assert "np.float64" not in text
    fitted = rb.fit_station(frame, "turbidity", "A", "00000001", CONFIG)
    assert repr(float(fitted.coefficients["intercept"])) in text
    assert repr(float(fitted.x_max)) in text


def test_rehearsal_rows_carry_the_plumbing_wording(tmp_path):
    lines = coefficient_line(tmp_path, srb.station_frame(40, 1.0, 1.0), mode="rehearsal")
    assert lines[1].startswith("rehearsal,")
    assert lines[1].endswith('"plumbing test, never reported"')


def rating_table(tmp_path, frame, stations=("00000001",)):
    fits = rb.fit_target(frame, "turbidity", list(stations), CONFIG)
    for option in ("A", "B"):
        rows = rb.coefficient_rows(fits, CONFIG, "final", option)
        rb.write_table(
            rows, CONFIG["columns"]["coefficients"], tmp_path / f"c_{option}.csv", CONFIG
        )
    both = pd.concat([rb.read_coefficients(tmp_path / f"c_{o}.csv") for o in ("A", "B")])
    return rb.RatingTable(both, CONFIG)


def test_prediction_is_the_linear_formula_and_flags_extrapolation(tmp_path):
    frame = srb.station_frame(40, 1.5, 2.0)
    table = rating_table(tmp_path, frame)
    low, high = frame["log_q_spec"].min(), frame["log_q_spec"].max()
    inside = table.predict("turbidity", "A", "00000001", 0.0)
    assert inside.value == pytest.approx(1.5, abs=1e-12)
    assert inside.extrapolated is False
    assert table.predict("turbidity", "A", "00000001", low).extrapolated is False
    assert table.predict("turbidity", "A", "00000001", high).extrapolated is False
    above = table.predict("turbidity", "A", "00000001", high + 1.0)
    assert above.extrapolated is True
    assert above.value == pytest.approx(1.5 + 2.0 * (high + 1.0), abs=1e-12)
    assert table.predict("turbidity", "A", "00000001", low - 1.0).extrapolated is True


def test_prediction_of_option_b_uses_the_harmonics(tmp_path):
    frame = srb.station_frame(50, 0.3, -0.7)
    frame[rb.OBSERVED] += 0.4 * frame[HARMONICS[0]]
    table = rating_table(tmp_path, frame)
    harmonics = dict.fromkeys(HARMONICS, 0.0)
    harmonics[HARMONICS[0]] = 1.0
    result = table.predict("turbidity", "B", "00000001", 0.0, harmonics)
    assert result.value == pytest.approx(0.7, abs=1e-12)
    with pytest.raises(rb.RatingInputError, match="missing"):
        table.predict("turbidity", "B", "00000001", 0.0)


def test_station_without_a_fitted_row_gets_no_rating_never_a_number(tmp_path):
    frame = srb.station_frame(40, 1.0, 1.0)
    table = rating_table(tmp_path, frame, stations=("00000001", "00000002"))
    for site_no in ("00000002", "99999999"):
        result = table.predict("turbidity", "A", site_no, 0.0)
        assert result is rb.NO_RATING
        assert not isinstance(result, (int, float))
        assert str(result) == "no rating"
    assert table.predict("dissolved_oxygen", "A", "00000001", 0.0) is rb.NO_RATING


def test_non_finite_input_raises(tmp_path):
    table = rating_table(tmp_path, srb.station_frame(40, 1.0, 1.0))
    for value in (np.nan, np.inf):
        with pytest.raises(rb.RatingInputError, match="non-finite"):
            table.predict("turbidity", "A", "00000001", value)


def test_predict_frame_marks_rows_without_rating(tmp_path):
    frame = srb.station_frame(40, 1.5, 2.0)
    table = rating_table(tmp_path, frame, stations=("00000001", "00000002"))
    test_rows = pd.DataFrame({rb.SITE: ["00000001", "00000002"], "log_q_spec": [0.0, 0.0]})
    result = table.predict_frame("turbidity", "A", test_rows)
    assert result.loc[0, "prediction"] == pytest.approx(1.5, abs=1e-12)
    assert result.loc[0, "extrapolated"] is False
    assert result.loc[1, "prediction"] is rb.NO_RATING
    assert result.loc[1, "extrapolated"] is None
