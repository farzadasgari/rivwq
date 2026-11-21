import numpy as np
import pandas as pd
import pytest

from rivwq.validation import runner_models as rm
from rivwq.validation import scoring
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation.runner_unit import FLOOR, REFIT
from tests import support_scoring as support
from tests import support_scoring_run as run_support

FOLD = "kansas"
ROWS = 6


def refit_case(seeds=None):
    unit = run_support.unit_for(REFIT, support.RF, support.TURBIDITY, "Full", FOLD)
    expected = run_support.expected_frame(support.TURBIDITY, FOLD, ROWS)
    seeds = scoring.seeds(support.settings()) if seeds is None else seeds
    return unit, expected, run_support.prediction_rows(expected, FOLD, seeds, "log10")


def check(unit, predictions, expected, test_rows=ROWS, scale="log10"):
    return sinp.check_unit_rows(
        unit,
        predictions,
        expected,
        scoring.seeds(support.settings()),
        {"test_rows": test_rows},
        scale,
    )


def test_complete_predictions_pass_and_report_counts():
    unit, expected, predictions = refit_case()
    counts = check(unit, predictions, expected)
    assert counts == {"unit_id": unit.unit_id, "expected_rows": ROWS, "prediction_rows": ROWS * 5}


def test_missing_prediction_row_is_refused():
    unit, expected, predictions = refit_case()
    key = predictions[scoring.KEY].iloc[0]
    same_key = (predictions[scoring.KEY] == key).all(axis=1)
    with pytest.raises(sinp.ScoringInputError, match="missing_keys"):
        check(unit, predictions[~same_key], expected)


def test_extra_prediction_row_is_refused():
    unit, expected, predictions = refit_case()
    extra = predictions.iloc[[0]].copy()
    extra[scoring.SYSTEM_INDEX] = "S2_not_in_the_fold"
    with pytest.raises(sinp.ScoringInputError, match="extra_rows"):
        check(unit, pd.concat([predictions, extra], ignore_index=True), expected)


def test_duplicate_key_and_seed_is_refused():
    unit, expected, predictions = refit_case()
    doubled = pd.concat([predictions, predictions.iloc[[3]]], ignore_index=True)
    with pytest.raises(sinp.ScoringInputError, match="duplicate_key_seed_rows"):
        check(unit, doubled, expected)


def test_duplicate_floor_key_is_refused():
    unit = run_support.unit_for(FLOOR, "training_mean", support.TURBIDITY, "none", FOLD)
    expected = run_support.expected_frame(support.TURBIDITY, FOLD, ROWS)
    predictions = run_support.prediction_rows(expected, FOLD, [None], "log10")
    check(unit, predictions, expected)
    with pytest.raises(sinp.ScoringInputError, match="duplicate_keys"):
        check(unit, pd.concat([predictions, predictions.iloc[[0]]]), expected)


def test_wrong_seed_count_is_refused():
    unit, expected, predictions = refit_case(seeds=[0, 1, 2, 3])
    with pytest.raises(sinp.ScoringInputError, match="keys_with_wrong_seeds"):
        check(unit, predictions, expected)


def test_seed_on_a_floor_row_is_refused():
    unit = run_support.unit_for(FLOOR, "training_mean", support.TURBIDITY, "none", FOLD)
    expected = run_support.expected_frame(support.TURBIDITY, FOLD, ROWS)
    with pytest.raises(sinp.ScoringInputError, match="rows_with_a_seed"):
        check(unit, run_support.prediction_rows(expected, FOLD, [0], "log10"), expected)


@pytest.mark.parametrize(
    ("column", "value", "problem"),
    [
        (scoring.GROUP, "ohio", "rows_of_another_group"),
        (rm.FOLD, "ohio", "rows_of_another_fold"),
        (rm.TARGET_SCALE, "raw", "rows_with_another_scale"),
        (rm.PREDICTION, np.nan, "non_finite_predictions"),
        ("row_index", 9999, "row_index_mismatches"),
    ],
)
def test_wrong_row_content_is_refused(column, value, problem):
    unit, expected, predictions = refit_case()
    predictions.loc[0, column] = value
    with pytest.raises(sinp.ScoringInputError, match=problem):
        check(unit, predictions, expected)


def test_summary_test_rows_must_equal_the_expected_rows():
    unit, expected, predictions = refit_case()
    with pytest.raises(sinp.ScoringInputError, match="summary_test_rows_differ"):
        check(unit, predictions, expected, test_rows=ROWS + 1)


def test_error_message_holds_counts_not_values():
    unit, expected, predictions = refit_case()
    predictions[rm.PREDICTION] = 123.456
    predictions.loc[0, scoring.GROUP] = "ohio"
    with pytest.raises(sinp.ScoringInputError) as error:
        check(unit, predictions, expected)
    assert "123.456" not in str(error.value)
