import io

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import scoring
from tests import support_scoring as support


def test_alignment_refuses_wrong_seed_columns():
    data = support.random_data(support.DO, {"a": 10})
    key = (support.RF, "Full")
    broken = dict(data.models)
    broken[key] = data.models[key].drop(columns=[4])
    with pytest.raises(scoring.AlignmentError, match="seeds"):
        scoring.check_alignment(
            scoring.TargetPredictions(data.target, data.rows, broken, data.floors),
            support.settings(),
        )


def all_tables(data):
    return scoring.score_target(
        data, support.settings(), support.amendments(), support.gate_settings()
    )


def mirrored(observed, squared_error):
    return observed - np.sqrt(squared_error)


def test_no_output_depends_on_the_sign_of_the_equivalent_column(monkeypatch):
    data = support.random_data(support.TURBIDITY, {"a": 45, "b": 40, "c": 38, "d": 12}, seed=7)
    tables = all_tables(data)
    monkeypatch.setattr(scoring, "equiv_pred_for_squared_error", mirrored)
    flipped = all_tables(data)
    assert set(tables) == set(flipped)
    for name, table in tables.items():
        pd.testing.assert_frame_equal(table, flipped[name], check_exact=False, rtol=1e-12)


def test_a_sign_dependent_number_from_the_equivalent_column_would_be_caught():
    data = support.random_data(support.DO, {"a": 40}, seed=2)
    observed = data.rows[scoring.OBSERVED]
    errors = scoring.squared_errors(observed, data.models[(support.RF, "Full")])
    plus = scoring.equiv_pred_for_squared_error(observed, errors)
    minus = mirrored(observed, errors)
    assert (plus - observed).mean() != pytest.approx((minus - observed).mean())


def test_progress_prints_about_every_ten_percent_to_its_stream():
    stream = io.StringIO()
    with scoring.Progress("steps", 25, stream) as progress:
        for _ in range(25):
            progress.step()
    lines = [line for line in stream.getvalue().splitlines() if line.startswith("PROGRESS")]
    assert lines[0] == "PROGRESS steps 3/25 12%"
    assert lines[-1] == "PROGRESS steps 25/25 100%"
    assert 9 <= len(lines) <= 11


def test_scoring_tables_report_progress_on_stderr_only(capsys):
    data = support.random_data(support.TURBIDITY, {"a": 40, "b": 40}, seed=5)
    scoring.score_targets([data], support.settings(), support.amendments(), support.gate_settings())
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "PROGRESS scoring tables 9/9 100%" in captured.err
