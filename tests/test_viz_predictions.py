import pandas as pd
import pytest

from rivwq.viz import inputs, predictions
from tests import support_viz as sv


def world(tmp_path):
    config, tables = sv.write_world(tmp_path)
    config = sv.write_prediction_world(tmp_path, config)
    return config, sv.guard(tmp_path, config)


def unit_dir(tmp_path, target="turbidity", set_name="Full", group="kansas"):
    unit = f"refit__{target}__random_forest__{set_name}__headline__{group}"
    return tmp_path / "runs" / "models_v1" / "units" / unit


def test_a_marker_verified_unit_is_read_and_recorded(tmp_path):
    config, guard = world(tmp_path)
    unit = predictions.unit_id(config, "turbidity", "random_forest", "Full", "kansas")
    frame, summary = predictions.verified_predictions(guard, config, unit)
    assert summary["test_rows"] == sv.PREDICTION_ROWS
    assert len(frame) == sv.PREDICTION_ROWS * 5
    assert any(source == config["predictions"]["source"] for source, _ in guard.checked)


def test_a_changed_prediction_file_fails_the_marker_check(tmp_path):
    config, guard = world(tmp_path)
    path = unit_dir(tmp_path) / "predictions.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "prediction"] += 1.0
    frame.to_parquet(path, index=False)
    unit = predictions.unit_id(config, "turbidity", "random_forest", "Full", "kansas")
    with pytest.raises(predictions.PredictionInputError, match="done marker"):
        predictions.verified_predictions(guard, config, unit)


@pytest.mark.parametrize(
    "relative",
    [
        "runs/models_v1/units/refit__x/other.parquet",
        "runs/other/units/refit__x/predictions.parquet",
        "runs/models_v1/units/out_of_time__x/predictions.parquet",
        "runs/models_v1/units/refit__2025__x/predictions.parquet",
    ],
)
def test_paths_outside_the_allow_rule_are_refused(tmp_path, relative):
    config, _ = world(tmp_path)
    with pytest.raises(predictions.PredictionInputError, match="refused"):
        predictions.assert_allowed(tmp_path / relative, config, tmp_path)


def test_mean_over_seeds_known_answer_and_missing_seed_refused():
    frame = pd.DataFrame(
        {
            "row_index": [7] * 5,
            "site_no": ["01"] * 5,
            "cv_group": ["kansas"] * 5,
            "target": ["turbidity"] * 5,
            "target_scale": ["log10"] * 5,
            "seed": [0, 1, 2, 3, 4],
            "prediction": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    rows = predictions.mean_over_seeds(frame, [0, 1, 2, 3, 4], "unit")
    assert rows.loc[0, "prediction"] == 3.0
    with pytest.raises(predictions.PredictionInputError, match="seeds"):
        predictions.mean_over_seeds(frame.iloc[:4], [0, 1, 2, 3, 4], "unit")


def test_target_rows_check_identical_rows_and_join_observed_values(tmp_path):
    config, guard = world(tmp_path)
    run = predictions.run_inputs()
    rows = predictions.target_rows(
        guard, config, "turbidity", "random_forest", ["R", "Full"], sv.GROUPS["turbidity"], run
    )
    joined = predictions.with_observed(rows, sv.observed_series(), "turbidity", run)
    full = joined[joined["set_name"] == "Full"]
    assert (full["prediction"] - full["observed"]).round(6).eq(0.07).all()
    counts = predictions.station_counts(joined, "Full")
    assert counts.sum() == sv.PREDICTION_ROWS * len(sv.GROUPS["turbidity"])


def test_an_observed_value_that_is_missing_is_refused(tmp_path):
    config, guard = world(tmp_path)
    run = predictions.run_inputs()
    rows = predictions.target_rows(
        guard, config, "turbidity", "random_forest", ["R", "Full"], sv.GROUPS["turbidity"], run
    )
    with pytest.raises(predictions.PredictionInputError, match="no observed value"):
        predictions.with_observed(rows, sv.observed_series().iloc[1:], "turbidity", run)


def test_the_modelling_table_must_match_config_and_provenance(tmp_path):
    config, guard = world(tmp_path)
    assert predictions.checked_table_path(guard, config).is_file()
    config["predictions"]["modelling_table"]["sha256"] = "0" * 64
    with pytest.raises(predictions.PredictionInputError):
        predictions.checked_table_path(sv.guard(tmp_path, config), config)


def test_a_provenance_file_that_changed_is_refused(tmp_path):
    config, guard = world(tmp_path)
    (tmp_path / "frozen" / "headline" / "provenance.json").write_text("{}", encoding="utf-8")
    with pytest.raises(inputs.InputHashError):
        predictions.checked_table_path(guard, config)
