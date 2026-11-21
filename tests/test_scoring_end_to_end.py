import shutil

import pandas as pd
import pytest

from rivwq.validation import label, scoring, scoring_run
from rivwq.validation import runner_model_data as md
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation.runner_unit import REFIT
from tests import support_runner
from tests import support_scoring as support
from tests import support_scoring_run as run_support

LABELS = {label.CLEAR_GAIN, label.NO_GAIN, label.UNCLEAR}


@pytest.fixture(scope="module")
def fake_run(model_sources, tmp_path_factory):
    root = tmp_path_factory.mktemp("scoring")
    return run_support.write_fake_run(root / "run", model_sources)


@pytest.fixture(scope="module")
def scored(fake_run, model_sources, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("scores") / "out"
    return out_dir, scoring_run.score_run(fake_run, out_dir, model_sources)


def scored_units():
    return sinp.scored_units(support_runner.plan().units, support.settings())


def test_every_configured_output_is_written(scored):
    out_dir, result = scored
    outputs = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)["outputs"]
    assert sorted(path.name for path in out_dir.iterdir()) == sorted(outputs.values())
    assert set(result["tables"]) == set(scoring.TABLES)


def test_labels_for_both_headline_targets(scored):
    out_dir, _ = scored
    labels = pd.read_csv(out_dir / "labels.csv")
    assert sorted(labels["target"]) == [support.DO, support.TURBIDITY]
    assert set(labels["label"]) <= LABELS
    assert set(labels["learner"]) == {support.RF}
    assert set(labels["robustness_learner"]) == {support.HGB}


def test_fold_rows_equal_the_runner_test_rows(scored, model_sources):
    _, result = scored
    folds = result["tables"][scoring.FOLD_SCORES]
    inputs = support_runner.inputs()
    for (target, fold), units in sinp.units_by_fold(scored_units()).items():
        data = md.load_unit_data(
            sinp.expected_rows_unit(units, support.settings()), model_sources, inputs
        )
        rows = folds[(folds["target"] == target) & (folds[scoring.GROUP] == fold)]
        assert set(rows["test_rows"]) == {len(data.folds[0].test)}


def test_small_groups_are_flagged_in_the_synthetic_run(scored):
    _, result = scored
    folds = result["tables"][scoring.FOLD_SCORES]
    assert (folds["included"] == (folds["test_rows"] >= 30)).all()
    assert folds["flag_below_min_rows"].any()
    assert folds["included"].any()


def test_raw_scale_rows_only_for_turbidity(scored):
    _, result = scored
    raw = result["tables"][scoring.RAW_SCALE_TURBIDITY]
    assert set(raw["target"]) == {support.TURBIDITY}
    assert set(raw.loc[raw["learner"] != scoring.NO_LEARNER, "seeds_combined"]) == {5}


def test_seed_spread_rows(scored):
    _, result = scored
    spread = result["tables"][scoring.SEED_SPREAD]
    assert len(spread) == 2 * 2 * 7
    assert set(spread["model"]) == {"Full"}
    assert set(spread["reference"]) == {"R"}


def test_provenance_records_git_inputs_and_row_checks(scored, fake_run):
    out_dir, result = scored
    record = run_support.read_json(out_dir / "provenance.json")
    assert set(record["git"]) >= {"head", "dirty"}
    assert record["run_git"] == [{"head": "synthetic", "dirty": False}]
    assert record["run_real"] is False
    units = scored_units()
    predictions_name = support.runner()["models_job"]["predictions_file"]
    prediction_files = [name for name in record["inputs_sha256"] if name.endswith(predictions_name)]
    assert len(prediction_files) == len(units)
    assert len(record["row_checks"]) == len(units)
    assert "config/scoring.yaml" in record["config_sha256"]
    config_check = record["run_manifest_config_check"].values()
    assert all(entry["equal"] for entry in config_check if entry["hashed_by_run"])
    refits = [check for check in record["row_checks"] if check["unit_id"].startswith(REFIT)]
    assert all(check["prediction_rows"] == 5 * check["expected_rows"] for check in refits)


def test_scoring_is_deterministic(scored, fake_run, model_sources, tmp_path):
    out_dir, _ = scored
    again = tmp_path / "again"
    scoring_run.score_run(fake_run, again, model_sources)
    for path in out_dir.glob("*.csv"):
        assert (again / path.name).read_bytes() == path.read_bytes()


def test_a_row_missing_from_one_prediction_file_stops_the_run(fake_run, model_sources, tmp_path):
    run_dir = tmp_path / "run"
    shutil.copytree(fake_run, run_dir)
    unit = next(unit for unit in scored_units() if unit.kind == REFIT)
    path = sinp.predictions_path(run_dir, unit, support.runner())
    frame = pd.read_parquet(path)
    first_key = (frame[scoring.KEY] == frame[scoring.KEY].iloc[0]).all(axis=1)
    run_support.write_unit(run_dir, unit, frame[~first_key], test_rows=frame["row_index"].nunique())
    with pytest.raises(sinp.ScoringInputError, match="missing_keys"):
        scoring_run.score_run(run_dir, tmp_path / "out", model_sources)
    assert not (tmp_path / "out").exists()


def test_a_changed_prediction_file_fails_the_marker_check(fake_run, model_sources, tmp_path):
    run_dir = tmp_path / "run"
    shutil.copytree(fake_run, run_dir)
    unit = scored_units()[0]
    path = sinp.predictions_path(run_dir, unit, support.runner())
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(scoring_run.UnitVerificationError):
        scoring_run.score_run(run_dir, tmp_path / "out", model_sources)


def test_an_unfinished_run_is_refused_before_any_prediction_is_read(
    fake_run, model_sources, tmp_path, monkeypatch
):
    run_dir = tmp_path / "run"
    shutil.copytree(fake_run, run_dir)
    run_support.write_status(run_dir, support_runner.plan().units, status="stopped")

    def refuse(*args, **kwargs):
        raise AssertionError("a prediction file was read")

    monkeypatch.setattr(sinp, "read_predictions", refuse)
    with pytest.raises(scoring_run.RunNotFinishedError, match="stopped"):
        scoring_run.score_run(run_dir, tmp_path / "out", model_sources)
