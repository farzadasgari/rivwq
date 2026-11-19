import json

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_jobs as jobs
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_stop as rs
from tests import support_runner as support
from tests import support_runner_models as sm


def limit():
    return support.settings()["models_job"]["max_failed_trials"]


def bo_unit(fold_number=0):
    fold = sm.fchl_folds(fold_number + 1)[fold_number]
    return sm.find("bo", sm.HGB, "fchl", sm.FCHL_STATION, "S", fold)


def run_bo(model_sources, unit, trials, raise_trials=(), nan_trials=()):
    job = sm.make_job(
        model_sources,
        trials=trials,
        raise_trials={unit.unit_id: frozenset(raise_trials)},
        nan_trials={unit.unit_id: frozenset(nan_trials)},
    )
    return job.run(jobs.JobRequest(unit, None, (0,)))


def lines(result):
    text = result.files[support.settings()["files"]["bo_trial_log"]].decode("utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_the_failure_limit_is_ten_from_the_config():
    assert limit() == 10


def test_a_raising_trial_and_a_nan_trial_are_logged_as_failed(model_sources):
    unit = bo_unit()
    result = run_bo(model_sources, unit, trials=3, raise_trials={0}, nan_trials={1})
    logged = lines(result)
    assert [line["state"] for line in logged] == ["FAIL", "FAIL", "COMPLETE"]
    assert rm.PLANNED_FAILURE in logged[0]["error"]
    assert "non-finite objective nan" in logged[1]["error"]
    assert logged[0]["objective"] is None and logged[1]["objective"] is None
    assert all(
        set(line) == {"number", "params", "objective", "duration_seconds", "state", "error"}
        for line in logged
    )
    assert result.summary["failed_trials"] == 2
    assert result.summary["best_trial_number"] == 2
    best = json.loads(result.files[support.settings()["files"]["bo_best_hyperparameters"]])
    assert best["best_trial_number"] == 2


def test_ten_failed_trials_still_complete_the_unit(model_sources):
    unit = bo_unit()
    result = run_bo(model_sources, unit, trials=11, raise_trials=range(10))
    assert result.summary["failed_trials"] == 10
    assert result.summary["best_trial_number"] == 10


def test_eleven_failed_trials_fail_the_unit_with_counts(model_sources):
    unit = bo_unit()
    with pytest.raises(rm.TooManyFailedTrialsError, match="11 of 11 trials failed, more than 10"):
        run_bo(model_sources, unit, trials=50, raise_trials=range(50))


def test_no_finished_trial_fails_the_unit(model_sources):
    unit = bo_unit()
    with pytest.raises(rm.NoFinishedTrialError):
        run_bo(model_sources, unit, trials=2, nan_trials={0, 1})


def test_more_than_ten_failures_stop_the_whole_run(model_sources, tmp_path):
    failing = bo_unit(0)
    other = bo_unit(1)
    units = [failing, other, sm.find("refit", sm.HGB, "fchl", sm.FCHL_STATION, "S", failing.fold)]
    job = sm.make_job(
        model_sources, trials=12, raise_trials={failing.unit_id: frozenset(range(11))}
    )
    outcome = sm.run(units, tmp_path / "run", job, workers=1)
    assert outcome.status == engine.STOPPED
    assert outcome.failed == [failing.unit_id]
    assert outcome.stop_reason["kind"] == rs.UNIT_FAILED
    assert outcome.stop_reason["unit_id"] == failing.unit_id
    assert "more than 10" in outcome.stop_reason["message"]
    assert outcome.completed == []
    assert other.unit_id not in outcome.completed
    failures = (tmp_path / "run" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    record = json.loads(failures[0])
    assert record["stop_run"] is True
    assert "TooManyFailedTrialsError" in record["error"]
    assert not sm.unit_dir(tmp_path / "run", failing.unit_id).exists()


def test_a_restart_reruns_the_failed_unit_and_finishes(model_sources, tmp_path):
    failing = bo_unit(0)
    units = [failing, sm.find("refit", sm.HGB, "fchl", sm.FCHL_STATION, "S", failing.fold)]
    broken = sm.make_job(
        model_sources, trials=12, raise_trials={failing.unit_id: frozenset(range(11))}
    )
    assert sm.run(units, tmp_path / "run", broken, workers=1).status == engine.STOPPED
    repaired = sm.make_job(model_sources)
    outcome = sm.run(units, tmp_path / "run", repaired, workers=1)
    assert outcome.status == engine.FINISHED
    assert sorted(outcome.completed) == sorted(unit.unit_id for unit in units)


def test_non_finite_target_values_stop_the_run_after_one_unit(model_sources, tmp_path):
    frame = pd.read_parquet(model_sources.modelling_table)
    frame.loc[frame.index[:2], "value"] = np.nan
    sources = sm.copied_sources(model_sources, tmp_path / "bad", modelling_frame=frame)
    units = [bo_unit(0), bo_unit(1)]
    outcome = sm.run(units, tmp_path / "run", sm.make_job(sources), workers=1)
    assert outcome.status == engine.STOPPED
    assert outcome.failed == [units[0].unit_id]
    assert outcome.completed == []
    assert outcome.stop_reason["kind"] == rs.UNIT_FAILED
    assert "TargetValueError" in outcome.stop_reason["message"]
    assert "2 of" in outcome.stop_reason["message"]


def test_a_fold_with_no_test_or_training_rows_fails_loudly():
    unit = sm.find(
        "refit_only", sm.HGB, "dissolved_oxygen", "with_stations_09180500", "S", "colorado"
    )
    empty_test = md.FoldRows("colorado", np.arange(5), np.array([], dtype="int64"))
    with pytest.raises(md.FoldError, match="0 test rows"):
        md.assert_folds(unit, [empty_test])
    empty_train = md.FoldRows("colorado", np.array([], dtype="int64"), np.arange(5))
    with pytest.raises(md.FoldError, match="0 training"):
        md.assert_folds(unit, [empty_train])


def test_a_fold_left_empty_by_the_complete_case_rows_fails_the_unit(tmp_path):
    sources = sm.sources_with_missing_temperature(tmp_path / "empty", None)
    frozen = sm.find("bo", sm.HGB, "dissolved_oxygen", "frozen", "S")
    colorado = sm.find(
        "refit_only", sm.HGB, "dissolved_oxygen", "with_stations_09180500", "S", "colorado"
    )
    outcome = sm.run([frozen, colorado], tmp_path / "run", sm.make_job(sources), workers=1)
    assert outcome.completed == [frozen.unit_id]
    assert outcome.failed == [colorado.unit_id]
    assert outcome.status == engine.FINISHED_WITH_FAILURES
    record = json.loads((tmp_path / "run" / "failures.jsonl").read_text(encoding="utf-8"))
    assert "FoldError" in record["error"]
    assert "0 test rows" in record["error"]
    assert not sm.unit_dir(tmp_path / "run", colorado.unit_id).exists()
    assert not list((tmp_path / "run").rglob("predictions.parquet"))
