import json
import signal
import time

import pytest

from rivwq.validation import runner_engine as engine
from rivwq.validation.runner_unit import BO, REFIT
from tests import support_runner as support


def all_ids(units):
    return {unit.unit_id for unit in units}


def test_full_dummy_run_completes_every_unit_once(tmp_path):
    units = support.small_units()
    outcome = support.run(units, tmp_path / "run")
    assert outcome.status == engine.FINISHED
    assert sorted(outcome.completed) == sorted(all_ids(units))
    assert outcome.failed == [] and outcome.blocked == [] and outcome.discarded == []
    assert support.leftovers(tmp_path / "run") == {"temporary": [], "unmarked": []}


def test_stop_after_k_units_then_restart_repeats_no_unit(tmp_path):
    units = support.small_units()
    first = support.run(units, tmp_path / "run", stop_after=3)
    assert first.status == engine.STOPPED
    assert 3 <= len(first.completed) < len(units)
    second = support.run(units, tmp_path / "run")
    assert second.status == engine.FINISHED
    assert set(second.done_before) == set(first.completed)
    assert not set(first.completed) & set(second.completed)
    assert set(first.completed) | set(second.completed) == all_ids(units)
    third = support.run(units, tmp_path / "run")
    assert third.completed == [] and len(third.done_before) == len(units)


def test_done_marker_holds_the_sha256_of_every_file(tmp_path):
    units = support.small_units()
    support.run(units, tmp_path / "run")
    unit = units[0]
    marker = support.marker(tmp_path / "run", unit.unit_id)
    directory = engine.unit_directory(tmp_path / "run", support.settings(), unit.unit_id)
    names = [*support.dummy_job().output_names(unit), support.settings()["files"]["summary"]]
    assert sorted(marker["files"]) == sorted(names)
    for name, digest in marker["files"].items():
        assert engine.sha256_bytes((directory / name).read_bytes()) == digest


@pytest.mark.parametrize("damage", ["corrupt", "delete_file", "delete_marker", "bad_marker"])
def test_unit_with_a_missing_or_bad_hash_is_rerun(tmp_path, damage):
    units = support.small_units()
    support.run(units, tmp_path / "run")
    victim = next(unit for unit in units if unit.kind == REFIT)
    directory = engine.unit_directory(tmp_path / "run", support.settings(), victim.unit_id)
    output = directory / support.dummy_job().output_names(victim)[0]
    marker = directory / support.settings()["files"]["done_marker"]
    if damage == "corrupt":
        output.write_bytes(output.read_bytes() + b"x")
    elif damage == "delete_file":
        output.unlink()
    elif damage == "delete_marker":
        marker.unlink()
    else:
        marker.write_text("{not json", encoding="utf-8")
    outcome = support.run(units, tmp_path / "run")
    assert outcome.reset == [victim.unit_id]
    assert outcome.completed == [victim.unit_id]
    assert engine.verify_unit(directory, support.settings()) is not None


def test_dependent_unit_starts_only_after_its_bo_unit_is_done(tmp_path):
    units = support.small_units() + support.refit_only_units()
    support.run(units, tmp_path / "run", workers=4)
    for unit in units:
        if unit.depends_on is None:
            continue
        child = support.marker(tmp_path / "run", unit.unit_id)
        parent = support.marker(tmp_path / "run", unit.depends_on)
        assert child["started_at"] >= parent["finished_at"]


def test_refit_only_unit_receives_the_hyperparameters_of_its_bo_unit(tmp_path):
    units = support.refit_only_units()
    support.run(units, tmp_path / "run")
    for unit in units:
        if unit.depends_on is None:
            continue
        directory = engine.unit_directory(tmp_path / "run", support.settings(), unit.unit_id)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        assert summary["hyperparameters_from"] == unit.depends_on
        assert unit.depends_on.split("__")[4] == "frozen"
        assert summary["dependency_best_params"] == {"dummy_parameter": 0}


def test_failed_unit_is_logged_and_its_dependents_are_blocked(tmp_path):
    units = support.small_units()
    victim = next(unit for unit in units if unit.kind == BO)
    job = support.FailingJob(frozenset({victim.unit_id}))
    outcome = support.run(units, tmp_path / "run", job=job)
    assert outcome.status == engine.FINISHED_WITH_FAILURES
    assert outcome.failed == [victim.unit_id]
    dependents = [unit.unit_id for unit in units if unit.depends_on == victim.unit_id]
    assert outcome.blocked == dependents
    log = (tmp_path / "run" / "failures.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(log[0])["unit_id"] == victim.unit_id
    assert "planned failure" in json.loads(log[0])["error"]
    assert not engine.unit_directory(tmp_path / "run", support.settings(), victim.unit_id).exists()
    rerun = support.run(units, tmp_path / "run")
    assert sorted(rerun.completed) == sorted([victim.unit_id, *dependents])


def test_job_returning_undeclared_files_fails_the_unit(tmp_path):
    units = [unit for unit in support.small_units() if unit.kind == BO][:1]
    outcome = support.run(units, tmp_path / "run", job=support.WrongFilesJob())
    assert outcome.failed == [units[0].unit_id]
    log = (tmp_path / "run" / "failures.jsonl").read_text(encoding="utf-8")
    assert "UnitOutputError" in log
    assert support.leftovers(tmp_path / "run") == {"temporary": [], "unmarked": []}


def test_worker_caps_follow_the_learner_counts():
    units = support.small_units() + support.refit_only_units()
    caps, total = engine.worker_caps(units, {"random_forest": 24, "hist_gradient_boosting": 16})
    assert caps == {"random_forest": 24, "hist_gradient_boosting": 16}
    assert total == 24
    with pytest.raises(engine.RunStateError, match="no worker count"):
        engine.worker_caps(units, {"random_forest": 1})


def wait_and_signal(run_dir, process, count):
    support.wait_for_running(run_dir)
    for _ in range(count):
        process.send_signal(signal.SIGTERM)
        time.sleep(0.2)
    output, errors = process.communicate(timeout=120)
    return output.strip().splitlines()[-1] if output.strip() else errors


def test_one_sigterm_finishes_running_units_and_leaves_no_half_written_files(tmp_path):
    run_dir = tmp_path / "run"
    process = support.start_engine(run_dir, "support.SlowJob(1.5)")
    status = wait_and_signal(run_dir, process, 1)
    assert status == engine.STOPPED
    assert support.leftovers(run_dir) == {"temporary": [], "unmarked": []}
    finished = [p for p in (run_dir / "units").iterdir() if p.is_dir()]
    assert 1 <= len(finished) < len(support.small_units())
    progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == engine.STOPPED and progress["current_units"] == []


def test_two_sigterms_discard_running_units_and_leave_no_half_written_files(tmp_path):
    run_dir = tmp_path / "run"
    process = support.start_engine(run_dir, "support.SlowJob(30)")
    status = wait_and_signal(run_dir, process, 2)
    assert status == engine.INTERRUPTED
    assert support.leftovers(run_dir) == {"temporary": [], "unmarked": []}
    assert [p for p in (run_dir / "units").iterdir()] == []
    outcome = support.run(support.small_units(), run_dir)
    assert outcome.done_before == [] and outcome.reset == []
    assert outcome.status == engine.FINISHED
