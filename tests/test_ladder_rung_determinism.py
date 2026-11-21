import io
import json

import pytest

from rivwq.validation import ladder_rung_run as lr
from rivwq.validation import runner_engine as engine
from tests import support_ladder_rung as sl
from tests import support_runner as support


def dummy_units() -> list:
    return [
        unit
        for unit in sl.plan().units
        if unit.feature_set == "S" and unit.learner == "hist_gradient_boosting"
    ]


def dummy_run(out_dir, run_id, workers, units=None, stop_after=None, resume=False, stream=None):
    chosen = units or dummy_units()
    return lr.execute_rung_run(
        support.REPO_ROOT,
        sl.rung(),
        sl.sub_plan(chosen),
        support.dummy_job(),
        out_dir,
        run_id,
        resume,
        {"random_forest": workers, "hist_gradient_boosting": workers},
        support.settings(),
        None,
        stop_after=stop_after,
        show_progress=stream is not None,
        progress_stream=stream,
    )


def content_hashes(run_dir) -> dict:
    result = {}
    for unit in dummy_units():
        marker = support.marker(run_dir, unit.unit_id)
        result[unit.unit_id] = marker["files"]
    return result


@pytest.fixture(scope="module")
def one_worker(tmp_path_factory):
    out = tmp_path_factory.mktemp("rung_dummy")
    return dummy_run(out, "one", 1)


def test_dummy_rung_run_finishes_every_unit(one_worker):
    outcome = one_worker["outcome"]
    assert outcome["status"] == engine.FINISHED
    assert len(outcome["completed"]) == len(dummy_units()) == 24
    assert outcome["failed"] == [] and outcome["blocked"] == []


def test_results_are_identical_with_three_workers(one_worker, tmp_path):
    three = dummy_run(tmp_path, "three", 3)
    assert three["outcome"]["status"] == engine.FINISHED
    assert content_hashes(three["run_dir"]) == content_hashes(one_worker["run_dir"])


def test_stop_and_resume_give_identical_results(one_worker, tmp_path):
    first = dummy_run(tmp_path, "resumed", 2, stop_after=5)
    assert first["outcome"]["status"] == engine.STOPPED
    with pytest.raises(engine.RunStateError, match="--resume"):
        dummy_run(tmp_path, "resumed", 2)
    second = dummy_run(tmp_path, "resumed", 2, resume=True)
    assert second["outcome"]["status"] == engine.FINISHED
    assert len(second["outcome"]["done_before"]) >= 5
    assert content_hashes(second["run_dir"]) == content_hashes(one_worker["run_dir"])


def test_resume_with_a_changed_rung_config_hash_is_refused(tmp_path, monkeypatch):
    dummy_run(tmp_path, "changed", 2, stop_after=2)
    monkeypatch.setattr(lr.lg, "config_sha256", lambda repo_root, rung: "0" * 64)
    with pytest.raises(engine.RunStateError, match="config file changed"):
        dummy_run(tmp_path, "changed", 2, resume=True)


def test_manifest_records_git_versions_and_config_hashes(one_worker):
    manifest = json.loads((one_worker["run_dir"] / "run_manifest.json").read_text())
    session = manifest["sessions"][0]
    assert set(session["git"]) >= {"head", "dirty"}
    assert set(session["versions"]) >= {"python", "optuna", "scikit-learn", "numpy", "pandas"}
    assert "config/ladder_rung.yaml" in manifest["config_sha256"]
    assert "config/models.yaml" in manifest["config_sha256"]
    assert session["rung"]["scenario"] == "rung_frozen_logo"
    assert session["stop_rule"] is None
    assert session["memory_guard"]["min_available_gib"] == 1.5


def test_run_folder_holds_the_plan_and_records(one_worker):
    run_dir = one_worker["run_dir"]
    plan_lines = (run_dir / "plan.csv").read_text(encoding="utf-8").splitlines()
    assert len(plan_lines) == 25
    records = json.loads((run_dir / "plan_records.json").read_text(encoding="utf-8"))
    assert records["units"] == 24
    progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["units_done"] == progress["units_total"] == 24


def test_progress_lines_are_printed(tmp_path):
    stream = io.StringIO()
    result = dummy_run(tmp_path, "progress", 2, units=dummy_units()[:10], stream=stream)
    assert result["outcome"]["status"] == engine.FINISHED
    text = stream.getvalue()
    assert "PROGRESS rung units 10/10 100%" in text
    assert text.count("PROGRESS rung units") >= 5
