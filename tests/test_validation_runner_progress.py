import json

import pytest

from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_plan as rp
from tests import support_runner as support

PROGRESS_FIELDS = {
    "run_id",
    "status",
    "units_done",
    "units_total",
    "units_failed",
    "units_blocked",
    "current_units",
    "elapsed_seconds",
    "elapsed_seconds_all_sessions",
    "projected_remaining_seconds",
    "projection",
    "planned_cost_done",
    "planned_cost_total",
    "started_at",
    "updated_at",
}
VERSION_FIELDS = {"python", "optuna", "scikit-learn", "numpy", "pandas"}
FROZEN_PATHS = ["config/validation.yaml", "config/validation_amendments.yaml", "config/models.yaml"]


def progress(run_dir):
    return json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))


def execute(tmp_path, run_id, resume=False, units=None, stop_after=None):
    return engine.execute_run(
        support.REPO_ROOT,
        support.plan(),
        units or support.small_units(),
        support.dummy_job(),
        tmp_path / "out",
        run_id,
        resume,
        {"random_forest": 2, "hist_gradient_boosting": 2},
        support.settings(),
        {"learner": "random_forest", "target": "fchl"},
        stop_after=stop_after,
        show_progress=False,
    )


def test_progress_json_has_every_field_after_a_finished_run(tmp_path):
    units = support.small_units()
    support.run(units, tmp_path / "run")
    payload = progress(tmp_path / "run")
    assert set(payload) == PROGRESS_FIELDS
    assert payload["status"] == engine.FINISHED
    assert payload["units_done"] == payload["units_total"] == len(units)
    assert payload["current_units"] == []
    assert payload["projected_remaining_seconds"] == 0.0
    assert payload["planned_cost_done"] == pytest.approx(payload["planned_cost_total"], abs=1e-3)


def test_progress_after_a_stop_projects_the_remaining_time(tmp_path):
    units = support.small_units()
    support.run(units, tmp_path / "run", workers=1, stop_after=1)
    payload = progress(tmp_path / "run")
    assert payload["status"] == engine.STOPPED
    assert payload["units_done"] == 1 < payload["units_total"]
    assert payload["projected_remaining_seconds"] > 0
    assert payload["elapsed_seconds"] > 0


def test_progress_is_plain_json_readable_with_cat(tmp_path):
    support.run(support.small_units(), tmp_path / "run")
    text = (tmp_path / "run" / "progress.json").read_text(encoding="utf-8")
    assert text.startswith("{\n") and json.loads(text)["run_id"] == "run"


def test_tqdm_bar_shows_cost_and_units(tmp_path, capfd):
    units = support.small_units()
    support.run(units, tmp_path / "run", progress=True)
    errors = capfd.readouterr().err
    assert "cost-s" in errors
    assert f"units {len(units)}/{len(units)}" in errors


def test_manifest_records_run_git_versions_workers_and_frozen_hashes(tmp_path):
    result = execute(tmp_path, "manifest_run")
    manifest = json.loads((result["run_dir"] / "run_manifest.json").read_text(encoding="utf-8"))
    session = manifest["sessions"][0]
    assert manifest["run_id"] == "manifest_run"
    assert manifest["plan_hash"] == rp.plan_hash(support.small_units())
    assert len(session["git"]["head"]) == 40
    assert isinstance(session["git"]["dirty"], bool)
    assert set(session["versions"]) == VERSION_FIELDS
    assert session["cpu_count"] >= 1
    assert session["workers"] == {"random_forest": 2, "hist_gradient_boosting": 2}
    assert session["started_at"] and session["ended_at"]
    assert session["job"] == "dummy" and session["job_is_dummy"]
    assert set(session["thread_environment"].values()) == {"1"}
    for path in FROZEN_PATHS:
        assert len(session["config_sha256"][path]) == 64
    frozen = {entry["path"]: entry["sha256"] for entry in manifest["frozen_files"]}
    assert sorted(frozen) == sorted(FROZEN_PATHS)
    assert all(frozen[path] == session["config_sha256"][path] for path in FROZEN_PATHS)
    assert manifest["status"] == engine.FINISHED


def test_existing_run_id_needs_resume_and_resume_adds_a_session(tmp_path):
    first = execute(tmp_path, "twice", stop_after=2)
    assert first["outcome"]["status"] == engine.STOPPED
    with pytest.raises(engine.RunStateError, match="pass --resume"):
        execute(tmp_path, "twice")
    second = execute(tmp_path, "twice", resume=True)
    assert second["outcome"]["status"] == engine.FINISHED
    manifest = json.loads((second["run_dir"] / "run_manifest.json").read_text(encoding="utf-8"))
    assert [s["status"] for s in manifest["sessions"]] == [engine.STOPPED, engine.FINISHED]
    payload = progress(second["run_dir"])
    assert payload["elapsed_seconds_all_sessions"] >= payload["elapsed_seconds"]


def test_resume_of_a_missing_run_is_refused(tmp_path):
    with pytest.raises(engine.RunStateError, match="nothing to resume"):
        execute(tmp_path, "missing", resume=True)


def test_resume_with_another_plan_is_refused(tmp_path):
    execute(tmp_path, "changed", stop_after=1)
    with pytest.raises(engine.RunStateError, match="plan changed"):
        execute(tmp_path, "changed", resume=True, units=support.small_units(limit_folds=1))


def test_cli_dummy_run_lists_floors_as_not_run(tmp_path):
    result = support.cli(
        "--run",
        "--job",
        "dummy",
        "--target",
        "fchl",
        "--workers",
        "4",
        "--out-dir",
        str(tmp_path),
        "--run-id",
        "cli_run",
    )
    assert result.returncode == 0, result.stderr
    assert "finished run cli_run" in result.stdout
    assert "276 completed" in result.stdout
    assert "22 not run by job dummy" in result.stdout
    run_dir = tmp_path / "cli_run"
    assert progress(run_dir)["units_done"] == 276
    names = [path.name for path in (run_dir / "units").iterdir()]
    assert len(names) == 276
    assert not [name for name in names if name.startswith("floor__")]
