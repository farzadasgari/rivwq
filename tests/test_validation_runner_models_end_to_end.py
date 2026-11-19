import json

import pytest

from rivwq.validation import runner_engine as engine
from rivwq.validation.runner_unit import BO, FLOOR, REFIT, REFIT_ONLY
from tests import support_runner as support
from tests import support_runner_models as sm


@pytest.fixture(scope="module")
def finished(model_sources, tmp_path_factory):
    root = tmp_path_factory.mktemp("end_to_end")
    repo = sm.clean_repo(root / "repo")
    units = sm.every_kind_plan()
    result = engine.execute_run(
        repo,
        support.plan(),
        units,
        sm.make_job(model_sources),
        root / "out",
        "every_kind",
        False,
        sm.ALL_WORKERS,
        support.settings(),
        {"scaled_down": True},
        show_progress=False,
    )
    return {"units": units, "result": result, "run_dir": result["run_dir"]}


def marker(run_dir, unit_id):
    return support.marker(run_dir, unit_id)


def test_scaled_down_plan_holds_every_unit_kind(finished):
    units = finished["units"]
    assert {unit.kind for unit in units} == {BO, REFIT, REFIT_ONLY, FLOOR}
    sources = {unit.hyperparameters_run for unit in units if unit.kind == REFIT_ONLY}
    assert sources == {"headline", "frozen"}
    assert {unit.scenario for unit in units if unit.kind == BO} == {"headline", "frozen"}


def test_every_unit_finishes_with_verified_hashes(finished):
    outcome = finished["result"]["outcome"]
    assert outcome["status"] == engine.FINISHED
    assert sorted(outcome["completed"]) == sorted(unit.unit_id for unit in finished["units"])
    assert outcome["failed"] == [] and outcome["blocked"] == []
    for unit in finished["units"]:
        unit_dir = sm.unit_dir(finished["run_dir"], unit.unit_id)
        assert engine.verify_unit(unit_dir, support.settings()) is not None


def test_dependents_start_after_their_bo_unit(finished):
    run_dir = finished["run_dir"]
    for unit in finished["units"]:
        if unit.depends_on is None:
            continue
        assert (
            marker(run_dir, unit.unit_id)["started_at"]
            >= marker(run_dir, unit.depends_on)["finished_at"]
        )


def test_refit_only_units_use_the_right_source_hyperparameters(finished):
    run_dir = finished["run_dir"]
    for unit in finished["units"]:
        if unit.kind not in (REFIT, REFIT_ONLY):
            continue
        summary = sm.summary(run_dir, unit.unit_id)
        source = sm.best_saved(run_dir, unit.depends_on)
        assert summary["hyperparameters"] == source["best_params"]
        assert summary["hyperparameters_from"] == unit.depends_on
        expected_scenario = "frozen" if unit.hyperparameters_run == "frozen" else "headline"
        assert f"__{expected_scenario}__" in unit.depends_on


def test_colorado_and_ladder_units_use_the_frozen_bo(finished):
    frozen = [
        unit
        for unit in finished["units"]
        if unit.kind == REFIT_ONLY and unit.hyperparameters_run == "frozen"
    ]
    assert {unit.fold for unit in frozen} == {"colorado", "2018"}
    colorado = next(unit for unit in frozen if unit.fold == "colorado")
    frame = sm.predictions(finished["run_dir"], colorado.unit_id)
    assert set(frame["site_no"]) == {"09180500"}
    assert len(frame) == 5 * frame["row_index"].nunique()


def test_bo_units_write_every_summary_field(finished):
    run_dir = finished["run_dir"]
    for unit in finished["units"]:
        if unit.kind != BO:
            continue
        summary = sm.summary(run_dir, unit.unit_id)
        for key in (
            "rows_used",
            "inner_folds",
            "best_trial_number",
            "duration_seconds",
            "failed_trials",
            "peak_resident_memory_mib",
            "target_scale",
        ):
            assert key in summary
        assert summary["inner_folds"] == unit.inner_folds
        assert summary["failed_trials"] == 0
        assert len(sm.trial_lines(run_dir, unit.unit_id)) == sm.FEW_TRIALS


def test_floor_and_refit_predictions_are_on_the_model_scale(finished):
    for unit in finished["units"]:
        if unit.kind == BO:
            continue
        frame = sm.predictions(finished["run_dir"], unit.unit_id)
        assert set(frame["target_scale"]) == {"raw"}
        assert frame["prediction"].notna().all()


def test_manifest_records_the_models_job_and_a_clean_repo(finished):
    manifest_path = finished["run_dir"] / support.settings()["files"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    session = manifest["sessions"][-1]
    assert session["job"] == "models"
    assert session["job_is_dummy"] is False
    assert session["git"]["dirty"] is False
    assert len(session["git"]["head"]) == 40
    assert session["stop_rule"]["factor"] == support.settings()["stop_rule"]["default_factor"]
    assert session["stop_reason"] is None
    progress = json.loads((finished["run_dir"] / "progress.json").read_text(encoding="utf-8"))
    assert progress["stop_reason"] is None
    assert set(progress["stop_rule"]["reference_hours"]) == {sm.HGB}
