import dataclasses
import json

import pandas as pd
import pytest

from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import ladder_rung_run as lr
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from tests import support_ladder_rung as sl
from tests import support_runner as support

LEARNER, TARGET, SET = "hist_gradient_boosting", "dissolved_oxygen", "S"


def prepare(root, model_sources, folds=None):
    repo = sl.rung_repo(root / "repo")
    units = sl.pick(LEARNER, TARGET, SET, folds)
    rows = sl.synthetic_rows(units, model_sources)
    config = sl.synthetic_config(rows)
    models_run = sl.write_models_run(sl.runs_dir(repo) / "models_v1", config, units, rows)
    job = sl.synthetic_job(config, units, model_sources, models_run, rows)
    return {
        "repo": repo,
        "units": units,
        "rows": rows,
        "config": config,
        "models_run": models_run,
        "job": job,
    }


def execute(setup, job=None, run_id=None, workers=2):
    return lr.execute_rung_run(
        setup["repo"],
        setup["config"],
        sl.sub_plan(setup["units"]),
        job or setup["job"],
        sl.runs_dir(setup["repo"]),
        run_id or setup["config"]["run_id"],
        False,
        {"random_forest": workers, "hist_gradient_boosting": workers},
        support.settings(),
        setup["models_run"],
        show_progress=False,
    )


@pytest.fixture(scope="module")
def finished(model_sources, tmp_path_factory):
    setup = prepare(tmp_path_factory.mktemp("rung_real_job"), model_sources)
    before = sl.listing(setup["models_run"])
    result = execute(setup)
    return {**setup, "result": result, "before": before}


def summary(run_dir, unit_id):
    path = engine.unit_directory(run_dir, support.settings(), unit_id) / "summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def predictions(run_dir, unit_id):
    path = engine.unit_directory(run_dir, support.settings(), unit_id) / "predictions.parquet"
    return pd.read_parquet(path)


def test_real_job_finishes_every_unit_with_verified_hashes(finished):
    outcome = finished["result"]["outcome"]
    assert outcome["status"] == engine.FINISHED
    assert len(outcome["completed"]) == len(finished["units"]) == 11
    for unit in finished["units"]:
        unit_dir = engine.unit_directory(
            finished["result"]["run_dir"], support.settings(), unit.unit_id
        )
        assert engine.verify_unit(unit_dir, support.settings()) is not None


def test_run_folder_is_the_configured_one_next_to_the_models_run(finished):
    run_dir = finished["result"]["run_dir"]
    assert run_dir == sl.runs_dir(finished["repo"]) / "ladder_rung_v1"
    assert run_dir.parent == finished["models_run"].parent
    assert sl.listing(finished["models_run"]) == finished["before"]


def test_units_use_the_frozen_hyperparameters_and_seeds_zero_to_four(finished):
    run_dir = finished["result"]["run_dir"]
    bo_id = lp.frozen_bo_id(finished["config"], TARGET, LEARNER, SET)
    for unit in finished["units"]:
        content = summary(run_dir, unit.unit_id)
        assert content["hyperparameters"] == sl.BEST_PARAMS[LEARNER]
        assert content["hyperparameters_from"] == bo_id
        assert content["hyperparameters_source_run"] == "models_v1"
        assert content["hyperparameters_run"] == "frozen"
        assert content["scenario"] == "rung_frozen_logo"
        assert content["seeds"] == [0, 1, 2, 3, 4]
        assert content["training_weights"] is None
        assert content["split_files"] == [lp.split_file_name(finished["config"], TARGET)]


def test_held_out_rows_equal_the_headline_refit_rows(finished):
    run_dir = finished["result"]["run_dir"]
    total = 0
    for unit in finished["units"]:
        content = summary(run_dir, unit.unit_id)
        expected = finished["rows"][TARGET][unit.fold]
        assert {"train_rows": content["train_rows"], "test_rows": content["test_rows"]} == expected
        frame = predictions(run_dir, unit.unit_id)
        assert len(frame) == 5 * content["test_rows"]
        assert sorted(frame["seed"].unique()) == [0, 1, 2, 3, 4]
        assert set(frame["fold"]) == {unit.fold}
        assert set(frame["cv_group"]) == {unit.fold}
        total += content["test_rows"]
    assert total == finished["config"]["expected_test_rows"][TARGET]


def test_manifest_records_the_release_the_source_run_and_a_clean_head(finished):
    manifest = finished["result"]["manifest"]
    session = manifest["sessions"][0]
    assert session["git"]["dirty"] is False
    assert session["job"] == "rung" and session["job_is_dummy"] is False
    release = session["rung"]["release"]
    assert release["tag"] == "prereg-rung-v1"
    assert release["head"] == release["tag_commit"] == session["git"]["head"]
    assert release["config_sha256"] == manifest["config_sha256"]["config/ladder_rung.yaml"]
    assert session["rung"]["models_run"]["run_id"] == "models_v1"
    assert len(session["rung"]["frozen_bo_best_sha256"]) == 1


def refused(setup, error, match=None):
    with pytest.raises(error, match=match):
        execute(setup)
    assert not (sl.runs_dir(setup["repo"]) / "ladder_rung_v1").exists()


def test_dirty_repository_is_refused_before_any_write(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    (setup["repo"] / "extra.txt").write_text("x", encoding="utf-8")
    refused(setup, guards.DirtyRepoError)


def test_missing_tag_is_refused(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    support.git(setup["repo"], "tag", "-d", "prereg-rung-v1")
    refused(setup, guards.MissingTagError)


def test_head_after_the_tag_is_refused(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    (setup["repo"] / "later.txt").write_text("x", encoding="utf-8")
    support.git(setup["repo"], "add", "later.txt")
    support.git(setup["repo"], "commit", "--quiet", "-m", "later")
    refused(setup, lg.HeadNotTaggedError)


def test_changed_rung_config_is_refused(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    path = setup["repo"] / "config" / "ladder_rung.yaml"
    recorded = sl.config_sha256(path)
    path.write_text(path.read_text(encoding="utf-8") + "extra: 1\n", encoding="utf-8")
    support.git(setup["repo"], "commit", "--quiet", "-am", "change rung config")
    message = sl.tag_message(setup["repo"], recorded)
    support.git(setup["repo"], "tag", "-f", "-a", "prereg-rung-v1", "-m", message)
    refused(setup, lg.ConfigHashError, "differs from the value")


def test_bad_frozen_marker_is_refused(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    bo_id = lp.frozen_bo_id(setup["config"], TARGET, LEARNER, SET)
    best = (
        engine.unit_directory(setup["models_run"], support.settings(), bo_id)
        / "best_hyperparameters.json"
    )
    best.write_text(best.read_text(encoding="utf-8") + " ", encoding="utf-8")
    refused(setup, lg.FrozenBoError)


def test_job_built_from_other_sources_is_refused(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    other = dataclasses.replace(setup["job"], source_run="another_run")
    with pytest.raises(lr.JobSourceError, match="source run"):
        execute(setup, job=other)


def test_non_rung_real_job_is_refused(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    with pytest.raises(lr.JobSourceError, match="needs the rung job"):
        execute(setup, job=setup["job"].models)


def test_real_run_with_another_run_id_is_refused(model_sources, tmp_path):
    setup = prepare(tmp_path, model_sources, folds=2)
    with pytest.raises(lg.RunDirError):
        execute(setup, run_id="other_id")
