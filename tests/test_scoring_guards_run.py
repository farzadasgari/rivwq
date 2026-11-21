import dataclasses

import pandas as pd
import pytest

from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import scoring_inputs as sinp
from rivwq.validation import scoring_run
from rivwq.validation.runner_unit import REFIT
from tests import support_runner
from tests import support_scoring as support
from tests import support_scoring_run as run_support


def run_units():
    return support_runner.plan().units


def finished_run(tmp_path, **progress):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    run_support.write_status(run_dir, run_units(), **progress)
    return run_dir


def test_finished_run_passes(tmp_path):
    run_dir = finished_run(tmp_path)
    progress, manifest = scoring_run.check_run_finished(run_dir, support.runner(), run_units())
    assert progress["status"] == engine.FINISHED
    assert manifest["status"] == engine.FINISHED


@pytest.mark.parametrize(
    ("progress", "problem"),
    [
        ({"status": "stopped"}, "status is 'stopped'"),
        ({"units_done": 4113}, "units_done 4113"),
        ({"units_failed": 1}, "units_failed is 1"),
        ({"units_blocked": 2}, "units_blocked is 2"),
        ({"units_total": 10}, "units_total 10"),
    ],
)
def test_unfinished_run_is_refused(tmp_path, progress, problem):
    run_dir = finished_run(tmp_path, **progress)
    with pytest.raises(scoring_run.RunNotFinishedError, match=problem):
        scoring_run.check_run_finished(run_dir, support.runner(), run_units())


def test_failure_lines_are_refused(tmp_path):
    run_dir = finished_run(tmp_path)
    (run_dir / support.runner()["files"]["failures"]).write_text('{"unit_id": "x"}\n')
    with pytest.raises(scoring_run.RunNotFinishedError, match="1 failure lines"):
        scoring_run.check_run_finished(run_dir, support.runner(), run_units())


def test_plan_with_a_unit_outside_the_config_plan_is_refused(tmp_path):
    run_dir = finished_run(tmp_path)
    with pytest.raises(scoring_run.RunNotFinishedError, match="1 units not in the config plan"):
        scoring_run.check_run_finished(run_dir, support.runner(), run_units()[:-1])


def test_plan_missing_a_unit_is_refused(tmp_path):
    run_dir = finished_run(tmp_path)
    plan_path = run_dir / support.runner()["files"]["plan"]
    pd.read_csv(plan_path).iloc[1:].to_csv(plan_path, index=False)
    with pytest.raises(scoring_run.RunNotFinishedError, match="misses 1"):
        scoring_run.check_run_finished(run_dir, support.runner(), run_units())


def test_missing_progress_is_refused(tmp_path):
    run_dir = finished_run(tmp_path)
    (run_dir / support.runner()["files"]["progress"]).unlink()
    with pytest.raises(scoring_run.RunNotFinishedError, match="progress.json is missing"):
        scoring_run.check_run_finished(run_dir, support.runner(), run_units())


def run_manifest(tmp_path):
    run_dir = finished_run(tmp_path)
    return engine.read_json(run_dir / support.runner()["files"]["manifest"])


def other_paths():
    return scoring_run.config_paths(scoring_run.load_scoring_config(scoring_run.CONFIG_DIR))


def check_hashes(manifest):
    return scoring_run.check_config_hashes(manifest, support_runner.REPO_ROOT, other_paths())


def test_unchanged_configs_pass_and_every_file_is_recorded(tmp_path):
    manifest = run_manifest(tmp_path)
    check = check_hashes(manifest)
    assert set(check) == set(manifest["config_sha256"]) | set(other_paths())
    assert all(entry["equal"] for entry in check.values() if entry["hashed_by_run"])
    assert not check["config/scoring.yaml"]["hashed_by_run"]


@pytest.mark.parametrize(
    "path",
    [
        "config/models.yaml",
        "config/validation_runner.yaml",
        "config/validation_budget.yaml",
        "config/sites.yaml",
    ],
)
def test_any_config_hashed_by_the_run_that_changed_is_refused(tmp_path, path):
    manifest = run_manifest(tmp_path)
    manifest["config_sha256"][path] = "0" * 64
    with pytest.raises(scoring_run.ConfigMismatchError, match=path):
        check_hashes(manifest)


def test_a_config_hashed_by_the_run_that_is_missing_now_is_refused(tmp_path):
    manifest = run_manifest(tmp_path)
    manifest["config_sha256"]["config/removed.yaml"] = "0" * 64
    with pytest.raises(scoring_run.ConfigMismatchError, match="config/removed.yaml"):
        check_hashes(manifest)


def test_a_config_the_run_did_not_hash_is_recorded_not_refused(tmp_path):
    manifest = run_manifest(tmp_path)
    del manifest["config_sha256"]["config/validation_budget.yaml"]
    check = check_hashes(manifest)
    entry = check["config/validation_budget.yaml"]
    assert entry["run"] is None and not entry["hashed_by_run"] and not entry["equal"]


def test_unit_without_a_valid_marker_is_refused(tmp_path):
    unit = run_support.unit_for(REFIT, support.RF, support.TURBIDITY, "Full", "kansas")
    expected = run_support.expected_frame(support.TURBIDITY, "kansas", 4)
    predictions = run_support.prediction_rows(expected, "kansas", [0, 1, 2, 3, 4], "log10")
    run_dir = tmp_path / "run"
    run_support.write_unit(run_dir, unit, predictions, 4)
    assert scoring_run.verify_units(run_dir, support.runner(), [unit])
    path = sinp.predictions_path(run_dir, unit, support.runner())
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(scoring_run.UnitVerificationError, match="1 of 1"):
        scoring_run.verify_units(run_dir, support.runner(), [unit])


def fake_sources(root):
    return rd.Sources(
        root / "matched" / "modelling.parquet",
        root / "matched" / "covariates.parquet",
        root / "tidy",
        root / "splits",
        {},
        None,
        None,
    )


@pytest.mark.parametrize("inside", ["run", "splits", "matched", "tidy", "config"])
def test_out_dir_inside_an_input_folder_is_refused(tmp_path, inside):
    sources = fake_sources(tmp_path)
    folders = scoring_run.input_folders(tmp_path / "run", sources, tmp_path / "config")
    outputs = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)["outputs"]
    with pytest.raises(scoring_run.OutDirError, match="inside the input folder"):
        scoring_run.check_out_dir(tmp_path / inside / "scores", folders, outputs)
    scoring_run.check_out_dir(tmp_path / "scores", folders, outputs)


def test_out_dir_with_earlier_outputs_is_refused(tmp_path):
    outputs = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)["outputs"]
    (tmp_path / outputs["labels"]).write_text("old")
    with pytest.raises(scoring_run.OutDirError, match="already holds"):
        scoring_run.check_out_dir(tmp_path, [], outputs)


def test_real_run_folder_needs_run_real(tmp_path):
    config = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)
    real_run = scoring_run.CODE_ROOT / "data" / "interim" / "validation_runner" / "runs" / "x"
    with pytest.raises(scoring_run.RealDataError, match="--run-real"):
        scoring_run.assert_real_allowed(real_run, fake_sources(tmp_path), config, False)
    reasons = scoring_run.assert_real_allowed(real_run, fake_sources(tmp_path), config, True)
    assert reasons


def test_real_tables_need_run_real(tmp_path):
    config = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)
    real = dataclasses.replace(fake_sources(tmp_path), expected_sha256_prefix="e53842c5")
    with pytest.raises(scoring_run.RealDataError, match="checksum"):
        scoring_run.assert_real_allowed(tmp_path / "run", real, config, False)


def test_path_checks_refuse_before_any_source_is_built(tmp_path):
    config = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)
    real_run = scoring_run.CODE_ROOT / "data" / "interim" / "validation_runner" / "runs" / "x"
    with pytest.raises(scoring_run.RealDataError, match="--run-real"):
        scoring_run.assert_paths_allowed(
            real_run, tmp_path / "splits", tmp_path / "config", tmp_path / "out", config, False
        )
    scoring_run.assert_paths_allowed(
        real_run, tmp_path / "splits", tmp_path / "config", tmp_path / "out", config, True
    )


def test_path_checks_refuse_an_out_dir_inside_the_splits_folder(tmp_path):
    config = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)
    splits = tmp_path / "splits"
    with pytest.raises(scoring_run.OutDirError, match="inside the input folder"):
        scoring_run.assert_paths_allowed(
            tmp_path / "run", splits, tmp_path / "config", splits / "out", config, False
        )
