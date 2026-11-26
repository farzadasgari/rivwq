import shutil

import pytest

from rivwq.validation import ext_config as ec
from rivwq.validation import ext_e2 as e2
from rivwq.validation import ext_refit as er
from rivwq.validation import runner_engine as engine
from rivwq.validation.runner_jobs import sha256_bytes
from tests import support_extension as sx

CONFIG = sx.config()
LAYER = sx.inputs()["settings"]["scope"]["layer"]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    synthetic = sx.shared(tmp_path_factory)
    ctx = sx.package_context(synthetic)
    table = e2.descriptor_table(CONFIG, ctx.values, LAYER)
    planned = e2.plan(ctx)
    chosen = [unit for unit in planned["units"] if unit.target == "turbidity"]
    units = [
        *[unit for unit in chosen if unit.learner == "random_forest"][:2],
        *[unit for unit in chosen if unit.learner == "hist_gradient_boosting"][:2],
    ]
    return ctx, units, e2.job(ctx, planned, table)


def unit_bytes(run_dir, units) -> dict[str, str]:
    return {
        unit.unit_id: sha256_bytes(
            (sx.unit_dir(run_dir, unit.unit_id) / "predictions.parquet").read_bytes()
        )
        for unit in units
    }


def test_refit_predictions_are_identical_with_one_and_two_workers(prepared, tmp_path):
    ctx, units, job = prepared
    one, two = tmp_path / "one" / "e2.partial", tmp_path / "two" / "e2.partial"
    sx.run_refits(ctx, one, units, job, 1)
    sx.run_refits(ctx, two, units, job, 2)
    assert unit_bytes(one, units) == unit_bytes(two, units)
    for folder, count in ((one, 1), (two, 2)):
        manifest = engine.read_json(folder / sx.runner()["files"]["manifest"])
        assert manifest["sessions"][0]["extension"]["workers"] == count
        assert set(manifest["sessions"][0]["workers"].values()) == {count}


def test_the_session_records_the_extension_config_hash(prepared, tmp_path):
    ctx, units, job = prepared
    folder = tmp_path / "e2.partial"
    sx.run_refits(ctx, folder, units[:1], job, 1)
    manifest = engine.read_json(folder / sx.runner()["files"]["manifest"])
    recorded = manifest["config_sha256"][ec.CONFIG_NAME]
    assert recorded == sha256_bytes((sx.REPO_ROOT / ec.CONFIG_NAME).read_bytes())
    assert manifest["status"] == engine.FINISHED


def test_resume_keeps_finished_units_and_computes_only_the_missing_one(prepared, tmp_path):
    ctx, units, job = prepared
    folder = tmp_path / "e2.partial"
    sx.run_refits(ctx, folder, units[:3], job, 2)
    before = unit_bytes(folder, units[:3])
    shutil.rmtree(sx.unit_dir(folder, units[1].unit_id))
    result = sx.run_refits(ctx, folder, units[:3], job, 2, resume=True)
    assert result["outcome"]["completed"] == [units[1].unit_id]
    assert sorted(result["outcome"]["done_before"]) == sorted([units[0].unit_id, units[2].unit_id])
    assert unit_bytes(folder, units[:3]) == before
    manifest = engine.read_json(folder / sx.runner()["files"]["manifest"])
    assert [session["extension"]["resume"] for session in manifest["sessions"]] == [False, True]


def test_a_new_run_into_an_existing_run_folder_is_refused(prepared, tmp_path):
    ctx, units, job = prepared
    folder = tmp_path / "e2.partial"
    sx.run_refits(ctx, folder, units[:1], job, 1)
    with pytest.raises(engine.RunStateError, match="pass --resume"):
        sx.run_refits(ctx, folder, units[:1], job, 1)


def test_a_changed_hyperparameter_file_stops_the_run_before_the_next_unit(prepared, tmp_path):
    ctx, units, job = prepared
    broken = dict(job.hyperparameters)
    first = units[0].unit_id
    broken[first] = {**broken[first], "sha256": "0" * 64}
    failing = er.RefitJob(
        job.sources,
        job.repo_root,
        job.data_units,
        broken,
        job.best_key,
        job.predictions_name,
        job.package,
        job.inner,
        job.descriptors,
        preload_modules=job.preload_modules,
    )
    folder = tmp_path / "e2.partial"
    with pytest.raises(er.RunNotFinishedError, match="resume the same run"):
        sx.run_refits(ctx, folder, units[:2], failing, 1)
    failures = (folder / sx.runner()["files"]["failures"]).read_text(encoding="utf-8")
    assert first in failures and "differs from the hash" in failures
    manifest = engine.read_json(folder / sx.runner()["files"]["manifest"])
    assert manifest["status"] == engine.STOPPED
    assert not (sx.unit_dir(folder, units[1].unit_id) / "predictions.parquet").exists()
