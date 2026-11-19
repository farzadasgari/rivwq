import ast
import dataclasses

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import amendments as am
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_jobs as jobs
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from tests import support_runner as support
from tests import support_runner_models as sm

RUNNER_MODULES = sorted((support.REPO_ROOT / "src" / "rivwq" / "validation").glob("runner_*.py"))
MODEL_FILE_SUFFIXES = {".pkl", ".pickle", ".joblib", ".npy", ".npz", ".skops"}
DISTINCT_VALUE = 123.456789


def imported_names(path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def real_sources_without_reading() -> rd.Sources:
    modelling, covariates = md.real_table_paths(support.REPO_ROOT)
    band = am.band_source_settings(support.inputs()["amendments"], support.REPO_ROOT)
    tidy = support.REPO_ROOT / band["tidy_dir"]
    return rd.Sources(modelling, covariates, tidy, support.REPO_ROOT, band, None, None)


@pytest.fixture(autouse=True)
def fresh_value_cache():
    md.VALUES_READ.clear()
    yield
    md.VALUES_READ.clear()


def test_runner_modules_import_no_pickle_or_joblib():
    assert RUNNER_MODULES
    for path in RUNNER_MODULES:
        assert not imported_names(path) & {"pickle", "joblib", "dill", "cloudpickle", "skops"}


def test_a_run_writes_no_fitted_model_files(model_sources, tmp_path):
    units = sm.fchl_plan(learners=(sm.HGB,), folds=1)
    outcome = sm.run(units, tmp_path / "run", sm.make_job(model_sources))
    assert outcome.status == engine.FINISHED
    written = [path for path in (tmp_path / "run").rglob("*") if path.is_file()]
    assert not [path for path in written if path.suffix in MODEL_FILE_SUFFIXES]
    for unit in units:
        names = {path.name for path in sm.unit_dir(tmp_path / "run", unit.unit_id).iterdir()}
        declared = set(sm.make_job(model_sources).output_names(unit))
        assert names == declared | {"summary.json", "_done.json"}


def test_trial_override_is_refused_on_the_real_tables():
    sources = real_sources_without_reading()
    with pytest.raises(md.RealTablesError, match="real 2018-2024"):
        sm.make_job(sources)
    renamed = dataclasses.replace(sources, modelling_table=support.REPO_ROOT / "elsewhere.parquet")
    with pytest.raises(md.RealTablesError, match="covariates"):
        sm.make_job(renamed)


def test_trial_override_is_refused_on_sources_with_the_real_checksum(model_sources):
    flagged = dataclasses.replace(model_sources, expected_sha256_prefix="b77916c4")
    with pytest.raises(md.RealTablesError, match="checksum"):
        sm.make_job(flagged)


def test_real_job_without_overrides_uses_the_registered_trial_count(model_sources):
    job = rm.models_job(support.settings(), model_sources)
    assert job.trials(support.inputs()) == support.inputs()["models"]["optimization"]["trials"]
    assert job.requires_clean_repo
    assert job.reads_real_data
    assert {"bo", "refit", "refit_only", "floor"} == set(job.kinds)


def test_registry_adds_the_models_job_and_keeps_the_dummy(model_sources):
    job = rm.models_job(support.settings(), model_sources)
    registry = jobs.job_registry(support.settings(), (job,))
    assert sorted(registry) == ["dummy", "models"]
    assert registry["models"] is job
    with pytest.raises(ValueError, match="twice"):
        jobs.job_registry(support.settings(), (job, job))


@pytest.mark.parametrize("folder", ["sealed_tables", "dropped_tables", "gee_pilot_x", "run_2025"])
def test_forbidden_names_are_still_refused(model_sources, tmp_path, folder):
    sources = sm.copied_sources(model_sources, tmp_path, folder=folder)
    job = sm.make_job(sources)
    unit = sm.find("bo", sm.HGB, "fchl", sm.FCHL_STATION, "S", sm.fchl_folds(1)[0])
    with pytest.raises(guards.ForbiddenInputError):
        job.run(jobs.JobRequest(unit, None, (0,)))


def test_real_job_refuses_a_dirty_repo(model_sources, tmp_path):
    repo = sm.clean_repo(tmp_path / "repo")
    (repo / "untracked.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(guards.DirtyRepoError):
        engine.execute_run(
            repo,
            support.plan(),
            sm.fchl_plan(learners=(sm.HGB,), folds=1),
            sm.make_job(model_sources),
            tmp_path / "out",
            "dirty",
            False,
            sm.ALL_WORKERS,
            support.settings(),
            {},
            show_progress=False,
        )
    assert not (tmp_path / "out").exists()


def test_real_job_refuses_a_failed_frozen_file_check(model_sources, tmp_path):
    repo = sm.clean_repo(tmp_path / "repo")
    with open(repo / "config" / "models.yaml", "a", encoding="utf-8") as handle:
        handle.write("changed: true\n")
    with pytest.raises(guards.FrozenFileError):
        engine.execute_run(
            repo,
            support.plan(),
            sm.fchl_plan(learners=(sm.HGB,), folds=1),
            sm.make_job(model_sources),
            tmp_path / "out",
            "frozen",
            False,
            sm.ALL_WORKERS,
            support.settings(),
            {},
            show_progress=False,
        )
    assert not (tmp_path / "out").exists()


def test_a_target_read_outside_the_loader_raises(model_sources):
    with md.guarded_reads(support.inputs()):
        with pytest.raises(guards.TargetValueReadError):
            pd.read_parquet(model_sources.modelling_table, columns=["site_no", "value"])
        with pytest.raises(guards.TargetValueReadError):
            pd.read_parquet(model_sources.modelling_table)


def test_the_loader_reads_target_values_once_per_process(model_sources, monkeypatch):
    metadata = rd.load_tables(model_sources, support.inputs())["metadata"]
    first = md.read_target_values(model_sources, support.inputs(), metadata)
    monkeypatch.setattr(pd, "read_parquet", None)
    second = md.read_target_values(model_sources, support.inputs(), metadata)
    assert first is second
    assert len(first) == len(metadata)


def test_non_null_assertion_fails_with_counts_only(model_sources, tmp_path, capsys):
    frame = pd.read_parquet(model_sources.modelling_table)
    frame["value"] = DISTINCT_VALUE
    frame.loc[frame.index[:3], "value"] = np.nan
    frame.loc[frame.index[3], "value"] = np.inf
    sources = sm.copied_sources(model_sources, tmp_path, modelling_frame=frame)
    job = sm.make_job(sources)
    unit = sm.find("bo", sm.HGB, "fchl", sm.FCHL_STATION, "S", sm.fchl_folds(1)[0])
    with pytest.raises(md.TargetValueError) as raised:
        job.run(jobs.JobRequest(unit, None, (0,)))
    message = str(raised.value)
    assert f"4 of {len(frame)} rows" in message
    assert "3 missing or not numeric, 1 infinite" in message
    assert "123.45" not in message
    captured = capsys.readouterr()
    assert "123.45" not in captured.out + captured.err


def test_non_numeric_values_are_counted_not_printed(model_sources, tmp_path):
    frame = pd.read_parquet(model_sources.modelling_table)
    frame["value"] = frame["value"].astype(str)
    frame.loc[frame.index[0], "value"] = "secret_text_value"
    sources = sm.copied_sources(model_sources, tmp_path, modelling_frame=frame)
    metadata = rd.load_tables(sources, support.inputs())["metadata"]
    with pytest.raises(md.TargetValueError) as raised:
        md.read_target_values(sources, support.inputs(), metadata)
    assert "secret_text_value" not in str(raised.value)
    assert "1 of" in str(raised.value)


def test_cli_models_job_needs_a_splits_dir(tmp_path):
    result = support.cli("--run", "--job", "models", "--out-dir", str(tmp_path / "out"))
    assert result.returncode != 0
    assert "needs --splits-dir" in result.stderr
    assert not (tmp_path / "out").exists()
