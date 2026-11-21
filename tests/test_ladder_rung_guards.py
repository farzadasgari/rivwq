import json

import pytest

from rivwq.matching import primary
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import ladder_rung_run as lr
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_model_data as md
from tests import support_ladder_rung as sl
from tests import support_runner as support

LEARNER, TARGET, SET = "hist_gradient_boosting", "dissolved_oxygen", "S"


def fake_rows(units) -> dict:
    rows = {}
    for unit in units:
        rows.setdefault(unit.target, {})[unit.fold] = {"train_rows": 90, "test_rows": 10}
    return rows


@pytest.fixture
def small(tmp_path):
    units = sl.pick(LEARNER, TARGET, SET, folds=2)
    rows = fake_rows(units)
    config = sl.synthetic_config(rows)
    models_run = sl.write_models_run(tmp_path / "runs" / "models_v1", config, units, rows)
    return {"units": units, "rows": rows, "config": config, "models_run": models_run}


def git_state(repo):
    return primary.git_state(repo)


def test_release_passes_on_a_clean_tagged_head_with_the_recorded_hash(tmp_path):
    repo = sl.rung_repo(tmp_path / "repo")
    record = lg.assert_release(repo, sl.rung(), git_state(repo))
    assert record["config_sha256"] == record["recorded_sha256"]
    assert record["head"] == record["tag_commit"]
    assert record["dirty"] is False


def test_release_refuses_a_missing_tag(tmp_path):
    repo = sl.rung_repo(tmp_path / "repo", tag=False)
    with pytest.raises(guards.MissingTagError, match="prereg-rung-v1"):
        lg.assert_release(repo, sl.rung(), git_state(repo))


def test_release_refuses_a_lightweight_tag(tmp_path):
    repo = sl.rung_repo(tmp_path / "repo", annotated=False)
    with pytest.raises(guards.FrozenFileError, match="not an annotated tag"):
        lg.assert_release(repo, sl.rung(), git_state(repo))


def test_release_refuses_a_dirty_repository(tmp_path):
    repo = sl.rung_repo(tmp_path / "repo")
    (repo / "extra.txt").write_text("x", encoding="utf-8")
    with pytest.raises(guards.DirtyRepoError):
        lg.assert_release(repo, sl.rung(), git_state(repo))


def test_release_refuses_a_head_that_is_not_the_tagged_commit(tmp_path):
    repo = sl.rung_repo(tmp_path / "repo")
    (repo / "later.txt").write_text("x", encoding="utf-8")
    support.git(repo, "add", "later.txt")
    support.git(repo, "commit", "--quiet", "-m", "later commit")
    with pytest.raises(lg.HeadNotTaggedError):
        lg.assert_release(repo, sl.rung(), git_state(repo))


def test_release_refuses_a_config_hash_that_differs_from_the_tag_message(tmp_path):
    repo = sl.rung_repo(tmp_path / "repo", recorded="0" * 64)
    with pytest.raises(lg.ConfigHashError, match="differs from the value"):
        lg.assert_release(repo, sl.rung(), git_state(repo))


@pytest.mark.parametrize("lines", [0, 2])
def test_release_refuses_a_tag_message_without_exactly_one_hash_line(tmp_path, lines):
    repo = sl.rung_repo(tmp_path / "repo", lines=lines)
    with pytest.raises(lg.ConfigHashError, match="exactly one line"):
        lg.assert_release(repo, sl.rung(), git_state(repo))


def test_recorded_hash_is_parsed_from_the_message_line():
    digest = "ab" * 32
    message = f"text\n\nconfig/ladder_rung.yaml sha256 {digest}\nmore\n"
    assert lg.recorded_config_sha256(message, sl.rung()) == digest


@pytest.mark.parametrize(
    "relative",
    ["runs/models_v1", "runs/models_v1/inner", "runs"],
)
def test_run_folder_may_not_overlap_the_models_run(tmp_path, relative):
    models_run = tmp_path / "runs" / "models_v1"
    with pytest.raises(lg.RunDirError):
        lg.assert_run_dir_allowed(tmp_path / relative, models_run, sl.rung())


def test_run_id_of_the_source_run_is_refused_anywhere(tmp_path):
    with pytest.raises(lg.RunDirError, match="models_v1"):
        lg.assert_run_dir_allowed(tmp_path / "elsewhere" / "models_v1", None, sl.rung())


def test_sibling_run_folder_is_allowed(tmp_path):
    lg.assert_run_dir_allowed(
        tmp_path / "runs" / "ladder_rung_v1", tmp_path / "runs" / "models_v1", sl.rung()
    )


def test_a_dummy_run_into_the_models_run_is_refused_and_writes_nothing(small, tmp_path):
    before = sl.listing(small["models_run"])
    with pytest.raises(lg.RunDirError):
        lr.execute_rung_run(
            support.REPO_ROOT,
            small["config"],
            sl.sub_plan(small["units"]),
            support.dummy_job(),
            small["models_run"].parent,
            "models_v1",
            True,
            sl.WORKERS,
            support.settings(),
            small["models_run"],
            show_progress=False,
        )
    assert sl.listing(small["models_run"]) == before


def test_a_real_run_writes_only_to_the_configured_run_folder(tmp_path):
    repo = tmp_path / "repo"
    lg.assert_real_run_dir(repo, sl.runs_dir(repo), "ladder_rung_v1", sl.rung())
    with pytest.raises(lg.RunDirError):
        lg.assert_real_run_dir(repo, tmp_path / "other", "ladder_rung_v1", sl.rung())
    with pytest.raises(lg.RunDirError):
        lg.assert_real_run_dir(repo, sl.runs_dir(repo), "another_id", sl.rung())


def test_frozen_sources_pass_on_good_markers(small):
    sources = lg.frozen_bo_sources(
        small["models_run"], small["config"], small["units"], support.settings()
    )
    expected = lp.frozen_bo_id(small["config"], TARGET, LEARNER, SET)
    assert list(sources) == [expected]
    assert sources[expected]["hashes_verified"] is True


def frozen_dir(small):
    bo_id = lp.frozen_bo_id(small["config"], TARGET, LEARNER, SET)
    return engine.unit_directory(small["models_run"], support.settings(), bo_id)


def test_frozen_sources_refuse_a_missing_marker(small):
    (frozen_dir(small) / "_done.json").unlink()
    with pytest.raises(lg.FrozenBoError, match="no done marker"):
        lg.frozen_bo_sources(
            small["models_run"], small["config"], small["units"], support.settings()
        )


def test_frozen_sources_refuse_a_missing_unit(small):
    for path in frozen_dir(small).iterdir():
        path.unlink()
    frozen_dir(small).rmdir()
    with pytest.raises(lg.FrozenBoError):
        lg.frozen_bo_sources(
            small["models_run"], small["config"], small["units"], support.settings()
        )


def test_frozen_sources_refuse_a_changed_best_file(small):
    path = frozen_dir(small) / "best_hyperparameters.json"
    path.write_text(path.read_text() + " ", encoding="utf-8")
    with pytest.raises(lg.FrozenBoError, match="differs from its done-marker hash"):
        lg.frozen_bo_sources(
            small["models_run"], small["config"], small["units"], support.settings()
        )


def test_frozen_sources_refuse_an_unreadable_marker(small):
    (frozen_dir(small) / "_done.json").write_text("{", encoding="utf-8")
    with pytest.raises(lg.FrozenBoError, match="bad done marker"):
        lg.frozen_bo_sources(
            small["models_run"], small["config"], small["units"], support.settings()
        )


def test_frozen_sources_refuse_a_best_file_without_best_params(small):
    unit_dir = frozen_dir(small)
    bo_id = unit_dir.name
    files = {
        path.name: path.read_bytes() for path in unit_dir.iterdir() if path.name != "_done.json"
    }
    files["best_hyperparameters.json"] = json.dumps({"other": 1}).encode()
    sl.write_unit(unit_dir, bo_id, files)
    with pytest.raises(lg.FrozenBoError, match="best_params"):
        lg.frozen_bo_sources(
            small["models_run"], small["config"], small["units"], support.settings()
        )


def test_frozen_sources_refuse_wrong_rows_used(small):
    config = sl.fresh_rung()
    config["expected_test_rows"] = {TARGET: 1}
    with pytest.raises(lg.FrozenBoError, match="rows_used"):
        lg.frozen_bo_sources(small["models_run"], config, small["units"], support.settings())


def test_models_run_must_be_the_finished_source_run(tmp_path, small):
    assert lg.check_models_run(small["models_run"], small["config"], support.settings())
    other = sl.write_models_run(
        tmp_path / "unfinished", small["config"], small["units"], small["rows"], "stopped"
    )
    with pytest.raises(lg.ModelsRunError, match="not finished"):
        lg.check_models_run(other, small["config"], support.settings())


def test_headline_rows_refuse_a_wrong_total(small):
    config = sl.fresh_rung()
    config["expected_test_rows"] = {TARGET: 999}
    with pytest.raises(lg.HeadlineRowsError, match="config expects 999"):
        lg.headline_rows(small["models_run"], config, small["units"], support.settings())


def test_headline_rows_refuse_rows_that_differ_between_sets(small, tmp_path):
    units = sl.pick(LEARNER, TARGET, "Full", folds=2) + small["units"]
    rows = fake_rows(units)
    config = sl.synthetic_config(rows)
    models_run = sl.write_models_run(tmp_path / "two_sets", config, units, rows)
    changed = units[0]
    refit_id = lp.headline_refit_id(
        config, changed.target, changed.learner, changed.feature_set, changed.fold
    )
    refit_dir = engine.unit_directory(models_run, support.settings(), refit_id)
    sl.write_unit(refit_dir, refit_id, sl.headline_files({"train_rows": 1, "test_rows": 10}))
    with pytest.raises(lg.HeadlineRowsError, match="differ from other sets"):
        lg.headline_rows(models_run, config, units, support.settings())


def test_child_refuses_a_best_file_changed_after_the_start(small):
    sources = lg.frozen_bo_sources(
        small["models_run"], small["config"], small["units"], support.settings()
    )
    entry = next(iter(sources.values()))
    path = frozen_dir(small) / "best_hyperparameters.json"
    path.write_text(path.read_text() + " ", encoding="utf-8")
    with pytest.raises(lj.RungSourceError):
        lj.frozen_hyperparameters(entry, "best_params")


def test_job_refuses_rows_that_differ_from_the_headline_refit(small, model_sources):
    job = sl.synthetic_job(
        small["config"], small["units"], model_sources, small["models_run"], small["rows"]
    )
    unit = small["units"][0]
    data = md.load_unit_data(lj.data_unit(unit), model_sources, support.inputs())
    with pytest.raises(lj.RungRowsError, match="headline refit rows"):
        job.check_rows(unit, data)


def test_real_inputs_need_run_real(tmp_path):
    repo = tmp_path / "repo"
    reasons = lr.real_reasons(repo, sl.rung(), [repo / "data" / "x"])
    assert reasons
    with pytest.raises(lr.RealDataError, match="--run-real"):
        lr.assert_real_allowed(reasons, False)
    lr.assert_real_allowed(reasons, True)
