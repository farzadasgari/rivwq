import json
import shutil

import pytest

from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import ladder_scoring as ls
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import ladder_scoring_inputs as lsi
from rivwq.validation import ladder_scoring_run as lsr
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import scoring_run
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from tests import support_ladder_rung as rs
from tests import support_ladder_scoring as sls
from tests import support_runner as support


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sls.shared_runs(tmp_path_factory, model_sources)


@pytest.fixture
def copy(runs, tmp_path):
    return sls.copied_runs(runs, tmp_path / "copy")


def release(repo):
    return lsg.assert_release(repo, sls.config())


def test_release_passes_on_a_clean_tagged_head_with_the_recorded_hash(tmp_path):
    record = release(sls.scoring_repo(tmp_path / "repo"))
    assert record["head"] == record["tag_commit"]
    assert record["config_sha256"] == record["recorded_sha256"]
    assert record["tag"] == "prereg-ladder-v1"


def test_release_refuses_a_missing_tag(tmp_path):
    with pytest.raises(guards.MissingTagError, match="prereg-ladder-v1"):
        release(sls.scoring_repo(tmp_path / "repo", tag=False))


def test_release_refuses_a_lightweight_tag(tmp_path):
    with pytest.raises(guards.FrozenFileError, match="not an annotated tag"):
        release(sls.scoring_repo(tmp_path / "repo", annotated=False))


def test_release_refuses_a_dirty_repository(tmp_path):
    repo = sls.scoring_repo(tmp_path / "repo")
    (repo / ls.CONFIG_NAME).write_text("changed: true\n", encoding="utf-8")
    with pytest.raises(guards.DirtyRepoError):
        release(repo)


def test_release_refuses_a_head_that_is_not_the_tagged_commit(tmp_path):
    repo = sls.scoring_repo(tmp_path / "repo")
    (repo / "later.txt").write_text("later\n", encoding="utf-8")
    support.git(repo, "add", "later.txt")
    support.git(repo, "commit", "--quiet", "-m", "later")
    with pytest.raises(lsg.lg.HeadNotTaggedError):
        release(repo)


def test_release_refuses_a_config_hash_that_differs_from_the_tag_message(tmp_path):
    repo = sls.scoring_repo(tmp_path / "repo", recorded="0" * 64)
    with pytest.raises(lsg.lg.ConfigHashError, match="differs"):
        release(repo)


def labels_config(tmp_path, recorded):
    config = sls.fresh_config()
    config["inputs"]["headline_scoring"]["dir"] = str(tmp_path)
    config["inputs"]["headline_scoring"]["labels_sha256"] = recorded
    return config


def test_labels_check_passes_on_the_recorded_hash(tmp_path):
    (tmp_path / "labels.csv").write_bytes(b"x\n")
    record = lsg.check_labels(support.REPO_ROOT, labels_config(tmp_path, sha256_bytes(b"x\n")))
    assert record["sha256"] == sha256_bytes(b"x\n")


def test_labels_check_refuses_a_missing_labels_file(tmp_path):
    with pytest.raises(lsg.LabelsError, match="does not exist"):
        lsg.check_labels(support.REPO_ROOT, labels_config(tmp_path, "a" * 64))


def test_labels_check_refuses_a_changed_labels_file(tmp_path):
    (tmp_path / "labels.csv").write_bytes(b"changed\n")
    with pytest.raises(lsg.LabelsError, match="differs"):
        lsg.check_labels(support.REPO_ROOT, labels_config(tmp_path, sha256_bytes(b"x\n")))


@pytest.mark.parametrize("recorded", [None, "", "abc"])
def test_labels_check_refuses_a_config_without_a_valid_hash(tmp_path, recorded):
    (tmp_path / "labels.csv").write_bytes(b"x\n")
    with pytest.raises(lsg.LabelsError, match="no valid labels sha256"):
        lsg.check_labels(support.REPO_ROOT, labels_config(tmp_path, recorded))


def test_config_records_the_labels_hash_given_by_farzad():
    recorded = sls.config()["inputs"]["headline_scoring"]["labels_sha256"]
    assert recorded == "a68dd5f02bd34a0a3f14763d98c4ec78cdea3a843b3c097bac7fa9e59edad486"


def rung_status_dir(tmp_path, **changes):
    run_dir = tmp_path / "rung"
    run_dir.mkdir()
    units = sls.groups()[lsg.RUNG]
    sls.status_files(run_dir, units, "ladder_rung_v1", {}, sls.rung_commit())
    files = sls.runner()["files"]
    for name, update in changes.items():
        path = run_dir / files[name]
        payload = json.loads(path.read_text(encoding="utf-8"))
        update(payload)
        path.write_bytes(json_bytes(payload))
    return run_dir, units


def rung_check(run_dir, units):
    return lsg.check_rung_run(run_dir, units, sls.runner(), sls.config(), support.REPO_ROOT)


def test_rung_run_check_passes_on_a_finished_clean_run_at_the_rung_tag(tmp_path):
    record = rung_check(*rung_status_dir(tmp_path))
    assert record["units"] == 288
    assert record["tag_commit"] == sls.rung_commit()


@pytest.mark.parametrize(
    ("name", "update", "message"),
    [
        ("progress", lambda p: p.update(status="running"), "status"),
        ("progress", lambda p: p.update(units_done=287), "units_done"),
        ("progress", lambda p: p.update(units_failed=1), "units_failed"),
        ("progress", lambda p: p.update(units_total=289), "units_total"),
        ("manifest", lambda p: p.update(plan_hash="0" * 64), "plan hash"),
        ("manifest", lambda p: p.update(status="interrupted"), "manifest status"),
        ("manifest", lambda p: p.update(run_id="other"), "run id"),
        ("manifest", lambda p: p["sessions"][0]["git"].update(dirty=True), "dirty"),
        ("manifest", lambda p: p["sessions"][0]["git"].update(head="0" * 40), "HEAD"),
        ("manifest", lambda p: p.update(sessions=[]), "no session"),
    ],
)
def test_rung_run_check_refuses(tmp_path, name, update, message):
    with pytest.raises(lsg.RunStatusError, match=message):
        rung_check(*rung_status_dir(tmp_path, **{name: update}))


def test_rung_run_check_refuses_a_plan_with_a_missing_unit(tmp_path):
    run_dir, units = rung_status_dir(tmp_path)
    plan = run_dir / sls.runner()["files"]["plan"]
    lines = plan.read_text(encoding="utf-8").splitlines()
    plan.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(lsg.RunStatusError, match="plan.csv"):
        rung_check(run_dir, units)


def test_rung_plan_hash_in_the_config_is_the_registered_rung_plan_hash():
    units = lp.build_rung_plan(rs.rung(), sls.inputs()).units
    recorded = sls.config()["inputs"]["rung_run"]["plan_hash"]
    assert recorded == "f4f7204eb1486130b2c44a0fbd7a8e0d3ceabe06038c348d965c8640323c2737"
    assert lsg.rp.plan_hash(units) == recorded


def test_models_run_check_refuses_an_unfinished_run(copy):
    path = copy.models_run_dir / sls.runner()["files"]["progress"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["status"] = "stopped"
    path.write_bytes(json_bytes(payload))
    with pytest.raises(lsg.RunStatusError, match="status"):
        lsg.check_models_run(copy.models_run_dir, sls.models_units(), sls.runner(), copy.config)


def score_refused(copy, tmp_path, error, match, **kwargs):
    out_dir = tmp_path / "out"
    with pytest.raises(error, match=match):
        sls.score(copy, out_dir, **kwargs)
    assert not out_dir.exists()


def test_scoring_refuses_a_rung_run_that_is_not_finished(copy, tmp_path):
    path = copy.rung_run_dir / sls.runner()["files"]["progress"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["units_done"] = 287
    path.write_bytes(json_bytes(payload))
    score_refused(copy, tmp_path, lsg.RunStatusError, "units_done")


def test_scoring_refuses_a_rung_manifest_recording_a_dirty_tree(copy, tmp_path):
    path = copy.rung_run_dir / sls.runner()["files"]["manifest"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["sessions"][0]["git"]["dirty"] = True
    path.write_bytes(json_bytes(payload))
    score_refused(copy, tmp_path, lsg.RunStatusError, "dirty")


def test_scoring_refuses_a_missing_labels_file(copy, tmp_path):
    copy.labels.unlink()
    score_refused(copy, tmp_path, lsg.LabelsError, "does not exist")


def test_scoring_refuses_a_changed_labels_file(copy, tmp_path):
    copy.labels.write_bytes(b"changed\n")
    score_refused(copy, tmp_path, lsg.LabelsError, "differs")


@pytest.mark.parametrize("group", [lsg.LADDER, lsg.RUNG, lsg.FROZEN_BO, lsg.HEADLINE_REFIT])
def test_scoring_refuses_a_changed_file_of_a_needed_unit(copy, tmp_path, group):
    unit = sls.groups()[group][0]
    run_dir = copy.rung_run_dir if group == lsg.RUNG else copy.models_run_dir
    unit_dir = engine.unit_directory(run_dir, sls.runner(), unit.unit_id)
    name = sorted(json.loads((unit_dir / "_done.json").read_text())["files"])[0]
    sls.flip_last_byte(unit_dir / name)
    score_refused(copy, tmp_path, scoring_run.UnitVerificationError, "done-marker")


def test_scoring_refuses_a_missing_done_marker(copy, tmp_path):
    unit = sls.groups()[lsg.LADDER][5]
    (engine.unit_directory(copy.models_run_dir, sls.runner(), unit.unit_id) / "_done.json").unlink()
    score_refused(copy, tmp_path, scoring_run.UnitVerificationError, "done-marker")


def test_scoring_refuses_a_changed_config_recorded_by_a_run_manifest(copy, tmp_path):
    path = copy.rung_run_dir / sls.runner()["files"]["manifest"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config_sha256"][lp.CONFIG_NAME] = "0" * 64
    path.write_bytes(json_bytes(payload))
    score_refused(copy, tmp_path, scoring_run.ConfigMismatchError, "ladder_rung")


def test_scoring_refuses_unit_counts_that_differ_from_the_config(copy, tmp_path):
    copy.config["expected_units"]["ladder"]["total"] = 767
    score_refused(copy, tmp_path, lsg.UnitCountError, "ladder")


def test_scoring_refuses_a_ladder_split_whose_rows_do_not_add_up(copy, tmp_path):
    unit = sls.groups()[lsg.LADDER][0]
    path = sls.unit_file(copy.models_run_dir, unit.unit_id, "summary.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["test_rows"] += 1
    path.write_bytes(json_bytes(payload))
    sls.rewrite_marker(copy.models_run_dir, unit.unit_id)
    score_refused(copy, tmp_path, lsg.RowCountError, "row count")


def test_scoring_refuses_a_prediction_file_that_misses_a_row(copy, tmp_path):
    unit = sls.groups()[lsg.LADDER][3]
    path = sls.unit_file(copy.models_run_dir, unit.unit_id, "predictions.parquet")
    frame = sls.pd.read_parquet(path)
    first = frame[sls.md.sp.ROW_INDEX].iloc[0]
    path.write_bytes(sls.rm.parquet_bytes(frame[frame[sls.md.sp.ROW_INDEX] != first]))
    sls.rewrite_marker(copy.models_run_dir, unit.unit_id)
    score_refused(copy, tmp_path, lsi.LadderInputError, "missing_keys")


def test_out_dir_inside_or_around_a_run_folder_or_the_headline_scoring_folder_is_refused(copy):
    for out_dir in (
        copy.models_run_dir / "scores",
        copy.rung_run_dir / "scores",
        copy.labels.parent / "ladder",
        copy.root,
    ):
        with pytest.raises(lsr.OutDirError, match="overlaps"):
            sls.score(copy, out_dir)


def test_out_dir_with_earlier_outputs_is_refused(copy, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "inflation.csv").write_text("old\n", encoding="utf-8")
    with pytest.raises(lsr.OutDirError, match="already holds"):
        sls.score(copy, out_dir)


def test_real_folders_need_run_real(tmp_path):
    data_dir = support.REPO_ROOT / "data" / "interim" / "validation_runner" / "runs" / "models_v1"
    reasons = lsr.real_reasons(support.REPO_ROOT, sls.config(), [data_dir])
    assert reasons
    with pytest.raises(lsr.RealDataError, match="--run-real"):
        lsr.assert_real_allowed(reasons, run_real=False)
    lsr.assert_real_allowed(reasons, run_real=True)


def test_real_run_must_use_the_configured_folders(tmp_path):
    paths = lsr.Paths(tmp_path / "models_v1", tmp_path / "ladder_rung_v1", None, tmp_path / "out")
    with pytest.raises(lsr.OutDirError, match="models run"):
        lsr.assert_configured_folders(support.REPO_ROOT, sls.config(), paths)


def repo_with_runs(tmp_path, copy, **repo_options):
    repo = sls.scoring_repo(tmp_path / "repo", **repo_options)
    config = json.loads(json.dumps(copy.config))
    models = repo / config["inputs"]["models_run"]["dir"]
    rung = repo / config["inputs"]["rung_run"]["dir"]
    models.parent.mkdir(parents=True)
    shutil.move(copy.models_run_dir, models)
    shutil.move(copy.rung_run_dir, rung)
    manifest = rung / sls.runner()["files"]["manifest"]
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["sessions"][0]["git"]["head"] = sls.rung_commit(repo)
    manifest.write_bytes(json_bytes(payload))
    runs = sls.SyntheticRuns(copy.root, models, rung, copy.labels, config, copy.sources)
    return repo, runs, repo / config["out_dir"]


def test_real_run_in_a_repo_without_the_tag_is_refused_before_any_write(copy, tmp_path):
    repo, runs, out_dir = repo_with_runs(tmp_path, copy, tag=False)
    with pytest.raises(guards.MissingTagError):
        sls.score(runs, out_dir, repo_root=repo, run_real=True)
    assert not out_dir.exists()


def test_real_run_without_run_real_is_refused(copy, tmp_path):
    repo, runs, out_dir = repo_with_runs(tmp_path, copy)
    with pytest.raises(lsr.RealDataError, match="--run-real"):
        sls.score(runs, out_dir, repo_root=repo)
    assert not out_dir.exists()


def test_real_run_on_the_tagged_clean_commit_scores_and_records_the_release(copy, tmp_path):
    repo, runs, out_dir = repo_with_runs(tmp_path, copy)
    result = sls.score(runs, out_dir, repo_root=repo, run_real=True)
    record = result["provenance"]
    assert record["release_check"]["tag"] == "prereg-ladder-v1"
    assert record["release_check"]["head"] == record["git"]["head"]
    assert record["git"]["dirty"] is False
    assert record["rung_run"]["tag_commit"] == sls.rung_commit(repo)
    assert (
        record["labels_check"]["sha256"]
        == runs.config["inputs"]["headline_scoring"]["labels_sha256"]
    )
    assert (out_dir / "provenance.json").exists()
