import copy as copying
import json

import pandas as pd
import pytest

from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import runner_guards as guards
from rivwq.validation import scoring_run
from rivwq.validation import sensitivity_scoring_guards as ssg
from rivwq.validation import sensitivity_scoring_run as ssr
from rivwq.validation.runner_jobs import json_bytes
from tests import support_runner as support
from tests import support_sensitivity_scoring as sss


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sss.shared_runs(tmp_path_factory, model_sources)


@pytest.fixture
def copy(runs, tmp_path):
    return sss.copied_runs(runs, tmp_path / "copy")


def refused(runs, tmp_path, error, match, **kwargs):
    out_dir = tmp_path / "out"
    with pytest.raises(error, match=match):
        sss.score(runs, out_dir, **kwargs)
    assert not out_dir.exists()


def edit_json(path, change):
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_bytes(json_bytes(payload))


def test_release_passes_on_a_clean_tagged_head(tmp_path):
    repo = sss.scoring_repo(tmp_path / "repo")
    release = lsg.assert_release(repo, sss.config())
    assert release["tag"] == "prereg-sensitivity-v1"
    assert release["head"] == release["tag_commit"]
    assert not release["dirty"]


def test_release_refuses_a_missing_tag(tmp_path):
    repo = sss.scoring_repo(tmp_path / "repo", tag=False)
    with pytest.raises(guards.MissingTagError):
        lsg.assert_release(repo, sss.config())


def test_release_refuses_a_lightweight_tag(tmp_path):
    repo = sss.scoring_repo(tmp_path / "repo", annotated=False)
    with pytest.raises(guards.FrozenFileError, match="not an annotated tag"):
        lsg.assert_release(repo, sss.config())


def test_release_refuses_a_dirty_tree(tmp_path):
    repo = sss.scoring_repo(tmp_path / "repo")
    (repo / "config" / "sensitivity_scoring.yaml").write_text("changed: true\n", encoding="utf-8")
    with pytest.raises(guards.GuardError):
        lsg.assert_release(repo, sss.config())


def test_release_refuses_a_head_after_the_tag(tmp_path):
    repo = sss.scoring_repo(tmp_path / "repo")
    (repo / "note.txt").write_text("later\n", encoding="utf-8")
    support.git(repo, "add", "note.txt")
    support.git(repo, "commit", "--quiet", "-m", "later commit")
    with pytest.raises(lg.HeadNotTaggedError):
        lsg.assert_release(repo, sss.config())


def test_release_refuses_a_config_hash_that_differs_from_the_tag_message(tmp_path):
    repo = sss.scoring_repo(tmp_path / "repo", recorded="0" * 64)
    with pytest.raises(lg.ConfigHashError):
        lsg.assert_release(repo, sss.config())


def test_a_real_run_in_a_repo_without_the_tag_is_refused(runs, tmp_path):
    repo = sss.scoring_repo(tmp_path / "repo", tag=False)
    refused(
        runs,
        tmp_path,
        guards.MissingTagError,
        "prereg-sensitivity-v1",
        repo_root=repo,
        run_real=True,
    )


def test_missing_labels_csv_is_refused(copy, tmp_path):
    copy.labels.unlink()
    refused(copy, tmp_path, lsg.LabelsError, "does not exist")


def test_changed_labels_csv_is_refused(copy, tmp_path):
    copy.labels.write_bytes(b"target,label\nchanged\n")
    refused(copy, tmp_path, lsg.LabelsError, "differs from the config")


@pytest.mark.parametrize("value", [None, "abc", "Z" * 64])
def test_a_malformed_labels_hash_is_refused(copy, tmp_path, value):
    copy.config["inputs"]["headline_scoring"]["labels_sha256"] = value
    refused(copy, tmp_path, lsg.LabelsError, "no valid labels sha256")


def test_the_config_holds_the_given_labels_hash():
    recorded = sss.config()["inputs"]["headline_scoring"]["labels_sha256"]
    assert recorded == "a68dd5f02bd34a0a3f14763d98c4ec78cdea3a843b3c097bac7fa9e59edad486"


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("status", "running", "status"),
        ("units_done", 4113, "units_done"),
        ("units_failed", 1, "units_failed"),
        ("units_total", 4115, "units_total"),
    ],
)
def test_an_unfinished_models_run_is_refused(copy, tmp_path, field, value, match):
    edit_json(copy.models_run_dir / "progress.json", lambda payload: payload.update({field: value}))
    refused(copy, tmp_path, lsg.RunStatusError, match)


def test_a_manifest_status_or_plan_hash_change_is_refused(copy, tmp_path):
    edit_json(copy.models_run_dir / "run_manifest.json", lambda p: p.update(plan_hash="0" * 64))
    refused(copy, tmp_path, lsg.RunStatusError, "plan hash")


def test_failure_lines_are_refused(copy, tmp_path):
    (copy.models_run_dir / "failures.jsonl").write_text('{"unit": "x"}\n', encoding="utf-8")
    refused(copy, tmp_path, lsg.RunStatusError, "failure lines")


def test_a_models_run_total_other_than_4114_is_refused(copy, tmp_path):
    copy.config["inputs"]["models_run"]["units_total"] = 4000
    refused(copy, tmp_path, ssg.ModelsRunError, "4114 units, not 4000")


def test_a_config_file_hashed_by_the_run_manifest_that_changed_is_refused(copy, tmp_path):
    edit_json(
        copy.models_run_dir / "run_manifest.json",
        lambda p: p["config_sha256"].update({"config/models.yaml": "0" * 64}),
    )
    refused(copy, tmp_path, scoring_run.ConfigMismatchError, "config/models.yaml")


@pytest.mark.parametrize("group", ssg.GROUPS)
def test_a_changed_byte_of_any_needed_unit_is_refused(copy, tmp_path, group):
    unit = sss.groups()[group][0]
    name = "best_hyperparameters.json" if group == ssg.FROZEN_BO else "predictions.parquet"
    sss.flip_last_byte(sss.unit_file(copy.models_run_dir, unit.unit_id, name))
    refused(copy, tmp_path, scoring_run.UnitVerificationError, "done-marker check")


def test_a_missing_done_marker_is_refused(copy, tmp_path):
    unit = sss.groups()[ssg.SENSITIVITY][100]
    sss.unit_file(copy.models_run_dir, unit.unit_id, "_done.json").unlink()
    refused(copy, tmp_path, scoring_run.UnitVerificationError, "done-marker check")


def test_unit_counts_that_differ_from_the_config_are_refused(copy, tmp_path):
    copy.config["scenarios"]["ablations"]["units"]["turbidity"]["random_forest"] = 77
    refused(copy, tmp_path, ssg.UnitCountError, "ablations")


def test_rows_that_do_not_add_up_are_refused(copy, tmp_path):
    unit = sss.groups()[ssg.SENSITIVITY][5]
    path = sss.unit_file(copy.models_run_dir, unit.unit_id, "summary.json")
    edit_json(path, lambda p: p.update(test_rows=p["test_rows"] + 1))
    sss.rewrite_marker(copy.models_run_dir, unit.unit_id)
    refused(copy, tmp_path, ssg.RowCountError, "row count problems")


def test_a_prediction_file_missing_a_row_is_refused(copy, tmp_path):
    unit = next(unit for unit in sss.groups()[ssg.HEADLINE_REFIT] if unit.target == "turbidity")
    path = sss.unit_file(copy.models_run_dir, unit.unit_id, "predictions.parquet")
    frame = pd.read_parquet(path)
    frame[frame["row_index"] != frame["row_index"].iloc[0]].to_parquet(path, index=False)
    sss.rewrite_marker(copy.models_run_dir, unit.unit_id)
    refused(copy, tmp_path, ssr.ssi.SensitivityInputError, "missing_keys")


@pytest.mark.parametrize("name", ["models_run_dir", "headline", "ladder"])
def test_an_out_dir_overlapping_an_input_folder_is_refused(runs, name):
    repo = support.REPO_ROOT
    folders = {
        "models_run_dir": runs.models_run_dir / "out",
        "headline": repo / runs.config["inputs"]["headline_scoring"]["dir"] / "out",
        "ladder": repo / runs.config["inputs"]["ladder_scoring"]["dir"] / "sensitivity_v1",
    }
    with pytest.raises(ssr.OutDirError, match="overlaps"):
        sss.score(runs, folders[name])
    assert not folders[name].exists()


def test_an_out_dir_that_holds_outputs_is_refused(runs, tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "comparisons.csv").write_text("x\n", encoding="utf-8")
    with pytest.raises(ssr.OutDirError, match="already holds"):
        sss.score(runs, out_dir)


def test_real_folders_need_run_real():
    reasons = ssr.real_reasons(
        support.REPO_ROOT,
        sss.config(),
        [support.REPO_ROOT / sss.config()["inputs"]["models_run"]["dir"]],
    )
    assert reasons
    with pytest.raises(ssr.RealDataError, match="--run-real"):
        ssr.assert_real_allowed(reasons, run_real=False)


def test_a_real_run_uses_only_the_configured_folders(runs, tmp_path):
    config = sss.config()
    paths = ssr.Paths(runs.models_run_dir, runs.sources.splits_dir, tmp_path / "out")
    with pytest.raises(ssr.OutDirError, match="models run"):
        ssr.assert_configured_folders(support.REPO_ROOT, config, paths)
    right = ssr.Paths(
        support.REPO_ROOT / config["inputs"]["models_run"]["dir"],
        None,
        tmp_path / "out",
    )
    with pytest.raises(ssr.OutDirError, match="out dir"):
        ssr.assert_configured_folders(support.REPO_ROOT, config, right)
    good = ssr.Paths(right.models_run_dir, None, support.REPO_ROOT / config["out_dir"])
    ssr.assert_configured_folders(support.REPO_ROOT, config, good)


def test_frozen_hyperparameter_groups_that_differ_from_the_config_are_refused(copy, tmp_path):
    config = copying.deepcopy(copy.config)
    config["scenarios"]["with_stations_09180500"]["frozen_hyperparameter_groups"] = ["kansas"]
    changed = sss.SyntheticRuns(copy.root, copy.models_run_dir, copy.labels, config, copy.sources)
    refused(changed, tmp_path, ssr.FoldCountError, "frozen hyperparameter groups")


def test_a_changed_frozen_setting_is_refused(copy, tmp_path):
    copy.config["regimes"]["threshold_fnu"] = 150
    refused(copy, tmp_path, ssr.ss.SensitivityConfigError, "regime threshold")
