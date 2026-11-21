import importlib
import types

import pytest

from rivwq.matching import primary as primary_module
from rivwq.validation import runner_guards as guards
from rivwq.validation import scoring, scoring_run
from tests import support_runner

COMPUTING_MODULES = ["metrics", "inference", "label", "amendments", "gate_table_audit"]


def release_repo(path, tag=True):
    config = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)
    path.mkdir(parents=True)
    support_runner.git(path, "init", "--quiet")
    for name in config["release"]["files"]:
        target = path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((support_runner.REPO_ROOT / name).read_bytes())
    support_runner.git(path, "add", ".")
    support_runner.git(path, "commit", "--quiet", "-m", "add scoring")
    if tag:
        release = config["release"]["tag"]
        support_runner.git(path, "tag", "-a", release, "-m", release)
    return path, config


def test_release_check_passes_on_the_tagged_clean_files(tmp_path):
    repo, config = release_repo(tmp_path / "repo")
    checked = scoring_run.assert_release(repo, config)
    assert {entry["path"] for entry in checked} == set(config["release"]["files"])


def test_release_check_refuses_a_missing_tag(tmp_path):
    repo, config = release_repo(tmp_path / "repo", tag=False)
    with pytest.raises(guards.MissingTagError):
        scoring_run.assert_release(repo, config)


@pytest.mark.parametrize(
    "name",
    [
        "src/rivwq/validation/scoring.py",
        "pipeline/gate_b_scoring.py",
        "src/rivwq/validation/metrics.py",
        "src/rivwq/validation/inference.py",
        "src/rivwq/validation/label.py",
        "src/rivwq/validation/amendments.py",
        "src/rivwq/validation/gate_table_audit.py",
        "src/rivwq/matching/gate_a.py",
    ],
)
def test_release_check_refuses_a_changed_released_file(tmp_path, name):
    repo, config = release_repo(tmp_path / "repo")
    path = repo / name
    path.write_text(path.read_text() + "\n")
    with pytest.raises(guards.FrozenFileError, match=name):
        scoring_run.assert_release(repo, config)


def test_release_list_covers_the_scoring_files_and_the_modules_that_compute_numbers():
    config = scoring_run.load_scoring_config(scoring_run.CONFIG_DIR)
    computing = {f"src/rivwq/validation/{name}.py" for name in COMPUTING_MODULES}
    assert computing <= set(config["release"]["files"])
    imported = [value for value in vars(scoring).values() if isinstance(value, types.ModuleType)]
    for name in COMPUTING_MODULES:
        assert importlib.import_module(f"rivwq.validation.{name}") in imported


def test_release_check_refuses_a_dirty_repository(tmp_path):
    repo, config = release_repo(tmp_path / "repo")
    (repo / "extra.txt").write_text("x")
    assert primary_module.git_state(repo)["dirty"]
    with pytest.raises(guards.DirtyRepoError):
        scoring_run.assert_release(repo, config)
