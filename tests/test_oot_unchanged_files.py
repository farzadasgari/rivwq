import re
import subprocess

import pytest
import yaml

from tests import support_runner as support

LAST_TAG = "prereg-sensitivity-v1"
MAKEFILE = "Makefile"
TARGET = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*):(?!=)", re.MULTILINE)
TAG_RANGES = [
    ("prereg-models-v1", "prereg-runner-v1"),
    ("prereg-runner-v1", "prereg-scoring-v1"),
    ("prereg-scoring-v1", "prereg-rung-v1"),
    ("prereg-rung-v1", "prereg-ladder-v1"),
    ("prereg-ladder-v1", "prereg-sensitivity-v1"),
]
SINGLE_FILE_TAGS = {
    "prereg-validation-v1": "config/validation.yaml",
    "prereg-validation-amend-v2": "config/validation_amendments.yaml",
    "prereg-models-v1": "config/models.yaml",
}
RELEASE_CONFIGS = {
    "prereg-scoring-v1": "config/scoring.yaml",
    "prereg-ladder-v1": "config/ladder_scoring.yaml",
    "prereg-sensitivity-v1": "config/sensitivity_scoring.yaml",
}
GUARDED_FILES = [
    "src/rivwq/validation/runner_guards.py",
    "src/rivwq/validation/features.py",
    "config/validation_runner.yaml",
    "src/rivwq/validation/covariates_overpass.py",
    "src/rivwq/validation/out_of_time.py",
    "src/rivwq/validation/inference.py",
    "src/rivwq/validation/metrics.py",
    "src/rivwq/validation/label.py",
]
CC14A_UNCHANGED = [
    "config/rating_baseline.yaml",
    "src/rivwq/validation/rating_baseline.py",
    "src/rivwq/validation/rating_baseline_run.py",
    "pipeline/rating_baseline.py",
    "src/rivwq/validation/oot_allow_list.py",
    "src/rivwq/validation/oot_sealed_build.py",
]
NEW_TARGETS = [b"out-of-time:", b"out-of-time-scoring:"]


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=support.REPO_ROOT, capture_output=True, check=False)


def tag_exists(tag: str) -> bool:
    return git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}").returncode == 0


def needs_tags(*tags: str) -> None:
    missing = [tag for tag in tags if not tag_exists(tag)]
    if missing:
        pytest.skip(f"tags not present: {missing}")


def shown_bytes(ref: str, path: str) -> bytes:
    shown = git("show", f"{ref}:{path}")
    assert shown.returncode == 0, shown.stderr
    return shown.stdout


def current(path: str) -> bytes:
    return (support.REPO_ROOT / path).read_bytes()


@pytest.mark.parametrize(("start", "end"), TAG_RANGES)
def test_files_released_in_each_tag_range_are_unchanged(start, end):
    needs_tags(start, end)
    names = git("diff", "--name-only", start, end).stdout.decode().split()
    names = [name for name in names if name != MAKEFILE]
    assert names
    assert [name for name in names if current(name) != shown_bytes(end, name)] == []


@pytest.mark.parametrize(("tag", "path"), sorted(SINGLE_FILE_TAGS.items()))
def test_single_file_tags_are_unchanged(tag, path):
    needs_tags(tag)
    assert current(path) == shown_bytes(tag, path)


@pytest.mark.parametrize(("tag", "path"), sorted(RELEASE_CONFIGS.items()))
def test_release_list_files_of_each_tag_are_unchanged(tag, path):
    needs_tags(tag)
    names = yaml.safe_load(shown_bytes(tag, path))["release"]["files"]
    assert names
    assert [name for name in names if current(name) != shown_bytes(tag, name)] == []


@pytest.mark.parametrize("path", GUARDED_FILES)
def test_guarded_files_equal_the_last_tag(path):
    needs_tags(LAST_TAG)
    assert current(path) == shown_bytes(LAST_TAG, path)


@pytest.mark.parametrize("path", CC14A_UNCHANGED)
def test_cc14a_files_outside_the_listed_changes_equal_their_commit(path):
    shown = git("log", "-1", "--format=%H", "--", path).stdout.decode().strip()
    if not shown:
        pytest.skip(f"{path} has no commit in this checkout")
    assert current(path) == shown_bytes(shown, path)


def test_makefile_only_appends_the_two_out_of_time_targets():
    needs_tags(LAST_TAG)
    tagged = shown_bytes(LAST_TAG, MAKEFILE)
    now = current(MAKEFILE)
    assert now.startswith(tagged)
    added = now[len(tagged) :]
    for target in NEW_TARGETS:
        assert target in added


def dry_run(makefile, target: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["make", "--no-print-directory", "-n", "-f", str(makefile), target],
        cwd=support.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_existing_make_targets_print_the_same_commands(tmp_path):
    needs_tags(LAST_TAG)
    tagged = tmp_path / "Makefile.tagged"
    tagged.write_bytes(shown_bytes(LAST_TAG, MAKEFILE))
    targets = sorted(set(TARGET.findall(tagged.read_text(encoding="utf-8"))))
    assert "sensitivity-scoring" in targets
    for target in targets:
        before = dry_run(tagged, target)
        after = dry_run(support.REPO_ROOT / MAKEFILE, target)
        assert (after.returncode, after.stdout) == (before.returncode, before.stdout), target
