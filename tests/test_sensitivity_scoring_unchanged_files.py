import re
import subprocess

import pytest
import yaml

from tests import support_runner as support

TAG_RANGES = [
    ("prereg-models-v1", "prereg-runner-v1"),
    ("prereg-runner-v1", "prereg-scoring-v1"),
    ("prereg-scoring-v1", "prereg-rung-v1"),
    ("prereg-rung-v1", "prereg-ladder-v1"),
]
SINGLE_FILE_TAGS = {
    "prereg-validation-v1": "config/validation.yaml",
    "prereg-validation-amend-v2": "config/validation_amendments.yaml",
    "prereg-models-v1": "config/models.yaml",
}
MAKEFILE = "Makefile"
LAST_TAG = "prereg-ladder-v1"
TARGET = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*):(?!=)", re.MULTILINE)


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=support.REPO_ROOT, capture_output=True, check=False)


def tag_exists(tag: str) -> bool:
    return git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}").returncode == 0


def needs_tags(*tags: str) -> None:
    missing = [tag for tag in tags if not tag_exists(tag)]
    if missing:
        pytest.skip(f"tags not present: {missing}")


def tagged_bytes(tag: str, path: str) -> bytes:
    shown = git("show", f"{tag}:{path}")
    assert shown.returncode == 0, shown.stderr
    return shown.stdout


def released_files(start: str, end: str) -> list[str]:
    names = git("diff", "--name-only", start, end).stdout.decode().split()
    return [name for name in names if name != MAKEFILE]


@pytest.mark.parametrize(("start", "end"), TAG_RANGES)
def test_files_released_by_a_tag_are_unchanged(start, end):
    needs_tags(start, end)
    names = released_files(start, end)
    assert names
    changed = [
        name for name in names if (support.REPO_ROOT / name).read_bytes() != tagged_bytes(end, name)
    ]
    assert changed == []


@pytest.mark.parametrize(("tag", "path"), sorted(SINGLE_FILE_TAGS.items()))
def test_frozen_config_files_equal_their_tags(tag, path):
    needs_tags(tag)
    assert (support.REPO_ROOT / path).read_bytes() == tagged_bytes(tag, path)


def test_ladder_release_list_files_equal_the_ladder_tag():
    needs_tags(LAST_TAG)
    config = yaml.safe_load(tagged_bytes(LAST_TAG, "config/ladder_scoring.yaml"))
    for name in config["release"]["files"]:
        assert (support.REPO_ROOT / name).read_bytes() == tagged_bytes(LAST_TAG, name), name


def test_makefile_only_appends_the_sensitivity_target_after_the_last_tag():
    needs_tags(LAST_TAG)
    tagged = tagged_bytes(LAST_TAG, MAKEFILE)
    current = (support.REPO_ROOT / MAKEFILE).read_bytes()
    assert current.startswith(tagged)
    assert b"sensitivity-scoring:" in current[len(tagged) :]


def dry_run(makefile, target: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["make", "-n", "-f", str(makefile), target],
        cwd=support.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_existing_make_targets_print_the_same_commands(tmp_path):
    needs_tags(LAST_TAG)
    tagged = tmp_path / "Makefile.tagged"
    tagged.write_bytes(tagged_bytes(LAST_TAG, MAKEFILE))
    targets = sorted(set(TARGET.findall(tagged.read_text(encoding="utf-8"))))
    assert len(targets) > 40
    for target in targets:
        before = dry_run(tagged, target)
        after = dry_run(support.REPO_ROOT / MAKEFILE, target)
        assert (after.returncode, after.stdout) == (before.returncode, before.stdout), target
