import re
import subprocess

import pytest
import yaml

from tests import support_runner as support

LAST_TAG = "prereg-sensitivity-v1"
MAKEFILE = "Makefile"
TARGET = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.-]*):(?!=)", re.MULTILINE)
RELEASE_CONFIGS = [
    "config/scoring.yaml",
    "config/ladder_scoring.yaml",
    "config/sensitivity_scoring.yaml",
]
GUARDED_FILES = [
    "src/rivwq/validation/runner_guards.py",
    "src/rivwq/validation/features.py",
    "config/validation_runner.yaml",
    "src/rivwq/validation/covariates_overpass.py",
]


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=support.REPO_ROOT, capture_output=True, check=False)


def needs_tag() -> None:
    if git("rev-parse", "--verify", "--quiet", f"refs/tags/{LAST_TAG}").returncode != 0:
        pytest.skip(f"tag {LAST_TAG} not present")


def tagged_bytes(path: str) -> bytes:
    shown = git("show", f"{LAST_TAG}:{path}")
    assert shown.returncode == 0, shown.stderr
    return shown.stdout


def release_files() -> list[str]:
    names = set(GUARDED_FILES)
    for config in RELEASE_CONFIGS:
        names |= set(yaml.safe_load(tagged_bytes(config))["release"]["files"])
    return sorted(names)


def test_release_list_and_guarded_files_equal_the_last_tag():
    needs_tag()
    names = release_files()
    assert len(names) > 30
    changed = [n for n in names if (support.REPO_ROOT / n).read_bytes() != tagged_bytes(n)]
    assert changed == []


def test_files_changed_since_the_ladder_tag_equal_the_last_tag():
    needs_tag()
    names = git("diff", "--name-only", "prereg-ladder-v1", LAST_TAG).stdout.decode().split()
    names = [name for name in names if name != MAKEFILE]
    assert names
    changed = [n for n in names if (support.REPO_ROOT / n).read_bytes() != tagged_bytes(n)]
    assert changed == []


def test_makefile_only_appends_the_rating_target():
    needs_tag()
    tagged = tagged_bytes(MAKEFILE)
    current = (support.REPO_ROOT / MAKEFILE).read_bytes()
    assert current.startswith(tagged)
    assert b"rating-baseline:" in current[len(tagged) :]


def dry_run(makefile, target: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["make", "-n", "-f", str(makefile), target],
        cwd=support.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_existing_make_targets_print_the_same_commands(tmp_path):
    needs_tag()
    tagged = tmp_path / "Makefile.tagged"
    tagged.write_bytes(tagged_bytes(MAKEFILE))
    targets = sorted(set(TARGET.findall(tagged.read_text(encoding="utf-8"))))
    assert "sensitivity-scoring" in targets
    for target in targets:
        before = dry_run(tagged, target)
        after = dry_run(support.REPO_ROOT / MAKEFILE, target)
        assert (after.returncode, after.stdout) == (before.returncode, before.stdout), target
