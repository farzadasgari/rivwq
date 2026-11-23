import subprocess

import pytest

from tests import support_runner as support

LAST_TAG = "prereg-sensitivity-v1"
MIRRORED_OR_CALLED = [
    "src/rivwq/validation/splits.py",
    "src/rivwq/validation/runner_model_data.py",
    "src/rivwq/validation/runner_guards.py",
    "src/rivwq/validation/runner_data.py",
    "src/rivwq/validation/features.py",
    "src/rivwq/validation/covariates_overpass.py",
    "src/rivwq/validation/gate_table_audit.py",
    "src/rivwq/validation/amendments.py",
    "src/rivwq/matching/readings.py",
    "src/rivwq/matching/windows.py",
    "src/rivwq/matching/table.py",
    "src/rivwq/matching/full_counts.py",
    "src/rivwq/usgs/qc_rules.py",
    "config/validation_runner.yaml",
    "config/validation.yaml",
    "config/validation_amendments.yaml",
    "config/covariates_overpass.yaml",
    "config/gate_table_audit.yaml",
    "config/matching.yaml",
    "config/overpass_unit.yaml",
    "config/gate_a.yaml",
    "config/qc.yaml",
    "config/sites.yaml",
]
EXISTING_GUARD_TESTS = [
    "tests/test_validation_runner_guards.py",
    "tests/test_covariates_overpass.py",
]


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=support.REPO_ROOT, capture_output=True, check=False)


def tagged_bytes(path: str) -> bytes:
    shown = git("show", f"{LAST_TAG}:{path}")
    assert shown.returncode == 0, shown.stderr
    return shown.stdout


@pytest.fixture(autouse=True)
def needs_tag():
    if git("rev-parse", "--verify", "--quiet", f"refs/tags/{LAST_TAG}").returncode != 0:
        pytest.skip(f"tag {LAST_TAG} not present")


@pytest.mark.parametrize("path", MIRRORED_OR_CALLED + EXISTING_GUARD_TESTS)
def test_mirrored_called_and_guard_files_equal_the_last_tag(path):
    assert (support.REPO_ROOT / path).read_bytes() == tagged_bytes(path)
