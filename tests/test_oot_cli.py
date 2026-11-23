import os
import subprocess
import sys

import pytest

from tests import support_out_of_time as sot

REPO = sot.REPO_ROOT
SCORING = REPO / "pipeline" / "out_of_time_scoring.py"
ENTRIES = [sot.ENTRY, SCORING]


def run(*args: str, entry=sot.ENTRY) -> subprocess.CompletedProcess:
    return sot.cli(*args, entry=entry)


@pytest.mark.parametrize("entry", ENTRIES)
def test_help_runs_without_importing_the_package(entry):
    shown = subprocess.run(
        [sys.executable, "-X", "importtime", str(entry), "--help"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        check=False,
    )
    assert shown.returncode == 0
    assert "--out-dir" in shown.stdout
    assert "rivwq" not in shown.stderr


def test_help_describes_the_modes_and_the_failure_policy():
    shown = run("--help")
    text = " ".join(shown.stdout.split())
    for words in ("--check-only", "--rehearsal", "--resume", "--run-real", "prereg-oot-v1", "void"):
        assert words in text


def test_plan_prints_the_config_and_reads_no_data():
    shown = run("--plan")
    assert shown.returncode == 0
    assert "units: 42 (floor 6, refit_only 36), fits 186" in shown.stdout
    assert "allow-listed files: 85 (21 stations)" in shown.stdout
    assert shown.stdout.rstrip().endswith("plan only: no data read")


@pytest.mark.parametrize("mode", ["--check-only", "--run", "--rehearsal"])
def test_real_data_without_run_real_is_refused(mode):
    shown = run(mode)
    assert shown.returncode == 2
    assert "refused" in shown.stderr and "--run-real" in shown.stderr


def test_resume_needs_run():
    shown = run("--rehearsal", "--resume")
    assert shown.returncode == 2
    assert "--resume needs --run" in shown.stderr


@pytest.mark.parametrize("mode", ["--check-only", "--run"])
def test_scoring_real_data_without_run_real_is_refused(mode, tmp_path):
    shown = run(mode, "--out-dir", str(tmp_path / "out"), entry=SCORING)
    assert shown.returncode == 2
    assert "--run-real" in shown.stderr
    assert not (tmp_path / "out").exists()


def make_dry_run(*args: str) -> str:
    shown = subprocess.run(
        ["make", "--no-print-directory", "-n", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return shown.stdout.strip()


def test_make_targets_pass_the_options_through():
    line = make_dry_run("out-of-time", "MODE=run", "RUN_REAL=1", "WORKERS=2", "RESUME=1")
    assert line.endswith("pipeline/out_of_time.py --run  --resume --workers 2 --run-real")
    line = make_dry_run("out-of-time", "CHECK_ONLY=1", "RUN_REAL=1")
    assert "pipeline/out_of_time.py --check-only" in line
    line = make_dry_run("out-of-time-scoring", "MODE=run", "REHEARSAL=1", "RUN_REAL=1")
    assert line.endswith("pipeline/out_of_time_scoring.py --run --rehearsal   --run-real")
