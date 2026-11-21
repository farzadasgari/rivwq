import os
import subprocess
import sys

from rivwq.validation import scoring_run
from tests import support_runner

SCRIPT = support_runner.REPO_ROOT / "pipeline" / "gate_b_scoring.py"


def cli(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=support_runner.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "PYTHONPATH": str(support_runner.REPO_ROOT / "src")},
    )


def test_help_prints_without_running(tmp_path):
    result = cli("--help")
    assert result.returncode == 0
    options = [
        "--run-dir",
        "--out-dir",
        "--splits-dir",
        "--config-dir",
        "--run-real",
        "--check-only",
    ]
    for option in options:
        assert option in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_cli_refuses_the_real_run_folder_without_run_real(tmp_path):
    real_run = scoring_run.CODE_ROOT / "data" / "interim" / "validation_runner" / "runs" / "none"
    out_dir = tmp_path / "scores"
    result = cli("--run-dir", str(real_run), "--out-dir", str(out_dir), "--splits-dir", "x")
    assert result.returncode == 2
    assert "--run-real" in result.stderr
    assert not out_dir.exists()


def test_cli_refuses_an_out_dir_inside_the_run_folder(tmp_path):
    run_dir = tmp_path / "run"
    out_dir = run_dir / "scores"
    result = cli("--run-dir", str(run_dir), "--out-dir", str(out_dir), "--splits-dir", "x")
    assert result.returncode == 2
    assert "inside the input folder" in result.stderr
    assert not out_dir.exists()


def test_cli_check_only_refuses_the_real_run_folder_without_run_real(tmp_path):
    real_run = scoring_run.CODE_ROOT / "data" / "interim" / "validation_runner" / "runs" / "none"
    out_dir = tmp_path / "scores"
    result = cli(
        "--check-only", "--run-dir", str(real_run), "--splits-dir", "x", "--out-dir", str(out_dir)
    )
    assert result.returncode == 2
    assert "--run-real" in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_cli_needs_out_dir_unless_check_only(tmp_path):
    result = cli("--run-dir", str(tmp_path / "run"), "--splits-dir", "x")
    assert result.returncode == 2
    assert "--out-dir is required unless --check-only" in result.stderr
