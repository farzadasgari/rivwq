import subprocess
import sys

from tests import support_rating_baseline as srb

ENTRY = srb.REPO_ROOT / "pipeline" / "rating_baseline.py"
REFUSED = 2


def cli(*args: str, timeout: float = 300) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ENTRY), *args],
        cwd=srb.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )


def test_help_prints_usage_and_runs_nothing():
    result = cli("--help")
    assert result.returncode == 0
    assert "--plan" in result.stdout
    assert "--out-dir" in result.stdout
    assert "--run-real" in result.stdout
    assert "--mode" in result.stdout


def test_help_imports_nothing_from_the_package():
    result = subprocess.run(
        [sys.executable, "-X", "importtime", str(ENTRY), "--help"],
        cwd=srb.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "rivwq" not in result.stderr


def test_plan_prints_the_config_and_reads_no_data():
    result = cli("--plan")
    assert result.returncode == 0
    assert "turbidity: 21 stations in config/sites.yaml" in result.stdout
    assert "dissolved_oxygen: 19 stations" in result.stdout
    assert "fchl: 4 stations" in result.stdout
    assert "plan only: no data read" in result.stdout


def test_run_needs_an_out_dir():
    result = cli("--run")
    assert result.returncode == REFUSED
    assert "--run needs --out-dir" in result.stderr


def test_run_without_run_real_is_refused_and_writes_nothing(tmp_path):
    out = tmp_path / "out"
    result = cli("--run", "--out-dir", str(out))
    assert result.returncode == REFUSED
    assert "real inputs need --run-real" in result.stderr
    assert not out.exists()


def test_check_only_without_run_real_is_refused():
    result = cli("--check-only", "--mode", "rehearsal")
    assert result.returncode == REFUSED
    assert "real inputs need --run-real" in result.stderr
    assert result.stdout == ""


def test_real_run_with_another_out_dir_is_refused(tmp_path):
    out = tmp_path / "out"
    result = cli("--run", "--mode", "rehearsal", "--out-dir", str(out), "--run-real")
    assert result.returncode == REFUSED
    assert "rating_rehearsal_v1" in result.stderr
    assert not out.exists()


def test_unknown_mode_is_rejected_by_the_parser():
    result = cli("--plan", "--mode", "trial")
    assert result.returncode == REFUSED
    assert "invalid choice" in result.stderr


def make_dry_run(*args: str) -> str:
    result = subprocess.run(
        ["make", "--no-print-directory", "-n", "rating-baseline", *args],
        cwd=srb.REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_make_target_passes_the_options_through():
    text = make_dry_run("MODE=run", "RATING_MODE=rehearsal", "OUT_DIR=x", "RUN_REAL=1")
    assert "pipeline/rating_baseline.py --run --mode rehearsal --out-dir x" in text
    assert text.rstrip().endswith("--run-real")
    assert "--check-only" in make_dry_run("CHECK_ONLY=1")
    assert "--plan" in make_dry_run("MODE=plan")
