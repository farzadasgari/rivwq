import subprocess
import sys

import pandas as pd

from tests import support_ladder_scoring as sls
from tests import support_runner as support

REAL_RUNS = support.REPO_ROOT / "data" / "interim" / "validation_runner" / "runs"


def test_help_lists_the_options_and_imports_nothing_from_the_package():
    shown = subprocess.run(
        [sys.executable, "-X", "importtime", str(sls.ENTRY), "--help"],
        cwd=support.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert shown.returncode == 0
    for option in ("--plan", "--check-only", "--run", "--out-dir", "--run-real"):
        assert option in shown.stdout
    assert "rivwq" not in shown.stderr


def test_plan_lists_the_units_and_writes_the_plan_file(tmp_path):
    shown = sls.cli("--plan", "--out-dir", str(tmp_path))
    assert shown.returncode == 0, shown.stderr
    assert "ladder: 768 units (dissolved_oxygen 384, turbidity 384)" in shown.stdout
    assert "rung: 288 units (dissolved_oxygen 132, turbidity 156)" in shown.stdout
    assert "frozen_bo: 36 units" in shown.stdout
    plan = pd.read_csv(tmp_path / "ladder_scoring_plan.csv")
    assert len(plan) == 288 + 48 + 768 + 36 + 288
    assert [path.name for path in tmp_path.iterdir()] == ["ladder_scoring_plan.csv"]


def test_plan_needs_an_out_dir():
    shown = sls.cli("--plan")
    assert shown.returncode == 2
    assert "--plan needs --out-dir" in shown.stderr


def test_run_needs_every_folder(tmp_path):
    shown = sls.cli("--run", "--out-dir", str(tmp_path / "out"))
    assert shown.returncode == 2
    assert "--run needs --models-run-dir" in shown.stderr


def test_check_only_on_real_folders_without_run_real_is_refused():
    shown = sls.cli(
        "--check-only",
        "--models-run-dir",
        str(REAL_RUNS / "models_v1"),
        "--rung-run-dir",
        str(REAL_RUNS / "ladder_rung_v1"),
    )
    assert shown.returncode == 2
    assert "real inputs need --run-real" in shown.stderr
    assert "OK" not in shown.stdout


def test_run_into_a_run_folder_is_refused_before_anything_is_created(tmp_path):
    models = tmp_path / "models_v1"
    out_dir = models / "scores"
    shown = sls.cli(
        "--run",
        "--out-dir",
        str(out_dir),
        "--models-run-dir",
        str(models),
        "--rung-run-dir",
        str(tmp_path / "ladder_rung_v1"),
        "--splits-dir",
        str(tmp_path / "splits"),
    )
    assert shown.returncode == 2
    assert "overlaps" in shown.stderr
    assert not models.exists()


def test_run_on_real_folders_without_run_real_is_refused(tmp_path):
    shown = sls.cli(
        "--run",
        "--out-dir",
        str(tmp_path / "out"),
        "--models-run-dir",
        str(REAL_RUNS / "models_v1"),
        "--rung-run-dir",
        str(REAL_RUNS / "ladder_rung_v1"),
        "--splits-dir",
        str(tmp_path / "splits"),
    )
    assert shown.returncode == 2
    assert "real inputs need --run-real" in shown.stderr
    assert not (tmp_path / "out").exists()
