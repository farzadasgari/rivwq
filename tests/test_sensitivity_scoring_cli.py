import subprocess
import sys

import pandas as pd

from tests import support_runner as support
from tests import support_sensitivity_scoring as sss

REAL_MODELS = support.REPO_ROOT / "data" / "interim" / "validation_runner" / "runs" / "models_v1"


def test_help_lists_the_options_and_imports_nothing_from_the_package():
    shown = subprocess.run(
        [sys.executable, "-X", "importtime", str(sss.ENTRY), "--help"],
        cwd=support.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert shown.returncode == 0
    for option in ("--plan", "--check-only", "--run", "--out-dir", "--run-real", "--splits-dir"):
        assert option in shown.stdout
    assert "rivwq" not in shown.stderr


def test_plan_lists_the_units_and_writes_only_the_plan_file(tmp_path):
    shown = sss.cli("--plan", "--out-dir", str(tmp_path))
    assert shown.returncode == 0, shown.stderr
    assert "sensitivity: 2400 units (dissolved_oxygen 1180, turbidity 1220)" in shown.stdout
    assert "headline_refit: 288 units" in shown.stdout
    assert "frozen_bo: 12 units (dissolved_oxygen 12)" in shown.stdout
    assert "fchl_refit: 132 units" in shown.stdout
    assert "fchl_floor: 22 units" in shown.stdout
    assert "dn_flag_exclusion: 0 units" in shown.stdout
    plan = pd.read_csv(tmp_path / "sensitivity_scoring_plan.csv")
    assert len(plan) == 2400 + 288 + 12 + 132 + 22
    assert [path.name for path in tmp_path.iterdir()] == ["sensitivity_scoring_plan.csv"]


def test_plan_needs_an_out_dir():
    shown = sss.cli("--plan")
    assert shown.returncode == 2
    assert "--plan needs --out-dir" in shown.stderr


def test_run_needs_every_folder(tmp_path):
    shown = sss.cli("--run", "--out-dir", str(tmp_path / "out"))
    assert shown.returncode == 2
    assert "--run needs --models-run-dir" in shown.stderr
    shown = sss.cli("--check-only")
    assert shown.returncode == 2
    assert "--check-only needs --models-run-dir" in shown.stderr


def test_check_only_on_the_real_folder_without_run_real_is_refused():
    shown = sss.cli("--check-only", "--models-run-dir", str(REAL_MODELS))
    assert shown.returncode == 2
    assert "real inputs need --run-real" in shown.stderr
    assert "OK" not in shown.stdout


def test_run_on_the_real_folder_without_run_real_is_refused(tmp_path):
    shown = sss.cli(
        "--run",
        "--out-dir",
        str(tmp_path / "out"),
        "--models-run-dir",
        str(REAL_MODELS),
        "--splits-dir",
        str(tmp_path / "splits"),
    )
    assert shown.returncode == 2
    assert "real inputs need --run-real" in shown.stderr
    assert not (tmp_path / "out").exists()


def test_an_out_dir_inside_the_run_folder_is_refused_before_anything_is_created(tmp_path):
    run_dir = tmp_path / "models_v1"
    run_dir.mkdir()
    out_dir = run_dir / "scores"
    shown = sss.cli(
        "--run",
        "--out-dir",
        str(out_dir),
        "--models-run-dir",
        str(run_dir),
        "--splits-dir",
        str(tmp_path / "splits"),
    )
    assert shown.returncode == 2
    assert "overlaps" in shown.stderr
    assert not out_dir.exists()
