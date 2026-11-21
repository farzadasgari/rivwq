import csv

from tests import support_ladder_rung as sl


def test_help_prints_without_running(tmp_path):
    result = sl.cli("--help")
    assert result.returncode == 0
    assert "--out-dir" in result.stdout and "--run-real" in result.stdout
    assert "frozen files match" not in result.stdout


def test_plan_writes_288_units_and_reads_no_data(tmp_path):
    result = sl.cli("--plan", "--out-dir", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "288 rung units" in result.stdout
    with open(tmp_path / "plan.csv", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 288


def test_plan_needs_out_dir():
    result = sl.cli("--plan")
    assert result.returncode == 2
    assert "--out-dir" in result.stderr


def test_run_needs_the_models_run_and_splits():
    result = sl.cli("--run", "--out-dir", "somewhere")
    assert result.returncode == 2
    assert "--models-run-dir" in result.stderr


def test_real_inputs_are_refused_without_run_real(tmp_path):
    result = sl.cli(
        "--check-only",
        "--models-run-dir",
        "data/interim/validation_runner/runs/models_v1",
        "--splits-dir",
        "data/interim/validation_splits/gee_20261109",
    )
    assert result.returncode == 2
    assert "--run-real" in result.stderr
