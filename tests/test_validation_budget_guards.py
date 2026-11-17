import json
import subprocess
import sys

import pandas as pd
import pytest

from rivwq.validation import budget, features, splits
from tests.support_budget import FakeExecutor, quick_config, quick_plan, write_split

BENCH_SCRIPT = budget.REPO_ROOT / "pipeline" / "validation_budget.py"
PRICE_SCRIPT = budget.REPO_ROOT / "pipeline" / "validation_budget_price.py"
EXPECTED_OUTPUTS = {
    budget.MEASUREMENTS_FILE,
    budget.PLAN_FILE,
    budget.PROGRESS_FILE,
    budget.PROVENANCE_FILE,
}


def run_script(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *map(str, args)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("script", [BENCH_SCRIPT, PRICE_SCRIPT])
def test_help_runs_nothing(script, tmp_path):
    out_dir = tmp_path / "out"
    result = run_script(script, "--help", "--out-dir", out_dir)
    assert result.returncode == 0
    assert "usage" in result.stdout
    assert "--out-dir" in result.stdout
    assert not out_dir.exists()


@pytest.mark.parametrize("mode_flags", [["--quick"], []])
def test_dry_run_prints_the_plan_and_writes_nothing(mode_flags, tmp_path):
    out_dir = tmp_path / "out"
    result = run_script(BENCH_SCRIPT, "--dry-run", *mode_flags, "--out-dir", out_dir)
    assert result.returncode == 0
    mode = "quick" if mode_flags else "full"
    for item in budget.build_plan(budget.load_config(), mode):
        assert item.measurement_id in result.stdout
    assert "rough estimate" in result.stdout
    assert not out_dir.exists()
    assert list(tmp_path.iterdir()) == []


def test_bench_requires_out_dir():
    result = run_script(BENCH_SCRIPT, "--dry-run")
    assert result.returncode != 0
    assert "--out-dir" in result.stderr


def test_price_requires_its_inputs(tmp_path):
    result = run_script(PRICE_SCRIPT, "--out-dir", tmp_path / "out")
    assert result.returncode != 0
    assert "--bench-dir" in result.stderr
    assert not (tmp_path / "out").exists()


def test_benchmark_writes_only_inside_the_out_dir(tmp_path):
    config = quick_config()
    out_dir = tmp_path / "nested" / "out"
    budget.run_benchmark(
        quick_plan(config), config, "quick", out_dir, FakeExecutor(), show_progress=False
    )
    assert {path.name for path in out_dir.iterdir()} == EXPECTED_OUTPUTS
    assert [path.name for path in tmp_path.iterdir()] == ["nested"]


def test_benchmark_opens_no_data_file(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the benchmark must not read a data file")

    monkeypatch.setattr(pd, "read_parquet", refuse)
    monkeypatch.setattr(pd, "read_csv", refuse)
    config = quick_config()
    result = budget.run_benchmark(
        quick_plan(config), config, "quick", tmp_path / "out", FakeExecutor(), show_progress=False
    )
    assert result["status"] == "finished"


def test_out_dir_inside_raw_data_is_refused():
    config = quick_config()
    with pytest.raises(splits.OutDirError):
        budget.run_benchmark(
            quick_plan(config),
            config,
            "quick",
            splits.RAW_DATA_DIR / "budget",
            FakeExecutor(),
            show_progress=False,
        )
    assert not (splits.RAW_DATA_DIR / "budget").exists()


def test_resume_into_a_folder_of_another_plan_is_refused(tmp_path):
    config = quick_config()
    out_dir = tmp_path / "out"
    budget.run_benchmark(
        quick_plan(config), config, "quick", out_dir, FakeExecutor(), show_progress=False
    )
    changed = quick_config()
    changed["synthetic"]["seed"] += 1
    with pytest.raises(budget.PlanMismatchError):
        budget.run_benchmark(
            quick_plan(changed), changed, "quick", out_dir, FakeExecutor(), show_progress=False
        )


def test_read_list_holds_no_target_value_column():
    columns = set(budget.SPLIT_COLUMNS) | set(budget.COMPLETE_CASE_COLUMNS)
    columns |= set(budget.COMPLETE_CASE_GROUP_COLUMNS)
    assert not columns & features.TARGET_VALUE_COLUMNS


@pytest.mark.parametrize("column", ["value", "B4_median", "observed"])
def test_reading_a_column_outside_the_read_list_is_refused(column, tmp_path):
    path = tmp_path / "split.parquet"
    write_split(path, [(None, "a", "train", 0)], {column: 1.0})
    with pytest.raises(budget.SplitColumnError):
        budget.read_columns(path, (*budget.SPLIT_COLUMNS, column))


def test_real_shape_never_requests_the_value_column(tmp_path, monkeypatch):
    settings = splits.load_config()
    settings["targets"] = {"turbidity": {"cv_groups": 2}}
    splits_dir, features_dir = tmp_path / "splits", tmp_path / "features"
    splits_dir.mkdir()
    features_dir.mkdir()
    headline = [(None, "a", "train", 1), (None, "a", "test", 0), (None, "b", "train", 0)]
    headline += [(None, "b", "test", 1)]
    write_split(splits_dir / budget.headline_file(settings, "turbidity"), headline, {"value": 9})
    write_split(splits_dir / budget.same_date_file("turbidity"), headline, {"value": 9})
    inner = [("a", "b", "test", 1), ("b", "a", "test", 0)]
    write_split(splits_dir / budget.inner_file(settings, "turbidity"), inner, {"value": 9})
    complete = pd.DataFrame({splits.ROW_INDEX: [0, 1], "value": [9.0, 9.0]})
    complete.to_parquet(features_dir / features.output_name("turbidity", "Full"), index=False)
    requested = []
    original = pd.read_parquet

    def recording(path, columns=None, **kwargs):
        requested.append(list(columns))
        return original(path, columns=columns, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", recording)
    shape = budget.real_shape(splits_dir, features_dir, settings)
    assert requested
    assert all("value" not in columns for columns in requested)
    assert set(shape["design"]) == {"outer", "outer_same_date", "inner"}


def test_real_shape_stops_when_inner_fold_count_differs(tmp_path):
    settings = splits.load_config()
    settings["targets"] = {"turbidity": {"cv_groups": 3}}
    splits_dir, features_dir = tmp_path / "splits", tmp_path / "features"
    splits_dir.mkdir()
    features_dir.mkdir()
    headline = [(None, "a", "train", 0), (None, "b", "test", 0)]
    write_split(splits_dir / budget.headline_file(settings, "turbidity"), headline)
    write_split(splits_dir / budget.same_date_file("turbidity"), headline)
    write_split(splits_dir / budget.inner_file(settings, "turbidity"), [("a", "b", "train", 0)])
    pd.DataFrame({splits.ROW_INDEX: [0]}).to_parquet(
        features_dir / features.output_name("turbidity", "Full"), index=False
    )
    with pytest.raises(budget.InnerFoldCountError):
        budget.real_shape(splits_dir, features_dir, settings)


def test_quick_smoke_run_records_provenance(tmp_path):
    out_dir = tmp_path / "out"
    result = run_script(BENCH_SCRIPT, "--quick", "--out-dir", out_dir)
    assert result.returncode == 0, result.stderr
    assert {path.name for path in out_dir.iterdir()} == EXPECTED_OUTPUTS
    provenance = json.loads((out_dir / budget.PROVENANCE_FILE).read_text())
    assert len(provenance["git"]["head"]) == 40
    assert isinstance(provenance["git"]["dirty"], bool)
    for name in ("python", "numpy", "scikit_learn", "threadpoolctl"):
        assert provenance["versions"][name]
    for name in ("cpu_count", "mem_total_mb", "platform"):
        assert provenance["machine"][name]
    assert provenance["started_at"] <= provenance["ended_at"]
    assert provenance["config_of_run"]["run"] == budget.load_config()["runs"]["quick"]
    digest = provenance["measurements_sha256"]
    assert digest == budget.primary_module.file_sha256(out_dir / budget.MEASUREMENTS_FILE)
    assert set(provenance["thread_environment"].values()) == {"1"}
    measurements = budget.read_measurements(out_dir / budget.MEASUREMENTS_FILE)
    plan = quick_plan(quick_config())
    assert sorted(measurements["measurement_id"]) == sorted(i.measurement_id for i in plan)
    single = measurements[measurements["section"].isin(budget.SINGLE_SECTIONS)]
    assert (single["fit_seconds"] > 0).all()
    assert set(measurements["workers"]) == {1}
