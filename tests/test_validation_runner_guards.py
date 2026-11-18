import pandas as pd
import pyarrow.parquet as pq
import pytest

from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_jobs as jobs
from tests import support_runner as support


def rules():
    return support.settings()["forbidden_inputs"]


def frozen_entries():
    return support.settings()["frozen_files"]


def test_frozen_files_match_their_tags_in_the_repository():
    checked = guards.check_frozen_files(support.REPO_ROOT, frozen_entries())
    assert [entry["tag"] for entry in checked] == [
        "prereg-validation-v1",
        "prereg-validation-amend-v2",
        "prereg-models-v1",
    ]
    assert all(entry["matches_tag"] and len(entry["sha256"]) == 64 for entry in checked)


def test_frozen_files_match_in_a_fresh_tagged_repo(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo")
    assert len(guards.check_frozen_files(repo, frozen_entries())) == 3


def test_refuses_a_frozen_file_that_differs_from_its_tag(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo")
    path = repo / "config" / "models.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "extra: 1\n", encoding="utf-8")
    with pytest.raises(guards.FrozenFileError, match="models.yaml differs from tag prereg-models"):
        guards.check_frozen_files(repo, frozen_entries())


def test_stops_with_a_clear_message_when_a_tag_is_missing(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo")
    support.git(repo, "tag", "-d", "prereg-validation-amend-v2")
    with pytest.raises(guards.MissingTagError, match="tag prereg-validation-amend-v2 .* not found"):
        guards.check_frozen_files(repo, frozen_entries())


def test_refuses_a_lightweight_tag(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo", lightweight=True)
    with pytest.raises(guards.FrozenFileError, match="not an annotated tag"):
        guards.check_frozen_files(repo, frozen_entries())


def test_refuses_a_dirty_repo_for_a_real_job(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo")
    (repo / "untracked.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(guards.DirtyRepoError, match="untracked.txt"):
        engine.execute_run(
            repo,
            support.plan(),
            support.small_units(),
            support.CleanRepoJob(),
            tmp_path / "out",
            "dirty_run",
            False,
            {"random_forest": 1},
            support.settings(),
            {},
            show_progress=False,
        )
    assert not (tmp_path / "out").exists()


def test_clean_state_passes_and_dirty_state_fails():
    guards.assert_clean({"dirty": False, "dirty_files": {}})
    with pytest.raises(guards.DirtyRepoError):
        guards.assert_clean({"dirty": True, "dirty_files": {"a.py": "0"}})


def test_frozen_check_runs_before_any_run_folder_is_made(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo")
    support.git(repo, "tag", "-d", "prereg-models-v1")
    with pytest.raises(guards.MissingTagError):
        engine.execute_run(
            repo,
            support.plan(),
            support.small_units(),
            support.dummy_job(),
            tmp_path / "out",
            "no_tag_run",
            False,
            {"random_forest": 1},
            support.settings(),
            {},
            show_progress=False,
        )
    assert not (tmp_path / "out").exists()


def test_refuses_a_second_process_on_the_same_run_id(tmp_path):
    lock_path = tmp_path / "run" / "run.lock"
    with guards.RunLock(lock_path):
        with pytest.raises(guards.RunLockedError, match="held by another process"):
            with guards.RunLock(lock_path):
                pass
    with guards.RunLock(lock_path):
        pass


def test_execute_run_refuses_a_locked_run_id(tmp_path):
    run_dir = tmp_path / "out" / "locked_run"
    with guards.RunLock(run_dir / support.settings()["files"]["lock"]):
        with pytest.raises(guards.RunLockedError):
            engine.execute_run(
                support.REPO_ROOT,
                support.plan(),
                support.small_units(),
                support.dummy_job(),
                tmp_path / "out",
                "locked_run",
                False,
                {"random_forest": 1},
                support.settings(),
                {},
                show_progress=False,
            )


@pytest.mark.parametrize(
    "name",
    [
        "data/interim/matched_full/gee_20261109/matched_overpass_sealed_2025_plus.parquet",
        "data/interim/matched_full/gee_20261109/matched_sealed_2025_plus.parquet",
        "data/interim/matched_full/gee_20261109/dropped_overpass_2018_2024.parquet",
        "data/interim/matched_full/gee_20261109/dropped_overpass_sealed_2025_plus.parquet",
        "data/raw/gee/gee_20261109_old_backup/tidy/06887500_2020.parquet",
        "data/raw/gee/gee_pilot_20261108/tidy/06887500_2023.parquet",
        "downloads/gee_export.zip",
        "data/raw/gee/gee_20261109/tidy/06887500/06887500_2025.parquet",
        "data/raw/gee/gee_20261109/tidy/06887500/06887500_2026.parquet",
        "data/interim/provisional_2025/table.parquet",
    ],
)
def test_refuses_sealed_dropped_backup_pilot_zip_and_2025_2026_names(name):
    with pytest.raises(guards.ForbiddenInputError, match="refused to open"):
        guards.assert_input_allowed(name, rules())


@pytest.mark.parametrize(
    "name",
    [
        "data/interim/matched_full/gee_20261109/matched_overpass_2018_2024.parquet",
        "data/interim/matched_full/gee_20261109/covariates_overpass_2018_2024.parquet",
        "data/raw/gee/gee_20261109/tidy/06887500/06887500_2024.parquet",
        "data/interim/validation_splits/gee_20261109/headline__turbidity.parquet",
    ],
)
def test_allows_the_2018_2024_tables(name):
    guards.assert_input_allowed(name, rules())


def write_table(path):
    pd.DataFrame({"site_no": ["a"], "value": [1.0]}).to_parquet(path, index=False)
    return path


def guard(allow_target_values=False):
    return guards.ReadGuard(
        rules(), support.settings()["target_value_columns"], allow_target_values
    )


def test_guard_refuses_target_value_reads_in_check_data_mode(tmp_path):
    path = write_table(tmp_path / "table.parquet")
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("site_no,value\na,1\n", encoding="utf-8")
    with guard() as active:
        with pytest.raises(guards.TargetValueReadError, match="value"):
            pd.read_parquet(path, columns=["site_no", "value"])
        with pytest.raises(guards.TargetValueReadError, match="without a column list"):
            pd.read_parquet(path)
        with pytest.raises(guards.TargetValueReadError):
            pq.read_table(path)
        with pytest.raises(guards.TargetValueReadError):
            pd.read_csv(csv_path)
        assert list(pd.read_parquet(path, columns=["site_no"]).columns) == ["site_no"]
    assert active.reads == [{"path": str(path), "columns": ["site_no"]}]


def test_guard_restores_the_readers(tmp_path):
    original = pd.read_parquet
    with guard():
        assert pd.read_parquet is not original
    assert pd.read_parquet is original


def test_guard_refuses_sealed_names_even_when_target_values_are_allowed(tmp_path):
    sealed = write_table(tmp_path / "matched_overpass_sealed_2025_plus.parquet")
    with guard(allow_target_values=True):
        with pytest.raises(guards.ForbiddenInputError):
            pd.read_parquet(sealed, columns=["site_no"])


def test_help_runs_without_side_effects(tmp_path):
    before = sorted(path.name for path in support.REPO_ROOT.iterdir())
    result = support.cli("--help", cwd=tmp_path)
    assert result.returncode == 0
    for flag in ("--plan", "--check-data", "--run", "--out-dir", "--workers", "--learner"):
        assert flag in result.stdout
    for flag in ("--target", "--resume", "--run-id", "--job"):
        assert flag in result.stdout
    assert "frozen files" not in result.stdout
    assert list(tmp_path.iterdir()) == []
    assert sorted(path.name for path in support.REPO_ROOT.iterdir()) == before


def test_out_dir_is_required():
    result = support.cli("--plan")
    assert result.returncode != 0
    assert "--out-dir" in result.stderr


def test_stage_one_registers_only_the_dummy_job():
    registry = jobs.job_registry(support.settings())
    assert sorted(registry) == ["dummy"]
    dummy = registry["dummy"]
    assert not dummy.reads_real_data
    assert not dummy.requires_clean_repo
    assert "floor" not in dummy.kinds


def test_run_without_a_registered_job_refuses(tmp_path):
    result = support.cli("--run", "--out-dir", str(tmp_path), "--job", "random_forest")
    assert result.returncode != 0
    assert "stage 1: no learner job" in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_run_out_dir_inside_raw_data_is_refused(tmp_path):
    with pytest.raises(Exception, match="inside"):
        engine.execute_run(
            support.REPO_ROOT,
            support.plan(),
            support.small_units(),
            support.dummy_job(),
            support.REPO_ROOT / "data" / "raw" / "never_written",
            "raw_run",
            False,
            {"random_forest": 1},
            support.settings(),
            {},
            show_progress=False,
        )
    assert not (support.REPO_ROOT / "data" / "raw" / "never_written").exists()
