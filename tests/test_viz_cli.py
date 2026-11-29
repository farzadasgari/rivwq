import json
import subprocess
import sys

import pytest

from rivwq.viz import build, output, settings
from tests import support_viz as sv

ROOT = settings.REPO_ROOT


@pytest.mark.parametrize("script", ["figures.py", "tables.py"])
def test_help_prints_and_runs_nothing(script, tmp_path):
    shown = subprocess.run(
        [sys.executable, str(ROOT / "pipeline" / script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert shown.returncode == 0
    assert "--out-dir" in shown.stdout and "--check-only" in shown.stdout
    assert list(tmp_path.iterdir()) == []


def test_a_build_without_run_real_is_refused(tmp_path):
    config, _ = sv.write_world(tmp_path / "in")
    with pytest.raises(build.RefusedBuildError):
        build.build_figures(["m3"], tmp_path / "out", config, tmp_path / "in", False, True)
    assert not (tmp_path / "out").exists()


def test_an_existing_out_dir_is_refused(tmp_path):
    config, _ = sv.write_world(tmp_path / "in")
    (tmp_path / "out").mkdir()
    with pytest.raises(output.OutDirError):
        build.build_tables(["ext_e2"], tmp_path / "out", config, tmp_path / "in", True, True)


def test_check_only_reports_counts_and_writes_nothing(tmp_path):
    config, _ = sv.write_world(tmp_path / "in")
    before = sorted(path.name for path in (tmp_path / "in").rglob("*"))
    lines = build.check_only(["m8"], "figures", config, tmp_path / "in")
    assert lines[-1] == "checked 6 files, 0 failed"
    assert sorted(path.name for path in (tmp_path / "in").rglob("*")) == before


def test_synthetic_end_to_end_build_records_git_head_and_dirty_flag(tmp_path):
    config, _ = sv.write_world(tmp_path / "in")
    figures = build.build_figures(
        ["m3", "m7", "m8", "m9"], tmp_path / "figures", config, tmp_path / "in", True, True
    )
    tables = build.build_tables(
        list(build.TABLES), tmp_path / "tables", config, tmp_path / "in", True, True
    )
    for target in (figures, tables):
        record = json.loads((target / "provenance.json").read_text(encoding="utf-8"))
        assert len(record["git_head"]) == 40 and isinstance(record["git_dirty"], bool)
        listed = (target / "sha256sums.txt").read_text(encoding="utf-8").splitlines()
        assert len(listed) == len(list(target.iterdir())) - 1
