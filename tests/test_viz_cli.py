import importlib.util
import json
import subprocess
import sys

import pytest

from rivwq.viz import build, inputs, output, settings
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
    guard = inputs.GuardedInputs(config, tmp_path / "in")
    expected = sum(len(guard.configured_files(source)) for source in build.FIGURE_SOURCES["m8"])
    assert build.FIGURE_SOURCES["m8"] == ["e1", "e2", "headline"]
    assert lines[-1] == f"checked {expected} files, 0 failed"
    assert sorted(path.name for path in (tmp_path / "in").rglob("*")) == before


def test_every_figure_of_the_cli_has_a_builder_and_sources():
    spec = importlib.util.spec_from_file_location("figures_cli", ROOT / "pipeline" / "figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    assert set(figures.FIGURES) == set(build.FIGURES) == set(build.FIGURE_SOURCES)
    config = settings.load()
    assert {build.sheet_kind(name, config) for name in build.FIGURES} == {"main", "supplement"}
    assert build.sheet_kind("s12", config) == "supplement"
    assert build.sheet_kind("m6", config) == "supplement"
    assert build.sheet_kind("m3", config) == "main"


def test_synthetic_end_to_end_build_records_git_head_and_dirty_flag(tmp_path):
    config, _ = sv.write_world(tmp_path / "in")
    figures = build.build_figures(
        ["m3", "m7", "m8", "m9"], tmp_path / "figures", config, tmp_path / "in", True, True
    )
    tables = build.build_tables(
        list(build.TABLES), tmp_path / "tables", config, tmp_path / "in", True, True
    )
    sheet = config["build"]["contact_sheets"]["main"]
    assert (figures / f"{sheet}.pdf").is_file()
    legend = figures / f"{config['m2']['name']}{config['build']['legend_suffix']}"
    assert legend.read_text(encoding="utf-8") == config["m2"]["legend"] + "\n"
    assert not list(figures.glob(f"{config['m2']['name']}.p*"))
    assert not (figures / f"{config['build']['contact_sheets']['supplement']}.pdf").exists()
    for target in (figures, tables):
        record = json.loads((target / "provenance.json").read_text(encoding="utf-8"))
        assert len(record["git_head"]) == 40 and isinstance(record["git_dirty"], bool)
        listed = (target / "sha256sums.txt").read_text(encoding="utf-8").splitlines()
        assert len(listed) == len(list(target.iterdir())) - 1


def test_m2_is_not_built_and_its_note_follows_m1_on_the_main_sheet():
    config = settings.load()
    assert "m2" not in build.FIGURES and "m2" not in build.FIGURE_SOURCES
    assert importlib.util.find_spec("rivwq.viz.fig_m2") is None
    names = [config["m1"]["name"], config["m3"]["name"]]
    entries = build.sheet_entries("main", names, config)
    note = {"note": config["m2"]["contact_note"], "legend": config["m2"]["legend"]}
    assert entries == [names[0], note, names[1]]
    assert build.sheet_entries("supplement", [config["s12"]["name"]], config) == [
        config["s12"]["name"]
    ]
    assert config["m2"]["contact_note"] == "Fig. M2: hand-made diagram, not built here"
    assert config["m2"]["legend"].startswith("Workflow of the study. (1) Continuous")
    assert not any(line in config["m2"]["legend"] for line in config["status_texts"].values())
