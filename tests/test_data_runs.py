from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from rivwq import data_runs

REPO_ROOT = data_runs.REPO_ROOT
CONFIG = data_runs.load_config()
WRITE_TARGETS = ["gee-full", "gee-start", "gee-stop", "harden-manifest"]
READ_TARGETS = ["verify-gee", "gee-status", "match", "gate-a"]


def read_yaml(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / "config" / name).read_text(encoding="utf-8"))


def make_run(root: Path, folder: str, manifest_id: str | None, state_id: str | None = None) -> Path:
    path = root / folder
    path.mkdir(parents=True)
    if manifest_id is not None:
        (path / "manifest.json").write_text(json.dumps({"run_id": manifest_id}), encoding="utf-8")
    if state_id is not None:
        (path / "run_state.json").write_text(json.dumps({"run_id": state_id}), encoding="utf-8")
    return path


def dry_run(target: str, *overrides: str) -> str:
    result = subprocess.run(
        ["make", "-n", target, *overrides],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def test_current_run_reads_each_source():
    assert data_runs.current_run(CONFIG, "gee") == CONFIG["current_runs"]["gee"]
    assert data_runs.current_run(CONFIG, "usgs") == CONFIG["current_runs"]["usgs"]


def test_current_run_refuses_unknown_source():
    with pytest.raises(KeyError):
        data_runs.current_run(CONFIG, "landsat")


def test_run_id_check_passes_when_folder_manifest_and_state_agree(tmp_path):
    folder = make_run(tmp_path, "gee_20990101", "gee_20990101", "gee_20990101")
    assert data_runs.run_id_check(folder)["ok"]


def test_run_id_check_fails_for_backup_copy(tmp_path):
    folder = make_run(tmp_path, "gee_20990101_old_backup", "gee_20990101", "gee_20990101")
    result = data_runs.run_id_check(folder)
    assert not result["ok"]
    assert result["manifest_run_id"] == "gee_20990101"


def test_run_id_check_fails_when_only_run_state_disagrees(tmp_path):
    folder = make_run(tmp_path, "gee_20990101", "gee_20990101", "gee_20990102")
    assert not data_runs.run_id_check(folder)["ok"]


def test_run_id_check_fails_without_manifest(tmp_path):
    folder = make_run(tmp_path, "gee_20990101", None, "gee_20990101")
    assert not data_runs.run_id_check(folder)["ok"]


def test_run_id_check_fails_for_missing_folder(tmp_path):
    assert not data_runs.run_id_check(tmp_path / "gee_20990101")["ok"]


def test_run_id_check_accepts_folder_without_run_state(tmp_path):
    folder = make_run(tmp_path, "gee_20990101", "gee_20990101")
    assert data_runs.run_id_check(folder)["ok"]


def test_other_folders_with_run_id_lists_only_other_claimants(tmp_path):
    make_run(tmp_path, "gee_20990101", "gee_20990101")
    make_run(tmp_path, "gee_20990101_old_backup", "gee_20990101")
    make_run(tmp_path, "gee_pilot_20981231", "gee_pilot_20981231")
    make_run(tmp_path, "empty_folder", None)
    (tmp_path / "gee_20990101.zip").write_bytes(b"zip")
    found = data_runs.other_folders_with_run_id(tmp_path, "gee_20990101")
    assert found == ["gee_20990101_old_backup"]


def test_checks_do_not_modify_run_folder(tmp_path):
    folder = make_run(tmp_path, "gee_20990101_old_backup", "gee_20990101", "gee_20990101")
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    data_runs.run_id_check(folder)
    data_runs.other_folders_with_run_id(tmp_path, "gee_20990101")
    after = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert before == after


def test_frozen_matching_config_uses_current_usgs_run():
    matching = read_yaml("matching.yaml")
    assert Path(matching["usgs_run_dir"]).name == data_runs.current_run(CONFIG, "usgs")


def test_site_rules_config_uses_current_usgs_run():
    site_rules = read_yaml("site_rules_iv.yaml")
    assert site_rules["run_id"] == data_runs.current_run(CONFIG, "usgs")


@pytest.mark.parametrize(
    ("source", "config_name"), [("gee", "gee.yaml"), ("usgs", "site_rules_iv.yaml")]
)
def test_configured_run_folder_matches_its_manifest(source, config_name):
    run_id = data_runs.current_run(CONFIG, source)
    folder = REPO_ROOT / read_yaml(config_name)["raw_root"] / run_id
    if not folder.is_dir():
        pytest.skip(f"raw data not present: {folder}")
    assert data_runs.run_id_check(folder)["ok"]


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
@pytest.mark.parametrize("target", READ_TARGETS)
def test_read_only_targets_default_to_current_gee_run(target):
    current = data_runs.current_run(CONFIG, "gee")
    assert f"run-id {current}" in dry_run(target)


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
def test_explicit_run_id_overrides_current_run():
    output = dry_run("verify-gee", "RUN_ID=gee_pilot_20981231")
    assert "--run-id gee_pilot_20981231" in output
    assert data_runs.current_run(CONFIG, "gee") not in output


@pytest.mark.skipif(shutil.which("make") is None, reason="make not installed")
@pytest.mark.parametrize("target", WRITE_TARGETS)
def test_write_targets_never_default_to_current_run(target):
    assert data_runs.current_run(CONFIG, "gee") not in dry_run(target)
