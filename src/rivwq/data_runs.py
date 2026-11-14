from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "data.yaml"
MANIFEST_NAME = "manifest.json"
STATE_NAME = "run_state.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def current_run(config: dict, source: str) -> str:
    runs = config["current_runs"]
    if source not in runs:
        raise KeyError(f"no current run configured for source {source!r}")
    return runs[source]


def recorded_run_id(folder: Path, name: str) -> str | None:
    path = folder / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("run_id")


def run_id_check(folder: Path) -> dict:
    manifest_id = recorded_run_id(folder, MANIFEST_NAME)
    state_id = recorded_run_id(folder, STATE_NAME)
    state_ok = state_id is None or state_id == folder.name
    return {
        "folder": folder.name,
        "manifest_run_id": manifest_id,
        "run_state_run_id": state_id,
        "ok": manifest_id == folder.name and state_ok,
    }


def other_folders_with_run_id(root: Path, run_id: str) -> list[str]:
    claims = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if folder.name != run_id and recorded_run_id(folder, MANIFEST_NAME) == run_id:
            claims.append(folder.name)
    return claims
