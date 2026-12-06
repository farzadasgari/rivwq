from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = REPO_ROOT / "config" / "figures.yaml"


def load(path: Path | None = None) -> dict:
    source = CONFIG_PATH if path is None else Path(path)
    return yaml.safe_load(source.read_text(encoding="utf-8"))


def pointer_value(path: Path, pointer: str):
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for part in pointer.split("."):
        value = value[part]
    return value


def rule_values(config: dict) -> dict[str, str]:
    spec = config["rule_values"]
    path = REPO_ROOT / spec["file"]
    return {name: str(pointer_value(path, pointer)) for name, pointer in spec["pointers"].items()}
