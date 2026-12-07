from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import yaml

from rivwq.viz import inputs


def guard(config: dict, repo_root: Path) -> inputs.GuardedInputs:
    return inputs.GuardedInputs(config, repo_root)


def text_table(guarded: inputs.GuardedInputs, source: str, file_name: str) -> pd.DataFrame:
    content = guarded.verified_bytes(source, file_name)
    return pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)


def yaml_file(guarded: inputs.GuardedInputs, source: str, file_name: str) -> dict:
    return yaml.safe_load(guarded.verified_bytes(source, file_name).decode("utf-8"))


def json_file(guarded: inputs.GuardedInputs, source: str, file_name: str) -> dict:
    return json.loads(guarded.verified_bytes(source, file_name).decode("utf-8"))


def raw_text(guarded: inputs.GuardedInputs, source: str, file_name: str) -> str:
    return guarded.verified_bytes(source, file_name).decode("utf-8")


def expected(guarded: inputs.GuardedInputs, source: str, file_name: str) -> str:
    return guarded.expected_hash(source, file_name)


def all_files(config: dict) -> list[tuple[str, str]]:
    found = []
    for source, spec in config["inputs"].items():
        names = spec["files_sha256"] if "files_sha256" in spec else spec["files"]
        found += [(source, name) for name in sorted(names)]
    return found
