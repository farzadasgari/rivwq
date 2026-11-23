from __future__ import annotations

import hashlib
import io
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from rivwq.validation import splits as sp

CONFIG_NAME = "config/out_of_time_inputs.yaml"
CONFIG_PATH = sp.REPO_ROOT / CONFIG_NAME
PARENT = ".."


class AllowListError(RuntimeError):
    pass


class PathRefusedError(AllowListError):
    pass


class HashMismatchError(AllowListError):
    pass


class PermitError(AllowListError):
    pass


@dataclass(frozen=True)
class SealedPermit:
    ledger_path: Path
    ledger_sha256: str
    allow_list_sha256: str


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parquet_reader(source, columns=None, filters=None) -> pd.DataFrame:
    return pd.read_parquet(source, columns=columns, filters=filters)


class AllowList:
    def __init__(self, entries: dict[Path, str], config_path: Path):
        self.entries = entries
        self.config_path = config_path

    @classmethod
    def from_config(cls, config: dict, repo_root: Path, config_path: Path) -> AllowList:
        entries = {}
        for entry in config["allowed"]:
            digest = entry.get("sha256")
            if not digest:
                continue
            path = Path(os.path.abspath(repo_root / entry["path"]))
            entries[path] = str(digest)
        return cls(entries, config_path)

    def config_sha256(self) -> str:
        return sha256_of(self.config_path.read_bytes())

    def check_permit(self, permit: object) -> None:
        if not isinstance(permit, SealedPermit):
            raise PermitError(f"a SealedPermit is needed, got {type(permit).__name__}")
        ledger = Path(permit.ledger_path)
        if not ledger.is_file():
            raise PermitError(f"the ledger {ledger} does not exist")
        if sha256_of(ledger.read_bytes()) != permit.ledger_sha256:
            raise PermitError(f"the ledger {ledger} differs from the permit")
        if self.config_sha256() != permit.allow_list_sha256:
            raise PermitError("the allow-list config differs from the permit")

    def check_path(self, path: Path | str) -> Path:
        given = Path(path)
        if not given.is_absolute():
            raise PathRefusedError(f"refused {path}: not an absolute path")
        if PARENT in given.parts:
            raise PathRefusedError(f"refused {path}: parent reference")
        absolute = Path(os.path.abspath(given))
        if Path(os.path.realpath(given)) != absolute:
            raise PathRefusedError(f"refused {path}: a symlink in the path")
        if absolute not in self.entries:
            raise PathRefusedError(f"refused {path}: not an exact allow-listed path")
        return absolute

    def read_bytes(self, path: Path | str, permit: object) -> bytes:
        self.check_permit(permit)
        absolute = self.check_path(path)
        with open(absolute, "rb") as handle:
            data = handle.read()
        found = sha256_of(data)
        if found != self.entries[absolute]:
            raise HashMismatchError(
                f"refused {absolute}: sha256 {found} differs from {self.entries[absolute]}"
            )
        return data

    def read_parquet(
        self,
        path: Path | str,
        permit: object,
        columns: list[str] | None = None,
        filters: list | None = None,
        reader: Callable = parquet_reader,
    ) -> tuple[pd.DataFrame, str]:
        data = self.read_bytes(path, permit)
        frame = reader(io.BytesIO(data), columns=columns, filters=filters)
        return frame, sha256_of(data)
