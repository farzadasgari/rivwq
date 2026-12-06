from __future__ import annotations

import hashlib
import io
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


class InputHashError(ValueError):
    pass


class MissingInputError(FileNotFoundError):
    pass


class RefusedReadError(PermissionError):
    pass


class UnknownInputError(KeyError):
    pass


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def relative_text(path: Path, repo_root: Path) -> str:
    absolute = Path(os.path.abspath(path))
    try:
        return absolute.relative_to(Path(os.path.abspath(repo_root))).as_posix()
    except ValueError:
        return absolute.as_posix()


def refusal_reason(path: Path, rules: dict, repo_root: Path) -> str | None:
    text = relative_text(path, repo_root)
    for marker in rules["name_markers"]:
        if marker in text:
            return f"name marker {marker}"
    for suffix in rules["suffixes"]:
        if text.endswith(suffix):
            return f"suffix {suffix}"
    for prefix in rules["folder_prefixes"]:
        if text.startswith(prefix):
            return f"folder {prefix}"
    return None


def assert_read_allowed(path: Path, rules: dict, repo_root: Path) -> None:
    reason = refusal_reason(path, rules, repo_root)
    if reason is not None:
        raise RefusedReadError(f"refused to open {path}: {reason}")


def read_bytes(path: Path) -> bytes:
    if not path.is_file():
        raise MissingInputError(f"input file is missing: {path}")
    return path.read_bytes()


def parse_checksum_list(content: bytes) -> dict[str, str]:
    entries = {}
    for line in content.decode("utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        entries[Path(name.strip().lstrip("*")).as_posix()] = digest
    return entries


def list_entry(entries: dict[str, str], name: str) -> str:
    matches = [digest for key, digest in entries.items() if key == name or key.endswith("/" + name)]
    if len(matches) != 1:
        raise InputHashError(f"{name} has {len(matches)} entries in the checksum list")
    return matches[0]


def check_digest(name: str, content: bytes, expected: str) -> None:
    found = sha256_bytes(content)
    if found != expected:
        raise InputHashError(f"sha256 mismatch for {name}: expected {expected}, found {found}")


@dataclass
class GuardedInputs:
    config: dict
    repo_root: Path
    checked: dict[tuple[str, str], str] = field(default_factory=dict)
    lists: dict[str, dict[str, str]] = field(default_factory=dict)

    def source(self, name: str) -> dict:
        sources = self.config["inputs"]
        if name not in sources:
            raise UnknownInputError(f"unknown input source {name}")
        return sources[name]

    def folder(self, name: str) -> Path:
        return Path(self.repo_root) / self.source(name)["dir"]

    def expected_hash(self, name: str, file_name: str) -> str:
        source = self.source(name)
        if "files_sha256" in source:
            hashes = source["files_sha256"]
            if file_name not in hashes:
                raise UnknownInputError(f"{file_name} is not a configured file of {name}")
            return hashes[file_name]
        if file_name not in source["files"]:
            raise UnknownInputError(f"{file_name} is not a configured file of {name}")
        return list_entry(self.checksum_list(name), file_name)

    def checksum_list(self, name: str) -> dict[str, str]:
        if name not in self.lists:
            source = self.source(name)
            path = self.folder(name) / source["list"]
            assert_read_allowed(path, self.config["refused_reads"], self.repo_root)
            content = read_bytes(path)
            check_digest(f"{name}/{source['list']}", content, source["list_sha256"])
            self.lists[name] = parse_checksum_list(content)
        return self.lists[name]

    def checked_manifest(self, name: str) -> None:
        source = self.source(name)
        if "manifest" not in source or name in self.lists:
            return
        path = self.folder(name) / source["manifest"]
        assert_read_allowed(path, self.config["refused_reads"], self.repo_root)
        content = read_bytes(path)
        check_digest(f"{name}/{source['manifest']}", content, source["manifest_sha256"])
        entries = parse_checksum_list(content)
        if entries != source["files_sha256"]:
            raise InputHashError(f"the manifest of {name} differs from the configured hashes")
        self.lists[name] = entries

    def verified_bytes(self, name: str, file_name: str) -> bytes:
        path = self.folder(name) / file_name
        assert_read_allowed(path, self.config["refused_reads"], self.repo_root)
        self.checked_manifest(name)
        expected = self.expected_hash(name, file_name)
        content = read_bytes(path)
        check_digest(f"{name}/{file_name}", content, expected)
        self.checked[(name, file_name)] = expected
        return content

    def csv(self, name: str, file_name: str) -> pd.DataFrame:
        content = self.verified_bytes(name, file_name)
        return pd.read_csv(io.BytesIO(content), keep_default_na=True)

    def csv_columns(self, name: str, file_name: str, columns: dict[str, str]) -> pd.DataFrame:
        content = self.verified_bytes(name, file_name)
        return pd.read_csv(io.BytesIO(content), usecols=list(columns), dtype=columns)

    def configured_files(self, name: str) -> list[str]:
        source = self.source(name)
        if "files_sha256" in source:
            return sorted(source["files_sha256"])
        return sorted(source["files"])

    def check_all(self, names: list[str]) -> list[tuple[str, str]]:
        done = []
        for name in names:
            for file_name in self.configured_files(name):
                self.verified_bytes(name, file_name)
                done.append((name, file_name))
        return done

    def record(self) -> list[dict]:
        return [
            {"source": name, "file": file_name, "sha256": digest}
            for (name, file_name), digest in sorted(self.checked.items())
        ]
