from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


class GuardError(RuntimeError):
    pass


class DirtyRepoError(GuardError):
    pass


class FrozenFileError(GuardError):
    pass


class MissingTagError(GuardError):
    pass


class RunLockedError(GuardError):
    pass


class ForbiddenInputError(GuardError):
    pass


class TargetValueReadError(GuardError):
    pass


def git(repo_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, check=False)


def tag_kind(repo_root: Path, tag: str) -> str | None:
    ref = f"refs/tags/{tag}"
    if git(repo_root, "rev-parse", "--verify", "--quiet", ref).returncode != 0:
        return None
    return git(repo_root, "cat-file", "-t", ref).stdout.decode().strip()


def tagged_sha256(repo_root: Path, tag: str, path: str) -> str:
    shown = git(repo_root, "show", f"refs/tags/{tag}:{path}")
    if shown.returncode != 0:
        message = shown.stderr.decode().strip()
        raise FrozenFileError(f"{path} is not in tag {tag}: {message}")
    return hashlib.sha256(shown.stdout).hexdigest()


def working_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_frozen_files(repo_root: Path, entries: list[dict]) -> list[dict]:
    result = []
    for entry in entries:
        tag, path = entry["tag"], entry["path"]
        kind = tag_kind(repo_root, tag)
        if kind is None:
            raise MissingTagError(
                f"tag {tag} for {path} is not found in {repo_root}; stop: the frozen-file "
                "check cannot be skipped (bring the tags over with the repository)"
            )
        if kind != "tag":
            raise FrozenFileError(f"{tag} is a {kind}, not an annotated tag")
        tagged = tagged_sha256(repo_root, tag, path)
        working = working_sha256(repo_root / path)
        if tagged != working:
            raise FrozenFileError(
                f"{path} differs from tag {tag}: working {working[:12]}, tag {tagged[:12]}"
            )
        result.append({"path": path, "tag": tag, "sha256": working, "matches_tag": True})
    return result


def assert_clean(state: dict) -> None:
    if state["dirty"]:
        files = sorted(state.get("dirty_files", {}))
        raise DirtyRepoError(f"the repository is dirty; commit or remove first: {files}")


def year_pattern(years: list[int]) -> re.Pattern:
    alternatives = "|".join(str(year) for year in years)
    return re.compile(rf"(?<!\d)({alternatives})(?!\d)")


def forbidden_reason(path: Path | str, rules: dict) -> str | None:
    pattern = year_pattern(rules["years"])
    for part in Path(path).parts:
        for marker in rules["name_markers"]:
            if marker in part:
                return f"name marker {marker!r} in {part!r}"
        if pattern.search(part):
            return f"year {pattern.search(part).group(1)} in {part!r}"
    return None


def assert_input_allowed(path: Path | str, rules: dict) -> None:
    reason = forbidden_reason(path, rules)
    if reason is not None:
        raise ForbiddenInputError(f"refused to open {path}: {reason}")


class ReadGuard:
    def __init__(self, rules: dict, target_columns: list[str], allow_target_values: bool):
        self.rules = rules
        self.target_columns = set(target_columns)
        self.allow_target_values = allow_target_values
        self.reads: list[dict] = []
        self.saved: dict = {}
        self.depth = 0

    def check(self, source, columns) -> None:
        assert_input_allowed(source, self.rules)
        if self.allow_target_values:
            return
        if columns is None:
            raise TargetValueReadError(f"{source}: a read without a column list may hold targets")
        requested = sorted(set(columns) & self.target_columns)
        if requested:
            raise TargetValueReadError(f"{source}: target value columns {requested} requested")

    def wrap(self, original, column_argument: str):
        def guarded(source, *args, **kwargs):
            if self.depth:
                return original(source, *args, **kwargs)
            columns = kwargs.get(column_argument)
            self.check(source, columns)
            listed = None if columns is None else list(columns)
            self.reads.append({"path": str(source), "columns": listed})
            self.depth += 1
            try:
                return original(source, *args, **kwargs)
            finally:
                self.depth -= 1

        return guarded

    def __enter__(self) -> ReadGuard:
        self.saved = {
            (pd, "read_parquet"): pd.read_parquet,
            (pd, "read_csv"): pd.read_csv,
            (pq, "read_table"): pq.read_table,
        }
        pd.read_parquet = self.wrap(self.saved[(pd, "read_parquet")], "columns")
        pd.read_csv = self.wrap(self.saved[(pd, "read_csv")], "usecols")
        pq.read_table = self.wrap(self.saved[(pq, "read_table")], "columns")
        return self

    def __exit__(self, *exc) -> None:
        for (module, name), original in self.saved.items():
            setattr(module, name, original)


class RunLock:
    def __init__(self, path: Path):
        self.path = path
        self.handle = None

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            handle.seek(0)
            owner = handle.read().strip() or "unknown"
            handle.close()
            raise RunLockedError(f"{self.path} is held by another process ({owner})") from error
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps({"pid": os.getpid()}))
        handle.flush()
        self.handle = handle
        return self

    def __exit__(self, *exc) -> None:
        fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()
