from __future__ import annotations

import json
import os
import platform
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

from rivwq.matching import primary as primary_module
from rivwq.validation import ext_config as ec
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes

SHA256_PATTERN = "[0-9a-f]{64}"
READ_ONLY = 0o444
TEMPORARY_SUFFIX = ".tmp"
SHOWN = 5
NOT_ON_THIS_MACHINE = "not on this machine"
FINAL_MODE = "final"
ATTEMPT = re.compile(r"__(\d+)\.json$")


class MachineError(guards.GuardError):
    pass


class TagMessageError(guards.GuardError):
    pass


class HeadNotTaggedError(guards.GuardError):
    pass


class OutDirError(guards.GuardError):
    pass


class LedgerError(guards.GuardError):
    pass


class FailurePolicyError(guards.GuardError):
    pass


class RealDataError(guards.GuardError):
    pass


class InputHashError(guards.GuardError):
    pass


class ForbiddenReadError(guards.ForbiddenInputError):
    pass


class RunRecordError(guards.GuardError):
    pass


class ChecksumError(guards.GuardError):
    pass


def assert_machine(config: dict, package: str, machine: str | None) -> str:
    if package not in config["packages"]["names"]:
        raise MachineError(f"unknown package {package!r}")
    if machine is None:
        raise MachineError("a real run needs --machine pc or --machine laptop")
    if machine not in config["ledger"]["machine_values"]:
        raise MachineError(f"unknown machine {machine!r}")
    allowed = ec.allowed_machines(config, package)
    if machine not in allowed:
        raise MachineError(f"{package} runs only on {' or '.join(allowed)}, not on {machine}")
    return machine


def machine_record(machine: str | None) -> dict:
    return {
        "machine": machine,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def display_path(path: Path, repo_root: Path) -> str:
    resolved, root = Path(path).resolve(), Path(repo_root).resolve()
    if resolved.is_relative_to(root):
        return str(resolved.relative_to(root))
    return str(resolved)


def recorded_value(message: str, template: str) -> str:
    line = re.escape(template).replace(re.escape(ec.SHA256_PLACEHOLDER), f"({SHA256_PATTERN})")
    found = re.findall(rf"(?m)^\s*{line}\s*$", message)
    if len(found) != 1:
        raise TagMessageError(
            f"the tag message must hold exactly one line '{template}'; found {len(found)}"
        )
    return found[0]


def tag_message_lines(config: dict, values: dict) -> list[str]:
    lines = []
    for key, template in config["release"]["message_lines"].items():
        if values.get(key) is None:
            lines.append(
                f"{template.replace(ec.SHA256_PLACEHOLDER, '').rstrip()} {NOT_ON_THIS_MACHINE}"
            )
        else:
            lines.append(template.format(sha256=values[key]))
    return lines


def missing_values(config: dict, values: dict, required: list[str]) -> list[str]:
    optional = set(config["release"]["out_of_time_lines"]) - set(required)
    return [
        key
        for key in config["release"]["message_lines"]
        if values.get(key) is None and key not in optional
    ]


def assert_tag(repo_root: Path, config: dict, values: dict, required: list[str]) -> dict:
    tag = config["release"]["tag"]
    kind = guards.tag_kind(repo_root, tag)
    if kind is None:
        raise guards.MissingTagError(f"tag {tag} is not found in {repo_root}")
    if kind != "tag":
        raise guards.FrozenFileError(f"{tag} is a {kind}, not an annotated tag")
    missing = missing_values(config, values, required)
    if missing:
        raise TagMessageError(f"no value now for the tag lines {missing} ({NOT_ON_THIS_MACHINE})")
    message = lg.tag_message(repo_root, tag)
    problems, skipped = [], []
    for key, template in config["release"]["message_lines"].items():
        recorded = recorded_value(message, template)
        if values.get(key) is None:
            skipped.append(key)
        elif recorded != values[key]:
            problems.append(f"{key}: tag {recorded[:12]}, now {values[key][:12]}")
    if problems:
        raise TagMessageError(f"tag {tag} differs from the inputs now: {'; '.join(problems)}")
    return {
        "tag": tag,
        "tag_commit": lg.tag_commit(repo_root, tag),
        "values": dict(values),
        "lines_not_on_this_machine": skipped,
    }


def assert_clean_at_tag(repo_root: Path, release: dict) -> dict:
    state = primary_module.git_state(repo_root)
    guards.assert_clean(state)
    if state["head"] != release["tag_commit"]:
        raise HeadNotTaggedError(
            f"HEAD {state['head'][:12]} is not the commit of tag {release['tag']} "
            f"({release['tag_commit'][:12]})"
        )
    return state


def protected_folders(paths: ec.ExtensionPaths, config: dict) -> list[Path]:
    root = paths.repo_root
    folders = [root / name for name in config["paths"]["protected"]]
    folders += [
        paths.models_run_dir,
        paths.splits_dir,
        paths.features_dir,
        paths.fold_scores.parent,
        paths.labels.parent,
        paths.oot_run_dir,
        paths.oot_ledger.parent,
        paths.ledger_dir,
        root / "config",
    ]
    return folders


def assert_out_dir_free(out_dir: Path, folders: list[Path], must_exist: bool) -> None:
    for folder in folders:
        if lg.is_inside(out_dir, folder) or lg.is_inside(folder, out_dir):
            raise OutDirError(f"--out-dir {out_dir} overlaps {folder}")
    if must_exist and not out_dir.is_dir():
        raise OutDirError(f"--out-dir {out_dir} does not exist; nothing to resume")
    if not must_exist and out_dir.exists():
        raise OutDirError(f"--out-dir {out_dir} exists; a new run writes a new folder")


def assert_out_dir_allowed(out_dir: Path, folders: list[Path]) -> None:
    for folder in folders:
        if lg.is_inside(out_dir, folder) or lg.is_inside(folder, out_dir):
            raise OutDirError(f"--out-dir {out_dir} overlaps {folder}")


def package_dirs(out_dir: Path, config: dict, package: str) -> tuple[Path, Path]:
    final = Path(out_dir) / package
    return final, final.with_name(package + config["paths"]["partial_suffix"])


def done_markers(folder: Path, marker_name: str) -> list[Path]:
    if not Path(folder).is_dir():
        return []
    return sorted(Path(folder).rglob(marker_name))


def assert_package_dirs(
    paths: ec.ExtensionPaths, config: dict, package: str, resume: bool, marker_name: str
) -> dict:
    assert_out_dir_allowed(paths.out_dir, protected_folders(paths, config))
    final, partial = package_dirs(paths.out_dir, config, package)
    found = {"final": final, "partial": partial, "leftover_partial": None}
    if final.exists():
        raise OutDirError(f"{final} exists; the package has finished and is never written again")
    if resume:
        if not ec.is_refit(config, package):
            raise OutDirError(f"{package} cannot resume; only the refit packages can")
        assert_out_dir_free(partial, [], must_exist=True)
        return found
    if not partial.exists():
        return found
    if output_tables(partial, config, package):
        raise OutDirError(
            f"{partial} holds an output table; a repeat needs a new commit, a new tag and a "
            "logged decision"
        )
    if done_markers(partial, marker_name):
        raise OutDirError(f"{partial} holds finished units; resume the same run with --resume")
    return {**found, "leftover_partial": partial}


def remove_leftover_partial(found: dict) -> str | None:
    leftover = found["leftover_partial"]
    if leftover is None:
        return None
    shutil.rmtree(leftover)
    return str(leftover)


def assert_configured_out_dir(paths: ec.ExtensionPaths, config: dict) -> None:
    expected = paths.repo_root / config["paths"]["out_dir"]
    if paths.out_dir.resolve() != expected.resolve():
        raise OutDirError(f"a real run writes only to {expected}, not {paths.out_dir}")


def real_candidates(paths: ec.ExtensionPaths) -> list[Path]:
    return [
        paths.models_run_dir,
        paths.splits_dir,
        paths.features_dir,
        paths.fold_scores,
        paths.labels,
        paths.oot_run_dir,
        paths.oot_ledger,
        paths.out_dir,
        paths.ledger_dir,
    ]


def real_reasons(paths: ec.ExtensionPaths, config: dict, code_root: Path) -> list[str]:
    folders = [
        paths.repo_root / config["paths"]["real_data_dir"],
        Path(code_root) / config["paths"]["real_data_dir"],
    ]
    return [
        f"{path} is under {folder}"
        for path in real_candidates(paths)
        for folder in folders
        if lg.is_inside(path, folder)
    ]


def assert_real_allowed(paths: ec.ExtensionPaths, config: dict, run_real: bool, code_root) -> list:
    reasons = real_reasons(paths, config, code_root)
    if reasons and not run_real:
        raise RealDataError(f"real inputs need --run-real: {'; '.join(reasons[:SHOWN])}")
    return reasons


def assert_configured(paths: ec.ExtensionPaths, config: dict, values: dict, code_root) -> None:
    if paths.repo_root.resolve() != Path(code_root).resolve():
        raise OutDirError(f"a real run uses the configured paths of {code_root}")
    expected = ec.configured_paths(paths.repo_root, config, values, paths.out_dir)
    if paths != expected:
        raise OutDirError(f"a real run uses the configured paths {expected}, not {paths}")
    assert_configured_out_dir(paths, config)


def refusal_reason(path: Path | str, config: dict, repo_root: Path, allowed: set) -> str | None:
    absolute = Path(os.path.abspath(path))
    if absolute in allowed:
        return None
    refused = config["refused_reads"]
    for part in absolute.parts:
        for marker in refused["name_markers"]:
            if marker in part:
                return f"name marker {marker!r} in {part!r}"
    for suffix in refused["suffixes"]:
        if absolute.name.endswith(suffix):
            return f"suffix {suffix}"
    root = Path(os.path.abspath(repo_root))
    if absolute.is_relative_to(root):
        relative = absolute.relative_to(root).as_posix()
        for prefix in refused["folder_prefixes"]:
            if relative.startswith(prefix):
                return f"{relative} is under {prefix}*"
    return None


def assert_read_allowed(
    path: Path | str, config: dict, rules: dict, repo_root: Path, allowed: set | None = None
) -> None:
    guards.assert_input_allowed(path, rules)
    reason = refusal_reason(path, config, repo_root, allowed or set())
    if reason is not None:
        raise ForbiddenReadError(f"refused to open {path}: {reason}")


class ExtensionReadGuard(guards.ReadGuard):
    def __init__(self, config: dict, rules: dict, repo_root: Path, allowed: list | None = None):
        super().__init__(rules, [], allow_target_values=True)
        self.config = config
        self.repo_root = Path(repo_root)
        self.allowed = {Path(os.path.abspath(path)) for path in allowed or []}

    def check(self, source, columns) -> None:
        assert_read_allowed(source, self.config, self.rules, self.repo_root, self.allowed)
        super().check(source, columns)


def hash_file(path: Path, config: dict, rules: dict, repo_root: Path, allowed=None) -> str:
    assert_read_allowed(path, config, rules, repo_root, allowed)
    if not Path(path).is_file():
        raise InputHashError(f"{path} does not exist")
    return primary_module.file_sha256(path)


def read_manifest(run_dir: Path, runner: dict) -> dict:
    manifest = engine.read_json(Path(run_dir) / runner["files"]["manifest"])
    if not manifest.get("sessions"):
        raise RunRecordError(f"{run_dir} has no run manifest")
    return manifest


def assert_manifest(manifest: dict, mode: str, units: int) -> dict:
    sessions = manifest["sessions"]
    modes = {session.get("out_of_time", {}).get("mode") for session in sessions}
    if modes != {mode}:
        raise RunRecordError(
            f"the manifest sessions are of modes {sorted(map(str, modes))}, not {mode}"
        )
    if manifest.get("status") != engine.FINISHED:
        raise RunRecordError(f"the run status is {manifest.get('status')!r}, not finished")
    last = sessions[-1]
    if last.get("units_failed"):
        raise RunRecordError(f"{last.get('units_failed')} units failed in the last session")
    return {"sessions": len(sessions), "status": manifest["status"], "units": units}


def assert_manifest_ledger(manifest: dict, ledger_sha256: str) -> None:
    named = {session["out_of_time"].get("ledger_sha256") for session in manifest["sessions"]}
    if named != {ledger_sha256}:
        raise RunRecordError("the manifest sessions name another ledger")


def checksum_lines(path: Path) -> list[tuple[str, str]]:
    if not Path(path).is_file():
        raise ChecksumError(f"{path} is missing; the run did not finish")
    lines = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        digest, separator, name = line.partition("  ")
        if not separator or not name or not ec.SHA256.match(digest):
            raise ChecksumError(f"{Path(path).name} line {number} is malformed: {line!r}")
        lines.append((name, digest))
    return lines


def assert_checksums(folder: Path, checksum_name: str, needed: list[str]) -> dict:
    path = Path(folder) / checksum_name
    lines = checksum_lines(path)
    listed = dict(lines)
    problems = [
        name
        for name, digest in lines
        if not (Path(folder) / name).is_file()
        or primary_module.file_sha256(Path(folder) / name) != digest
    ]
    missing = [name for name in needed if name not in listed]
    if problems or missing:
        shown = (problems + missing)[:SHOWN]
        raise ChecksumError(
            f"{len(problems)} files differ from the list, {len(missing)} not listed: {shown}"
        )
    return {
        "files": len(lines),
        "sha256": primary_module.file_sha256(path),
        "lines": [f"{name} {digest}" for name, digest in lines],
    }


def ledger_name(config: dict, package: str, machine: str, attempt: int) -> str:
    return config["paths"]["ledger_name"].format(
        tag=config["release"]["tag"], package=package, machine=machine, attempt=attempt
    )


def attempt_ledgers(ledger_dir: Path, config: dict, package: str, machine: str) -> list[Path]:
    if not Path(ledger_dir).is_dir():
        return []
    prefix = ledger_name(config, package, machine, 0).rsplit("__", 1)[0] + "__"
    found = []
    for path in Path(ledger_dir).glob(f"{prefix}*.json"):
        match = ATTEMPT.search(path.name)
        if match and path.name == f"{prefix}{match.group(1)}.json":
            found.append((int(match.group(1)), path))
    return [path for _, path in sorted(found)]


def output_tables(folder: Path, config: dict, package: str) -> list[Path]:
    names = list(config["outputs"][package].values())
    return [Path(folder) / name for name in names if (Path(folder) / name).exists()]


def attempt_wrote_a_table(record: dict, repo_root: Path, config: dict, package: str) -> bool:
    out_dir = Path(repo_root) / record.get("out_dir", "")
    final, partial = package_dirs(out_dir, config, package)
    return final.exists() or bool(output_tables(partial, config, package))


def new_attempt(paths: ec.ExtensionPaths, config: dict, package: str, machine: str) -> dict:
    earlier = attempt_ledgers(paths.ledger_dir, config, package, machine)
    void = []
    for path in earlier:
        record = json.loads(path.read_text(encoding="utf-8"))
        if attempt_wrote_a_table(record, paths.repo_root, config, package):
            raise FailurePolicyError(
                f"{path.name}: that attempt wrote an output table; a repeat needs a new commit, "
                "a new tag and a logged decision"
            )
        void.append(path.name)
    attempt = len(earlier) + 1
    return {
        "attempt": attempt,
        "void_attempts": void,
        "path": paths.ledger_dir / ledger_name(config, package, machine, attempt),
    }


def write_ledger(path: Path, record: dict) -> str:
    if path.exists():
        raise LedgerError(f"the ledger {path} exists; a second run is refused")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json_bytes(record)
    temporary = path.with_name(path.name + TEMPORARY_SUFFIX)
    with open(temporary, "xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    path.chmod(READ_ONLY)
    return sha256_bytes(data)


def ledger_record(
    paths: ec.ExtensionPaths,
    config: dict,
    package: str,
    machine: str,
    release: dict,
    state: dict,
    attempt: dict,
    workers: int,
    extra: dict,
) -> dict:
    return {
        "tag": release["tag"],
        "tag_commit": release["tag_commit"],
        "git_head": state["head"],
        "git_dirty": state["dirty"],
        "values": release["values"],
        "lines_not_on_this_machine": release["lines_not_on_this_machine"],
        "package": package,
        **machine_record(machine),
        "attempt": attempt["attempt"],
        "void_attempts": attempt["void_attempts"],
        "workers": int(workers),
        "out_dir": display_path(paths.out_dir, paths.repo_root),
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": config["ledger"]["written"],
        "versions": engine.package_versions(),
        **extra,
    }


def ledger_for_resume(
    paths: ec.ExtensionPaths, config: dict, package: str, machine: str, recorded: str | None
) -> Path:
    for path in reversed(attempt_ledgers(paths.ledger_dir, config, package, machine)):
        if recorded is not None and primary_module.file_sha256(path) == recorded:
            return path
    raise LedgerError(f"no ledger of {package} on {machine} matches the run manifest; no resume")


def remove_written(paths_written: list[Path]) -> None:
    for path in paths_written:
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink()


def make_read_only(folder: Path) -> list[str]:
    changed = []
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file():
            path.chmod(READ_ONLY)
            changed.append(path.relative_to(folder).as_posix())
    return changed
