from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rivwq.matching import primary as primary_module
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_config as oc
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes

SHA256_PATTERN = "[0-9a-f]{64}"
READ_ONLY = 0o444
TEMPORARY_SUFFIX = ".tmp"
SHOWN = lsg.SHOWN


class HeadNotTaggedError(guards.GuardError):
    pass


class TagMessageError(guards.GuardError):
    pass


class InputHashError(guards.GuardError):
    pass


class OutDirError(guards.GuardError):
    pass


class LedgerError(guards.GuardError):
    pass


class FailurePolicyError(guards.GuardError):
    pass


class FrozenBoError(guards.GuardError):
    pass


class RealDataError(guards.GuardError):
    pass


@dataclass(frozen=True)
class RunPaths:
    repo_root: Path
    config_path: Path
    allow_config_path: Path
    allow_root: Path
    scenarios_config_path: Path
    rating_config_path: Path
    usgs_tidy_dir: Path
    models_run_dir: Path
    rating_final_dir: Path
    rating_rehearsal_dir: Path
    labels_path: Path
    ledger_dir: Path
    out_dir: Path
    sibling_table: Path


def configured_paths(repo_root: Path, config: dict, out_dir: Path | None = None) -> RunPaths:
    inputs = oc.read_yaml(repo_root / oc.INPUTS_NAME)
    usgs = inputs["patterns"]["usgs_tidy"]["path"].split("/{site_no}")[0]
    return RunPaths(
        repo_root,
        repo_root / oc.CONFIG_NAME,
        repo_root / oc.INPUTS_NAME,
        repo_root,
        repo_root / oc.SCENARIOS_NAME,
        repo_root / oc.RATING_NAME,
        repo_root / usgs,
        repo_root / config["frozen_bo"]["dir"],
        repo_root / config["rating"]["final"]["dir"],
        repo_root / config["rating"]["rehearsal"]["dir"],
        repo_root / config["labels"]["path"],
        repo_root / config["paths"]["ledger_dir"],
        out_dir if out_dir is not None else repo_root / config["paths"]["out_dir"],
        repo_root / config["inputs"]["sibling_table"],
    )


def allow_list(paths: RunPaths) -> oal.AllowList:
    config = oc.read_yaml(paths.allow_config_path)
    return oal.AllowList.from_config(config, paths.allow_root, paths.allow_config_path)


def allowed_entries(paths: RunPaths) -> list[dict]:
    config = oc.read_yaml(paths.allow_config_path)
    return [
        {**entry, "absolute": Path(os.path.abspath(paths.allow_root / entry["path"]))}
        for entry in config["allowed"]
        if entry.get("sha256")
    ]


def sealed_table_path(paths: RunPaths) -> Path:
    for entry in allowed_entries(paths):
        if entry["name"] == oc.SEALED_NAME:
            return entry["absolute"]
    raise InputHashError(f"the allow-list has no entry {oc.SEALED_NAME}")


def entries_of(paths: RunPaths, source: str) -> list[dict]:
    return [entry for entry in allowed_entries(paths) if entry["name"].startswith(f"{source}_")]


def file_sha256(path: Path) -> str:
    return primary_module.file_sha256(path)


def check_allowed_hashes(paths: RunPaths) -> dict[str, str]:
    found, problems = {}, []
    for entry in allowed_entries(paths):
        path = entry["absolute"]
        if not path.is_file():
            problems.append(f"{entry['path']} does not exist")
            continue
        digest = file_sha256(path)
        found[entry["name"]] = digest
        if digest != entry["sha256"]:
            problems.append(f"{entry['path']} sha256 {digest[:12]} differs from the allow-list")
    if problems:
        raise InputHashError(
            f"{len(problems)} allow-listed inputs fail: {'; '.join(problems[:SHOWN])}"
        )
    return found


def rating_hashes(paths: RunPaths, expected: dict, mode: str) -> dict[str, str]:
    folder = paths.rating_final_dir if mode == oc.FINAL else paths.rating_rehearsal_dir
    recorded = expected["rating"][mode]
    found, problems = {}, []
    for name, expected in recorded.items():
        path = folder / name
        if not path.is_file():
            problems.append(f"{path} does not exist")
            continue
        found[name] = file_sha256(path)
        if found[name] != expected:
            problems.append(f"{path} sha256 {found[name][:12]} differs from the config")
    if problems:
        raise InputHashError(f"rating {mode} files fail: {'; '.join(problems)}")
    return found


def labels_hash(paths: RunPaths, expected: dict) -> str:
    if not paths.labels_path.is_file():
        raise InputHashError(f"{paths.labels_path} does not exist")
    found = file_sha256(paths.labels_path)
    if found != expected["labels_sha256"]:
        raise InputHashError(f"{paths.labels_path} sha256 {found[:12]} differs from the config")
    return found


def frozen_units(inputs: dict, config: dict) -> list:
    units = [unit for learner in config["learners"] for unit in rp.frozen_bo_units(inputs, learner)]
    chosen = [unit for unit in units if unit.feature_set in config["feature_sets"]]
    if len(chosen) != config["frozen_bo"]["units"]:
        raise FrozenBoError(
            f"{len(chosen)} frozen BO units in the plan, config {config['frozen_bo']['units']}"
        )
    return chosen


def frozen_bo_check(paths: RunPaths, inputs: dict, config: dict, expected_rows: dict) -> dict:
    runner = inputs["runner"]
    units = frozen_units(inputs, config)
    try:
        lines, summaries = lsg.hash_units(
            paths.models_run_dir, runner, units, "hashing frozen BO units"
        )
    except guards.GuardError as error:
        raise FrozenBoError(str(error)) from error
    expected = expected_rows
    wrong = [
        f"{unit.unit_id}: rows_used {summaries[unit.unit_id].get('rows_used')}"
        for unit in units
        if summaries[unit.unit_id].get("rows_used") != expected[unit.target]
    ]
    if wrong:
        raise FrozenBoError(f"{len(wrong)} frozen BO units differ: {'; '.join(wrong[:SHOWN])}")
    best = runner["files"]["bo_best_hyperparameters"]
    entries = {}
    for unit in units:
        unit_dir = engine.unit_directory(paths.models_run_dir, runner, unit.unit_id)
        marker = lsg.read_json(unit_dir / runner["files"]["done_marker"])
        entries[unit.unit_id] = {"path": str(unit_dir / best), "sha256": marker["files"][best]}
    return {
        "digest": lsg.digest(lines),
        "files": len(lines),
        "units": len(units),
        "entries": entries,
    }


def current_values(
    paths: RunPaths, config: dict, sealed_sha256: str, digest: str, rating: dict
) -> dict:
    return {
        "config": file_sha256(paths.config_path),
        "inputs_config": file_sha256(paths.allow_config_path),
        "scenarios_config": file_sha256(paths.scenarios_config_path),
        "rating_config": file_sha256(paths.rating_config_path),
        "sealed_table": sealed_sha256,
        "frozen_bo_digest": digest,
        "rating_A": rating[oc.RATING_FILES[0]],
        "rating_B": rating[oc.RATING_FILES[1]],
        "rating_status": rating[oc.RATING_FILES[2]],
    }


def recorded_value(message: str, template: str) -> str:
    line = re.escape(template).replace(re.escape("{sha256}"), f"({SHA256_PATTERN})")
    found = re.findall(rf"(?m)^\s*{line}\s*$", message)
    if len(found) != 1:
        raise TagMessageError(
            f"the tag message must hold exactly one line '{template}'; found {len(found)}"
        )
    return found[0]


def tag_message_lines(config: dict, values: dict) -> list[str]:
    templates = config["release"]["message_lines"]
    return [templates[key].format(sha256=values[key]) for key in templates]


def assert_tag(repo_root: Path, config: dict, values: dict) -> dict:
    tag = config["release"]["tag"]
    kind = guards.tag_kind(repo_root, tag)
    if kind is None:
        raise guards.MissingTagError(f"tag {tag} is not found in {repo_root}")
    if kind != "tag":
        raise guards.FrozenFileError(f"{tag} is a {kind}, not an annotated tag")
    message = lg.tag_message(repo_root, tag)
    problems = []
    for key, template in config["release"]["message_lines"].items():
        recorded = recorded_value(message, template)
        if recorded != values[key]:
            problems.append(f"{key}: tag {recorded[:12]}, now {values[key][:12]}")
    if problems:
        raise TagMessageError(f"tag {tag} differs from the inputs now: {'; '.join(problems)}")
    return {"tag": tag, "tag_commit": lg.tag_commit(repo_root, tag), "values": values}


def assert_clean_at_tag(repo_root: Path, release: dict) -> dict:
    state = primary_module.git_state(repo_root)
    guards.assert_clean(state)
    if state["head"] != release["tag_commit"]:
        raise HeadNotTaggedError(
            f"HEAD {state['head'][:12]} is not the commit of tag {release['tag']} "
            f"({release['tag_commit'][:12]})"
        )
    return state


def protected_folders(paths: RunPaths, config: dict) -> list[Path]:
    root = paths.repo_root
    folders = [root / name for name in config["paths"]["protected"]]
    folders += [
        paths.models_run_dir,
        paths.rating_final_dir,
        paths.rating_rehearsal_dir,
        paths.labels_path.parent,
        paths.usgs_tidy_dir,
        paths.sibling_table.parent,
        sealed_table_path(paths).parent,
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


def assert_configured_out_dir(paths: RunPaths, config: dict, key: str) -> None:
    expected = paths.repo_root / config["paths"][key]
    if paths.out_dir.resolve() != expected.resolve():
        raise OutDirError(f"a real run writes only to {expected}, not {paths.out_dir}")


def ledger_path(paths: RunPaths, config: dict, tag: str | None = None) -> Path:
    name = config["ledger"]["name"].format(tag=tag or config["release"]["tag"])
    return paths.ledger_dir / name


def prediction_files(out_dir: Path, runner: dict, config: dict) -> list[Path]:
    units_dir = Path(out_dir) / runner["files"]["units_dir"]
    if not units_dir.is_dir():
        return []
    return sorted(units_dir.glob(f"*/{config['outputs']['unit_predictions']}"))


def other_ledgers(paths: RunPaths, config: dict) -> list[Path]:
    if not paths.ledger_dir.is_dir():
        return []
    own = ledger_path(paths, config)
    return sorted(path for path in paths.ledger_dir.glob("*.json") if path != own)


def assert_failure_policy(paths: RunPaths, config: dict, runner: dict) -> None:
    void = set(config["failure_policy"]["void_tags"])
    for path in other_ledgers(paths, config):
        record = json.loads(path.read_text(encoding="utf-8"))
        tag = record.get("tag")
        if tag not in void:
            raise FailurePolicyError(
                f"{path} records a run at tag {tag!r} that is not listed as void"
            )
        out_dir = paths.repo_root / record.get("out_dir", "")
        if prediction_files(out_dir, runner, config):
            raise FailurePolicyError(
                f"the run at tag {tag} wrote prediction files in {out_dir}; no repeat is allowed"
            )


def ledger_record(paths: RunPaths, config: dict, release: dict, state: dict, extra: dict) -> dict:
    return {
        "tag": release["tag"],
        "tag_commit": release["tag_commit"],
        "git_head": state["head"],
        "git_dirty": state["dirty"],
        "values": release["values"],
        "run_id": config["paths"]["out_dir"].split("/")[-1],
        "out_dir": display_path(paths.out_dir, paths.repo_root),
        "started_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rule": config["ledger"]["written"],
        **extra,
    }


def display_path(path: Path, repo_root: Path) -> str:
    resolved, root = Path(path).resolve(), Path(repo_root).resolve()
    if resolved.is_relative_to(root):
        return str(resolved.relative_to(root))
    return str(resolved)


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


def assert_new_run(paths: RunPaths, config: dict) -> None:
    ledger = ledger_path(paths, config)
    if ledger.exists():
        raise LedgerError(
            f"the ledger {ledger} exists; a second run is refused (resume needs --resume)"
        )


def ledger_for_resume(paths: RunPaths, config: dict, recorded_sha256: str | None) -> str:
    ledger = ledger_path(paths, config)
    if not ledger.is_file():
        raise LedgerError(f"no ledger {ledger}; nothing to resume")
    found = file_sha256(ledger)
    if recorded_sha256 is None or found != recorded_sha256:
        raise LedgerError(f"the ledger {ledger} differs from the manifest of the run")
    return found


def permit(paths: RunPaths, config: dict, ledger_sha256: str) -> oal.SealedPermit:
    ledger = ledger_path(paths, config)
    if not ledger.is_file():
        raise LedgerError("the permit is built only after the ledger is written")
    return oal.SealedPermit(ledger, ledger_sha256, allow_list(paths).config_sha256())


def plain_usgs_files(paths: RunPaths, config: dict, covariates: dict) -> list[Path]:
    files = []
    for site_no in oc.stations(config):
        for year in config["inputs"]["plain_usgs_years"]:
            name = covariates["tidy_file_pattern"].format(site_no=site_no, year=year)
            path = paths.usgs_tidy_dir / site_no / name
            if path.is_file():
                files.append(path)
    return files


def path_checks(paths: RunPaths, config: dict, rules: dict, covariates: dict) -> dict:
    allow = allow_list(paths)
    allowed = [entry["absolute"] for entry in allowed_entries(paths)]
    for path in allowed:
        allow.check_path(path)
    not_refused = []
    for path in allowed:
        try:
            guards.assert_input_allowed(path, rules)
        except guards.ForbiddenInputError:
            continue
        not_refused.append(str(path))
    if not_refused:
        raise guards.GuardError(f"the runner guard does not refuse {not_refused[:SHOWN]}")
    plain = plain_usgs_files(paths, config, covariates)
    for path in plain:
        guards.assert_input_allowed(path, rules)
    return {"allowed_checked": len(allowed), "plain_checked": len(plain), "plain_files": plain}
