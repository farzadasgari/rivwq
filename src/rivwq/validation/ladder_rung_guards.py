from __future__ import annotations

import json
import re
from pathlib import Path

from rivwq.matching import primary as primary_module
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation.runner_jobs import sha256_bytes
from rivwq.validation.runner_unit import Unit

SHA256_PATTERN = "[0-9a-f]{64}"
SHOWN = 5


class HeadNotTaggedError(guards.GuardError):
    pass


class ConfigHashError(guards.GuardError):
    pass


class RunDirError(guards.GuardError):
    pass


class ModelsRunError(guards.GuardError):
    pass


class FrozenBoError(guards.GuardError):
    pass


class HeadlineRowsError(guards.GuardError):
    pass


def config_sha256(repo_root: Path, rung: dict) -> str:
    return primary_module.file_sha256(repo_root / rung["release"]["config_path"])


def tag_message(repo_root: Path, tag: str) -> str:
    shown = guards.git(repo_root, "cat-file", "-p", f"refs/tags/{tag}")
    if shown.returncode != 0:
        raise guards.MissingTagError(f"tag {tag} cannot be read: {shown.stderr.decode().strip()}")
    return shown.stdout.decode().partition("\n\n")[2]


def recorded_config_sha256(message: str, rung: dict) -> str:
    line = re.escape(rung["release"]["message_line"]).replace(
        re.escape("{sha256}"), f"({SHA256_PATTERN})"
    )
    found = re.findall(rf"(?m)^\s*{line}\s*$", message)
    if len(found) != 1:
        raise ConfigHashError(
            f"the tag message must hold exactly one line "
            f"'{rung['release']['message_line']}'; found {len(found)}"
        )
    return found[0]


def tag_commit(repo_root: Path, tag: str) -> str:
    shown = guards.git(repo_root, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}")
    if shown.returncode != 0:
        raise guards.MissingTagError(f"tag {tag} has no commit")
    return shown.stdout.decode().strip()


def assert_release(repo_root: Path, rung: dict, git_state: dict) -> dict:
    tag = rung["release"]["tag"]
    kind = guards.tag_kind(repo_root, tag)
    if kind is None:
        raise guards.MissingTagError(f"tag {tag} is not found in {repo_root}; tag the rung first")
    if kind != "tag":
        raise guards.FrozenFileError(f"{tag} is a {kind}, not an annotated tag")
    guards.assert_clean(git_state)
    commit = tag_commit(repo_root, tag)
    if git_state["head"] != commit:
        raise HeadNotTaggedError(
            f"HEAD {git_state['head'][:12]} is not the commit of tag {tag} ({commit[:12]})"
        )
    recorded = recorded_config_sha256(tag_message(repo_root, tag), rung)
    current = config_sha256(repo_root, rung)
    if recorded != current:
        raise ConfigHashError(
            f"{rung['release']['config_path']} sha256 {current[:12]} differs from the value "
            f"{recorded[:12]} recorded in tag {tag}"
        )
    return {
        "tag": tag,
        "tag_commit": commit,
        "head": git_state["head"],
        "dirty": git_state["dirty"],
        "config_path": rung["release"]["config_path"],
        "config_sha256": current,
        "recorded_sha256": recorded,
    }


def is_inside(path: Path, folder: Path) -> bool:
    resolved, base = Path(path).resolve(), Path(folder).resolve()
    return resolved == base or base in resolved.parents


def assert_run_dir_allowed(run_dir: Path, models_run_dir: Path | None, rung: dict) -> None:
    source_id = rung["hyperparameter_source"]["run_id"]
    if run_dir.name == source_id:
        raise RunDirError(f"the rung must not use the run id {source_id}")
    if models_run_dir is None:
        return
    if is_inside(run_dir, models_run_dir) or is_inside(models_run_dir, run_dir):
        raise RunDirError(f"{run_dir} and the source run {models_run_dir} overlap")


def assert_real_run_dir(repo_root: Path, out_dir: Path, run_id: str, rung: dict) -> None:
    expected = repo_root / rung["run_dir_pattern"].format(
        runs_dir=rung["runs_dir"], run_id=rung["run_id"]
    )
    run_dir = out_dir / run_id
    if run_dir.resolve() != expected.resolve():
        raise RunDirError(f"a real rung run writes only to {expected}, not {run_dir}")


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def check_models_run(models_run_dir: Path, rung: dict, settings: dict) -> dict:
    files = settings["files"]
    source_id = rung["hyperparameter_source"]["run_id"]
    manifest = read_json(models_run_dir / files["manifest"])
    progress = read_json(models_run_dir / files["progress"])
    problems = []
    if manifest.get("run_id") != source_id:
        problems.append(f"manifest run id {manifest.get('run_id')!r} is not {source_id!r}")
    if progress.get("status") != engine.FINISHED:
        problems.append(f"progress status {progress.get('status')!r} is not finished")
    if problems:
        raise ModelsRunError(f"{models_run_dir}: {'; '.join(problems)}")
    return {
        "run_id": manifest["run_id"],
        "plan_hash": manifest.get("plan_hash"),
        "status": progress["status"],
        "units_done": progress.get("units_done"),
        "units_total": progress.get("units_total"),
    }


def marked_summary(unit_dir: Path, unit_id: str, settings: dict) -> tuple[dict, dict]:
    files = settings["files"]
    marker_path = unit_dir / files["done_marker"]
    if not marker_path.exists():
        raise LookupError(f"{unit_id}: no done marker")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        digest = marker["files"][files["summary"]]
    except (OSError, ValueError, KeyError) as error:
        raise LookupError(f"{unit_id}: bad done marker ({error!r})") from error
    if marker.get("unit_id") != unit_id:
        raise LookupError(f"{unit_id}: marker names {marker.get('unit_id')!r}")
    summary_path = unit_dir / files["summary"]
    if not summary_path.exists():
        raise LookupError(f"{unit_id}: summary is missing")
    data = summary_path.read_bytes()
    if sha256_bytes(data) != digest:
        raise LookupError(f"{unit_id}: summary hash differs from the marker")
    return marker, json.loads(data)


def bo_targets(rung: dict, units: list[Unit]) -> dict[str, str]:
    return {
        lp.frozen_bo_id(rung, unit.target, unit.learner, unit.feature_set): unit.target
        for unit in units
    }


def best_payload(path: Path, best_key: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get(best_key), dict):
        raise LookupError(f"{path.name} holds no {best_key}")
    return payload


def frozen_bo_entry(
    models_run_dir: Path, bo_id: str, target: str, rung: dict, settings: dict, verify_hashes: bool
) -> dict:
    files = settings["files"]
    unit_dir = engine.unit_directory(models_run_dir, settings, bo_id)
    marker, summary = marked_summary(unit_dir, bo_id, settings)
    needed = {files["bo_best_hyperparameters"], files["bo_trial_log"], files["summary"]}
    missing = sorted(needed - set(marker["files"]))
    if missing:
        raise LookupError(f"{bo_id}: marker lists no {missing}")
    expected_rows = rung["expected_test_rows"][target]
    if summary.get("rows_used") != expected_rows:
        raise LookupError(f"{bo_id}: rows_used {summary.get('rows_used')} is not {expected_rows}")
    split = lp.split_file_name(rung, target)
    if summary.get("split_files") != [split]:
        raise LookupError(f"{bo_id}: split files {summary.get('split_files')} are not [{split}]")
    best_path = unit_dir / files["bo_best_hyperparameters"]
    if verify_hashes:
        if engine.verify_unit(unit_dir, settings) is None:
            raise LookupError(f"{bo_id}: a file differs from its done-marker hash")
        best_payload(best_path, rung["hyperparameter_source"]["best_key"])
    return {
        "path": str(best_path),
        "sha256": marker["files"][files["bo_best_hyperparameters"]],
        "rows_used": summary["rows_used"],
        "hashes_verified": verify_hashes,
    }


def frozen_bo_sources(
    models_run_dir: Path, rung: dict, units: list[Unit], settings: dict, verify_hashes: bool = True
) -> dict[str, dict]:
    sources, problems = {}, []
    for bo_id, target in sorted(bo_targets(rung, units).items()):
        try:
            sources[bo_id] = frozen_bo_entry(
                models_run_dir, bo_id, target, rung, settings, verify_hashes
            )
        except (LookupError, OSError, ValueError) as error:
            problems.append(str(error))
    if problems:
        raise FrozenBoError(
            f"{len(problems)} of {len(sources) + len(problems)} frozen BO units fail: "
            f"{'; '.join(problems[:SHOWN])}"
        )
    return sources


def headline_rows(
    models_run_dir: Path, rung: dict, units: list[Unit], settings: dict
) -> dict[str, dict[str, dict[str, int]]]:
    result: dict[str, dict[str, dict[str, int]]] = {}
    problems = []
    for unit in units:
        refit_id = lp.headline_refit_id(
            rung, unit.target, unit.learner, unit.feature_set, unit.fold
        )
        unit_dir = engine.unit_directory(models_run_dir, settings, refit_id)
        try:
            _, summary = marked_summary(unit_dir, refit_id, settings)
        except (LookupError, OSError, ValueError) as error:
            problems.append(str(error))
            continue
        counts = {"train_rows": summary["train_rows"], "test_rows": summary["test_rows"]}
        known = result.setdefault(unit.target, {}).setdefault(unit.fold, counts)
        if known != counts:
            problems.append(f"{refit_id}: rows {counts} differ from other sets {known}")
    for target, expected in rung["expected_test_rows"].items():
        total = sum(entry["test_rows"] for entry in result.get(target, {}).values())
        if total != expected:
            problems.append(f"{target}: headline test rows {total}, config expects {expected}")
    if problems:
        raise HeadlineRowsError(
            f"{len(problems)} problems in the headline refit rows: {'; '.join(problems[:SHOWN])}"
        )
    return result
