from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TextIO

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from rivwq.matching import primary as primary_module
from rivwq.validation import budget, scoring
from rivwq.validation import covariates_overpass as cov
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_config as oc
from rivwq.validation import oot_job as oj
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_test_rows as otr
from rivwq.validation import rating_baseline as rb
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_memory as rmem
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_jobs import StopRunError, json_bytes, sha256_bytes

CODE_ROOT = rp.REPO_ROOT
FINAL = oj.FINAL
REHEARSAL = oj.REHEARSAL
FINAL_RUN_TEXT = "out-of-time run"
TYPE_CHECKS = {
    "string": lambda kind: pa.types.is_string(kind) or pa.types.is_large_string(kind),
    "timestamp": pa.types.is_timestamp,
    "floating": pa.types.is_floating,
}
STOPS = (
    guards.GuardError,
    oc.OotConfigError,
    oal.AllowListError,
    md.RealTablesError,
    rb.RatingConfigError,
    otr.TestRowsError,
    StopRunError,
    FileNotFoundError,
)


class SchemaError(guards.GuardError):
    pass


class RunNotFinishedError(guards.GuardError):
    pass


@dataclass(frozen=True)
class Context:
    paths: ol.RunPaths
    sources: rd.Sources
    inputs: dict
    config: dict
    run_real: bool
    workers: dict[str, int]
    show_progress: bool = True
    memory_reader: Callable[[], int] | None = None
    progress_stream: TextIO | None = None
    expected: dict | None = None

    def expect(self) -> dict:
        return self.expected if self.expected is not None else oc.expectations(self.config)


def load_all(code_root: Path = CODE_ROOT) -> tuple[dict, dict]:
    return rp.load_inputs(code_root), oc.load_config(code_root / oc.CONFIG_NAME)


def splits_dir(repo_root: Path, config: dict) -> Path:
    rating = rb.load_config(CODE_ROOT / config["rating"]["config"])
    return repo_root / rating["training_rows"]["splits_dir"]


def real_reasons(context: Context) -> list[str]:
    paths, config = context.paths, context.config
    data_dir = paths.repo_root / config["paths"]["real_data_dir"]
    candidates = [
        paths.out_dir,
        paths.models_run_dir,
        paths.rating_final_dir,
        paths.rating_rehearsal_dir,
        paths.labels_path,
        paths.usgs_tidy_dir,
        paths.ledger_dir,
        paths.sibling_table,
        context.sources.modelling_table,
        context.sources.covariates_table,
        context.sources.tidy_dir,
        context.sources.splits_dir,
        *[entry["absolute"] for entry in ol.allowed_entries(paths)],
    ]
    data_dirs = [data_dir, CODE_ROOT / config["paths"]["real_data_dir"]]
    reasons = [
        f"{path} is under {folder}"
        for path in candidates
        for folder in data_dirs
        if lg.is_inside(path, folder)
    ]
    reason = md.real_tables_reason(context.sources, CODE_ROOT)
    if reason is not None:
        reasons.append(reason)
    return reasons


def assert_real_allowed(context: Context) -> list[str]:
    reasons = real_reasons(context)
    if reasons and not context.run_real:
        raise ol.RealDataError(f"real inputs need --run-real: {'; '.join(reasons[: ol.SHOWN])}")
    return reasons


def assert_configured(context: Context, out_key: str) -> None:
    paths, config = context.paths, context.config
    if paths.repo_root.resolve() != CODE_ROOT.resolve():
        raise ol.OutDirError(f"a real run uses the configured paths of {CODE_ROOT}")
    expected = ol.configured_paths(
        paths.repo_root, config, paths.repo_root / config["paths"][out_key]
    )
    if paths != expected:
        raise ol.OutDirError(f"a real run uses the configured paths {expected}, not {paths}")
    if context.expect() != oc.expectations(config):
        raise ol.RealDataError("a real run uses the expected values of the config")
    if context.sources.splits_dir.resolve() != splits_dir(paths.repo_root, config).resolve():
        raise ol.OutDirError(
            f"a real run uses the configured splits dir, not {context.sources.splits_dir}"
        )


def plan_lines(inputs: dict, config: dict) -> list[str]:
    units, _, _ = oj.plan_units(inputs, config)
    kinds = pd.Series([unit.kind for unit in units]).value_counts().sort_index().to_dict()
    lines = [
        f"out-of-time config {oc.CONFIG_NAME}, tag {config['release']['tag']}",
        f"units: {len(units)} ({', '.join(f'{kind} {count}' for kind, count in kinds.items())}), "
        f"fits {sum(unit.fits for unit in units)}",
        f"allow-listed files: {1 + len(config['inputs']['tidy_entries'])} "
        f"({len(oc.stations(config))} stations)",
        yaml.safe_dump(config, sort_keys=False).rstrip(),
        "plan only: no data read",
    ]
    return lines


def schema_check(path: Path, config: dict, rules: dict, reader: Callable = pq.read_schema) -> dict:
    guards.assert_input_allowed(path, rules)
    schema = reader(path)
    found = {name: schema.field(name).type for name in schema.names}
    problems = []
    for name, family in config["inputs"]["schema_columns"].items():
        if name not in found:
            problems.append(f"{name} is missing")
        elif not TYPE_CHECKS[family](found[name]):
            problems.append(f"{name} is {found[name]}, expected {family}")
    if problems:
        raise SchemaError(f"{path}: {'; '.join(problems)}")
    return {name: str(found[name]) for name in config["inputs"]["schema_columns"]}


def hash_file_state(config: dict) -> dict:
    path = Path(config["inputs"]["hash_file"])
    if not path.is_file():
        return {"path": str(path), "present": False, "problems": []}
    problems = oc.hash_file_problems(config, path)
    if problems:
        raise ol.InputHashError("; ".join(problems))
    return {"path": str(path), "present": True, "problems": []}


def hash_file_text(state: dict) -> str:
    found = "equal to the config" if state["present"] else "not present here"
    return f"OK hash file {state['path']}: {found}"


def check_only(context: Context, schema_reader: Callable = pq.read_schema) -> dict:
    paths, inputs, config = context.paths, context.inputs, context.config
    runner = inputs["runner"]
    oc.assert_config(config, CODE_ROOT)
    assert_real_allowed(context)
    hash_file = hash_file_state(config)
    allowed = ol.check_allowed_hashes(paths)
    checked = ol.path_checks(paths, config, runner["forbidden_inputs"], cov.load_config())
    plain = {str(path): ol.file_sha256(path) for path in checked["plain_files"]}
    frozen = ol.frozen_bo_check(paths, inputs, config, context.expect()["rows_used"])
    rating = {
        mode: ol.rating_hashes(paths, context.expect(), mode) for mode in (oc.FINAL, oc.REHEARSAL)
    }
    labels = ol.labels_hash(paths, context.expect())
    ledger = ol.ledger_path(paths, config)
    ol.assert_new_run(paths, config)
    ol.assert_failure_policy(paths, config, runner)
    ol.assert_out_dir_free(paths.out_dir, ol.protected_folders(paths, config), must_exist=False)
    schema = schema_check(paths.sibling_table, config, runner["forbidden_inputs"], schema_reader)
    lines = [f"allowed {name} {digest}" for name, digest in allowed.items()]
    lines += [f"plain {name} {digest}" for name, digest in plain.items()]
    lines += [
        f"rating {mode} {name} {digest}" for mode in rating for name, digest in rating[mode].items()
    ]
    lines += [f"labels {labels}", f"frozen_bo_digest {frozen['digest']}"]
    state = primary_module.git_state(paths.repo_root)
    return {
        "git_head": state["head"],
        "git_dirty": state["dirty"],
        "hash_file": hash_file,
        "allowed_files": len(allowed),
        "plain_files": len(plain),
        "paths_checked": {key: value for key, value in checked.items() if key != "plain_files"},
        "frozen_bo": {key: value for key, value in frozen.items() if key != "entries"},
        "rating": rating,
        "labels_sha256": labels,
        "ledger": {"path": str(ledger), "exists": False},
        "out_dir": {"path": str(paths.out_dir), "exists": False},
        "schema": schema,
        "digest_lines": len(lines),
        "digest": lsg.digest(lines),
        "tag_message_lines": ol.tag_message_lines(
            config,
            ol.current_values(
                paths, config, allowed[oc.SEALED_NAME], frozen["digest"], rating[oc.FINAL]
            ),
        ),
    }


def check_lines(summary: dict) -> list[str]:
    frozen = summary["frozen_bo"]
    lines = [
        f"git HEAD {summary['git_head']} dirty {summary['git_dirty']}",
        hash_file_text(summary["hash_file"]),
        f"OK allow-listed files: {summary['allowed_files']} match their sha256 (no parse)",
        f"OK allow-list path check: {summary['paths_checked']['allowed_checked']} paths; "
        "the runner guard refuses every one",
        f"OK plain USGS files: {summary['plain_files']} pass the runner guard and are hashed",
        f"OK frozen BO units: {frozen['units']}, {frozen['files']} files match their markers",
        f"OK rating files: {sum(len(v) for v in summary['rating'].values())} match the config",
        f"OK labels.csv sha256 {summary['labels_sha256']}",
        f"OK ledger absent: {summary['ledger']['path']}",
        f"OK out dir absent: {summary['out_dir']['path']}",
        f"OK sibling table schema: {len(summary['schema'])} columns with the expected types",
        f"digest {summary['digest']} over {summary['digest_lines']} lines",
        "tag message lines (values now):",
        *[f"  {line}" for line in summary["tag_message_lines"]],
        "check only: hashes, paths and counts; no out-of-time parquet parsed, nothing written",
    ]
    return lines


class UnitWatcher:
    def __init__(self, path: Path, total: int, poll: float, stream: TextIO | None = None):
        self.path = path
        self.poll = poll
        self.progress = scoring.Progress("out-of-time units", total, stream)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)

    def done_units(self) -> int:
        try:
            return int(json.loads(self.path.read_text(encoding="utf-8"))["units_done"])
        except (OSError, ValueError, KeyError):
            return self.progress.done

    def catch_up(self) -> None:
        while self.progress.done < min(self.done_units(), self.progress.total):
            self.progress.step()

    def watch(self) -> None:
        while not self.stopped.wait(self.poll):
            self.catch_up()

    def __enter__(self) -> UnitWatcher:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stopped.set()
        self.thread.join()
        self.catch_up()
        self.progress.__exit__(*exc)


def write_build(
    out_dir: Path, built: dict, ratings: pd.DataFrame, counts: dict, config: dict
) -> None:
    outputs = config["outputs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = [frame for frame in built["frames"].values() if not frame.empty]
    test_rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    written = {
        outputs["test_rows"]: rm.parquet_bytes(test_rows),
        outputs["rating_predictions"]: rm.parquet_bytes(ratings),
        outputs["counts"]: json_bytes(counts),
    }
    for name, data in written.items():
        (out_dir / name).write_bytes(data)
    lines = [f"{sha256_bytes(data)}  {name}" for name, data in written.items()]
    (out_dir / outputs["build_checksums"]).write_text("\n".join(lines) + "\n", encoding="utf-8")


def assert_build(out_dir: Path, config: dict) -> None:
    path = out_dir / config["outputs"]["build_checksums"]
    if not path.is_file():
        raise ol.FailurePolicyError(
            f"{path} is missing: the run stopped before its test rows were written; it is void "
            "and may be repeated only at a new tag"
        )
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if ol.file_sha256(out_dir / name) != digest:
            raise ol.FailurePolicyError(f"{name} differs from {path.name}; the run cannot resume")


def build_counts(built: dict, ratings: pd.DataFrame, config: dict, mode: str) -> dict:
    return {
        "mode": mode,
        "wording": config["rehearsal"]["wording"] if mode == REHEARSAL else FINAL_RUN_TEXT,
        "build": built["record"],
        "test_rows": otr.frame_counts(built["frames"], config, config["min_rows"]),
        "rating": otr.rating_counts(ratings),
        "stations_without_files": otr.stations_without_files(config),
    }


def execute_units(context: Context, job, resume: bool, extra: dict) -> dict:
    paths, inputs, config = context.paths, context.inputs, context.config
    runner = inputs["runner"]
    files = runner["files"]
    units, _, _ = oj.plan_units(inputs, config)
    run_dir = paths.out_dir
    frozen_files = guards.check_frozen_files(CODE_ROOT, runner["frozen_files"])
    git_state = primary_module.git_state(paths.repo_root)
    budget.limit_threads()
    with guards.RunLock(run_dir / files["lock"]):
        memory_guard = rmem.memory_guard(runner, context.memory_reader)
        session = engine.session_record(
            CODE_ROOT, runner, job, context.workers, {"job": oj.OOT_JOB}, frozen_files, git_state
        )
        session["config_sha256"][oc.CONFIG_NAME] = ol.file_sha256(paths.config_path)
        session["stop_rule"] = None
        session["memory_guard"] = memory_guard.describe()
        session["out_of_time"] = {**extra, "resume": resume}
        manifest = engine.start_manifest(
            run_dir, runner, run_dir.name, rp.plan_hash(units), session, resume
        )
        rp.plan_frame(units).to_csv(run_dir / files["plan"], index=False)
        previous = engine.read_json(run_dir / files["progress"])
        state = {
            "run_id": run_dir.name,
            "status": engine.RUNNING,
            "started_at": session["started_at"],
            "started_monotonic": time.monotonic(),
            "elapsed_before": previous.get("elapsed_seconds_all_sessions", 0.0),
        }
        watcher = contextlib.nullcontext()
        if context.show_progress:
            watcher = UnitWatcher(
                run_dir / files["progress"],
                len(units),
                runner["progress"]["poll_seconds"],
                context.progress_stream,
            )
        with watcher:
            outcome = engine.run_units(
                units,
                job,
                run_dir,
                runner,
                context.workers,
                rp_seeds(config),
                state,
                None,
                False,
                None,
                memory_guard,
            )
        engine.end_manifest(run_dir, runner, manifest, outcome)
    return {"outcome": asdict(outcome), "manifest": manifest}


def rp_seeds(config: dict) -> list[int]:
    return [int(seed) for seed in config["learner_seeds"]]


def write_checksums(out_dir: Path, runner: dict, config: dict) -> Path:
    files = runner["files"]
    skipped = {files["progress"], files["lock"], config["outputs"]["checksums"]}
    lines = []
    for path in sorted(item for item in out_dir.rglob("*") if item.is_file()):
        relative = path.relative_to(out_dir).as_posix()
        if relative in skipped:
            continue
        lines.append(f"{ol.file_sha256(path)}  {relative}")
    target = out_dir / config["outputs"]["checksums"]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def finish(context: Context, result: dict) -> dict:
    status = result["outcome"]["status"]
    if status != engine.FINISHED:
        raise RunNotFinishedError(
            f"the run ended with status {status!r}; finished units are kept; resume the same run"
        )
    path = write_checksums(context.paths.out_dir, context.inputs["runner"], context.config)
    return {**result, "checksums": path}


def manifest_ledger_sha256(paths: ol.RunPaths, runner: dict) -> str | None:
    manifest = engine.read_json(paths.out_dir / runner["files"]["manifest"])
    sessions = manifest.get("sessions") or [{}]
    return sessions[0].get("out_of_time", {}).get("ledger_sha256")


def run(context: Context, resume: bool = False, builder: Callable | None = None) -> dict:
    paths, inputs, config = context.paths, context.inputs, context.config
    runner = inputs["runner"]
    builder = builder or otr.build_sealed
    reasons = assert_real_allowed(context)
    if reasons:
        assert_configured(context, "out_dir")
    oc.assert_config(config, CODE_ROOT)
    allowed = ol.check_allowed_hashes(paths)
    frozen = ol.frozen_bo_check(paths, inputs, config, context.expect()["rows_used"])
    rating = ol.rating_hashes(paths, context.expect(), oc.FINAL)
    values = ol.current_values(paths, config, allowed[oc.SEALED_NAME], frozen["digest"], rating)
    release = ol.assert_tag(paths.repo_root, config, values)
    state = ol.assert_clean_at_tag(paths.repo_root, release)
    ol.assert_out_dir_free(paths.out_dir, ol.protected_folders(paths, config), must_exist=resume)
    ledger = ol.ledger_path(paths, config)
    if resume:
        ledger_sha256 = ol.ledger_for_resume(paths, config, manifest_ledger_sha256(paths, runner))
    else:
        ol.assert_failure_policy(paths, config, runner)
        ol.assert_new_run(paths, config)
        record = ol.ledger_record(
            paths, config, release, state, {"versions": engine.package_versions()}
        )
        ledger_sha256 = ol.write_ledger(ledger, record)
    permit = ol.permit(paths, config, ledger_sha256)
    if resume:
        assert_build(paths.out_dir, config)
    else:
        built = builder(paths, config, inputs, permit)
        tables = otr.rating_tables(
            paths.rating_final_dir, config, context.expect()["rating"][oc.FINAL]
        )
        ratings = otr.rating_predictions(built["frames"], tables, config)
        write_build(
            paths.out_dir, built, ratings, build_counts(built, ratings, config, FINAL), config
        )
    job = oj.oot_job(
        context.sources,
        CODE_ROOT,
        FINAL,
        inputs,
        config,
        frozen["entries"],
        paths.out_dir / config["outputs"]["test_rows"],
        FINAL_RUN_TEXT,
    )
    extra = {
        "mode": FINAL,
        "tag": release["tag"],
        "tag_commit": release["tag_commit"],
        "values": values,
        "ledger": str(ledger),
        "ledger_sha256": ledger_sha256,
        "frozen_bo_files": frozen["files"],
    }
    return finish(context, execute_units(context, job, resume, extra))


def rehearsal(context: Context) -> dict:
    paths, inputs, config = context.paths, context.inputs, context.config
    reasons = assert_real_allowed(context)
    if reasons:
        assert_configured(context, "rehearsal_out_dir")
        guards.assert_clean(primary_module.git_state(paths.repo_root))
    oc.assert_config(config, CODE_ROOT)
    frozen = ol.frozen_bo_check(paths, inputs, config, context.expect()["rows_used"])
    rating = ol.rating_hashes(paths, context.expect(), oc.REHEARSAL)
    ol.assert_out_dir_free(paths.out_dir, ol.protected_folders(paths, config), must_exist=False)
    built = otr.build_rehearsal(context.sources, config, inputs)
    tables = otr.rating_tables(
        paths.rating_rehearsal_dir, config, context.expect()["rating"][oc.REHEARSAL]
    )
    ratings = otr.rating_predictions(built["frames"], tables, config)
    write_build(
        paths.out_dir, built, ratings, build_counts(built, ratings, config, REHEARSAL), config
    )
    wording = config["rehearsal"]["wording"]
    job = oj.oot_job(
        context.sources, CODE_ROOT, REHEARSAL, inputs, config, frozen["entries"], None, wording
    )
    extra = {
        "mode": REHEARSAL,
        "wording": wording,
        "rating": rating,
        "frozen_bo_digest": frozen["digest"],
    }
    return finish(context, execute_units(context, job, False, extra))


def result_lines(result: dict, config: dict) -> list[str]:
    outcome = result["outcome"]
    return [
        f"status {outcome['status']}: {len(outcome['completed'])} units completed this session",
        f"checksums {result['checksums']}",
    ]
