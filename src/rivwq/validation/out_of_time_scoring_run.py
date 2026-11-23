from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import amendments as am
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import oot_config as oc
from rivwq.validation import oot_job as oj
from rivwq.validation import oot_ledger as ol
from rivwq.validation import out_of_time_scenarios as scen
from rivwq.validation import out_of_time_scoring as ots
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import FLOOR

CODE_ROOT = rp.REPO_ROOT
FINAL = oj.FINAL
REHEARSAL = oj.REHEARSAL
META_COLUMNS = [sp.SITE, sp.DATE, sp.CV_GROUP, sp.YEAR, "approval"]
STOPS = (guards.GuardError, oc.OotConfigError, FileNotFoundError, ots.MissingLabelError)
PARTIAL_SUFFIX = ".partial"
COUNT_KEYS = ("mode", "wording", "build", "stations_without_files", "rating")
BUILD_KEYS = {
    FINAL: ("dn_flag_rows_in_full_rows", "offset_check", "stages", "sealed_rows_per_target"),
    REHEARSAL: ("stages",),
}


class RunRecordError(guards.GuardError):
    pass


class ChecksumError(guards.GuardError):
    pass


class PredictionRowsError(guards.GuardError):
    pass


@dataclass(frozen=True)
class ScoringContext:
    paths: ol.RunPaths
    inputs: dict
    config: dict
    mode: str
    run_real: bool
    scoring_out_dir: Path
    expected: dict | None = None

    def expect(self) -> dict:
        return self.expected if self.expected is not None else oc.expectations(self.config)


def status_columns(config: dict, mode: str) -> dict:
    status = {"status_line": config["out_of_time"]["status_line"]}
    if mode == REHEARSAL:
        status["run_mode"] = config["rehearsal"]["wording"]
    else:
        status["run_mode"] = "out-of-time run"
    return status


def real_reasons(ctx: ScoringContext) -> list[str]:
    paths = ctx.paths
    data_dir = paths.repo_root / ctx.config["paths"]["real_data_dir"]
    candidates = [paths.out_dir, ctx.scoring_out_dir, paths.labels_path, paths.ledger_dir]
    data_dirs = [data_dir, CODE_ROOT / ctx.config["paths"]["real_data_dir"]]
    return [
        f"{path} is under {folder}"
        for path in candidates
        for folder in data_dirs
        if lg.is_inside(path, folder)
    ]


def assert_real(ctx: ScoringContext) -> None:
    reasons = real_reasons(ctx)
    if reasons and not ctx.run_real:
        raise ol.RealDataError(f"real inputs need --run-real: {'; '.join(reasons)}")
    if not reasons:
        return
    root, config = ctx.paths.repo_root, ctx.config
    keys = (
        ("out_dir", "scoring_out_dir")
        if ctx.mode == FINAL
        else ("rehearsal_out_dir", "rehearsal_scoring_out_dir")
    )
    expected = (root / config["paths"][keys[0]], root / config["paths"][keys[1]])
    if (ctx.paths.out_dir.resolve(), ctx.scoring_out_dir.resolve()) != tuple(
        p.resolve() for p in expected
    ):
        raise ol.OutDirError(
            f"a real {ctx.mode} scoring reads {expected[0]} and writes {expected[1]}"
        )
    if ctx.expect() != oc.expectations(config):
        raise ol.RealDataError("a real scoring uses the expected values of the config")


def read_manifest(paths: ol.RunPaths, runner: dict) -> dict:
    manifest = engine.read_json(paths.out_dir / runner["files"]["manifest"])
    if not manifest.get("sessions"):
        raise RunRecordError(f"{paths.out_dir} has no run manifest")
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


def checksum_lines(paths: ol.RunPaths, config: dict) -> list[tuple[str, str]]:
    path = paths.out_dir / config["outputs"]["checksums"]
    if not path.is_file():
        raise ChecksumError(f"{path} is missing; the run did not finish")
    lines = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        digest, separator, name = line.partition("  ")
        if not separator or not name or not oc.SHA256.match(digest):
            raise ChecksumError(f"{path.name} line {number} is malformed: {line!r}")
        lines.append((name, digest))
    return lines


def assert_checksums(paths: ol.RunPaths, config: dict, runner: dict, units: list) -> dict:
    lines = checksum_lines(paths, config)
    listed = dict(lines)
    problems = [
        name
        for name, digest in lines
        if not (paths.out_dir / name).is_file() or ol.file_sha256(paths.out_dir / name) != digest
    ]
    needed = [
        config["outputs"]["test_rows"],
        config["outputs"]["rating_predictions"],
        config["outputs"]["counts"],
        runner["files"]["manifest"],
    ]
    for unit in units:
        unit_dir = Path(runner["files"]["units_dir"]) / unit.unit_id
        needed.append((unit_dir / config["outputs"]["unit_predictions"]).as_posix())
    missing = [name for name in needed if name not in listed]
    if problems or missing:
        shown = (problems + missing)[: ol.SHOWN]
        raise ChecksumError(
            f"{len(problems)} files differ from the list, {len(missing)} not listed: {shown}"
        )
    checksum_path = paths.out_dir / config["outputs"]["checksums"]
    return {
        "files": len(lines),
        "sha256": ol.file_sha256(checksum_path),
        "lines": [f"{name} {digest}" for name, digest in lines],
    }


def assert_final_release(ctx: ScoringContext, manifest: dict) -> dict:
    paths, config = ctx.paths, ctx.config
    ledger = ol.ledger_path(paths, config)
    if not ledger.is_file():
        raise ol.LedgerError(f"no ledger {ledger}; the out-of-time run did not start")
    record = json.loads(ledger.read_text(encoding="utf-8"))
    values = dict(record["values"])
    values["config"] = ol.file_sha256(paths.config_path)
    release = ol.assert_tag(paths.repo_root, config, values)
    state = ol.assert_clean_at_tag(paths.repo_root, release)
    if record["values"] != values:
        raise ol.LedgerError("the ledger values differ from the tag message")
    if record["tag"] != release["tag"] or record["tag_commit"] != release["tag_commit"]:
        raise ol.LedgerError("the ledger was written at another tag or commit")
    ledger_sha256 = ol.file_sha256(ledger)
    tags = {session["out_of_time"].get("ledger_sha256") for session in manifest["sessions"]}
    if tags != {ledger_sha256}:
        raise ol.LedgerError("the manifest sessions name another ledger")
    return {
        "tag": release["tag"],
        "tag_commit": release["tag_commit"],
        "ledger": str(ledger),
        "ledger_sha256": ledger_sha256,
        "git": state,
    }


def guards_in_order(ctx: ScoringContext) -> dict:
    paths, inputs, config = ctx.paths, ctx.inputs, ctx.config
    runner = inputs["runner"]
    assert_real(ctx)
    oc.assert_config(config, CODE_ROOT)
    units, _, _ = oj.plan_units(inputs, config)
    manifest = read_manifest(paths, runner)
    run = assert_manifest(manifest, ctx.mode, len(units))
    if ctx.mode == FINAL:
        release = assert_final_release(ctx, manifest)
    else:
        state = primary_module.git_state(paths.repo_root)
        if real_reasons(ctx):
            guards.assert_clean(state)
        release = {"tag": None, "git": state}
    checksums = assert_checksums(paths, config, runner, units)
    labels = ol.labels_hash(paths, ctx.expect())
    folders = [
        paths.out_dir,
        paths.ledger_dir,
        paths.labels_path.parent,
        paths.models_run_dir,
        paths.repo_root / "config",
    ]
    folders += [paths.repo_root / name for name in config["paths"]["protected"]]
    ol.assert_out_dir_free(ctx.scoring_out_dir, folders, must_exist=False)
    return {
        "run": run,
        "release": release,
        "checksums": checksums,
        "labels_sha256": labels,
        "units": units,
    }


def check_only(ctx: ScoringContext) -> dict:
    checked = guards_in_order(ctx)
    state = primary_module.git_state(ctx.paths.repo_root)
    return {
        "mode": ctx.mode,
        "git_head": state["head"],
        "git_dirty": state["dirty"],
        "run": checked["run"],
        "tag": checked["release"]["tag"],
        "files": checked["checksums"]["files"],
        "digest": lsg.digest(checked["checksums"]["lines"]),
        "labels_sha256": checked["labels_sha256"],
    }


def check_lines(summary: dict) -> list[str]:
    return [
        f"git HEAD {summary['git_head']} dirty {summary['git_dirty']}",
        f"OK run: {summary['run']['status']}, {summary['run']['units']} units, "
        f"{summary['run']['sessions']} sessions, mode {summary['mode']}",
        f"OK tag: {summary['tag']}",
        f"OK {summary['files']} listed files match sha256sums.txt",
        f"OK labels.csv sha256 {summary['labels_sha256']}",
        f"digest {summary['digest']} over {summary['files']} files",
        "check only: hashes and counts; no prediction content read, no score, nothing written",
    ]


def unit_frame(paths: ol.RunPaths, runner: dict, config: dict, unit) -> pd.DataFrame:
    path = (
        engine.unit_directory(paths.out_dir, runner, unit.unit_id)
        / config["outputs"]["unit_predictions"]
    )
    return pd.read_parquet(path)


def assert_prediction_rows(unit, frame: pd.DataFrame, index: pd.Index, seeds: list[int]) -> None:
    rows = frame[sp.ROW_INDEX].to_numpy(dtype="int64")
    values = pd.to_numeric(frame[rm.PREDICTION], errors="coerce")
    problems = []
    if unit.kind == FLOOR:
        if frame[rm.SEED].notna().any():
            problems.append("a floor row has a seed")
        expected = pd.MultiIndex.from_arrays([index.to_numpy(dtype="int64")])
        found = pd.MultiIndex.from_arrays([rows])
    else:
        expected = pd.MultiIndex.from_product([index.to_numpy(dtype="int64"), seeds])
        seed_values = pd.to_numeric(frame[rm.SEED], errors="coerce")
        if seed_values.isna().any():
            problems.append("a refit row has no seed")
        found = pd.MultiIndex.from_arrays([rows, seed_values.fillna(-1).astype("int64")])
    if found.duplicated().any():
        problems.append(f"{int(found.duplicated().sum())} repeated rows")
    missing = len(expected.difference(found))
    extra = len(found.difference(expected))
    if missing or extra:
        problems.append(f"{missing} expected rows missing, {extra} rows not expected")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        problems.append(
            f"{int((~np.isfinite(values.to_numpy(dtype=float))).sum())} predictions not finite"
        )
    if problems:
        raise PredictionRowsError(f"{unit.unit_id}: {'; '.join(problems)}")


def by_seed(frame: pd.DataFrame, index: pd.Index, seeds: list[int]) -> pd.DataFrame:
    table = frame.pivot(index=sp.ROW_INDEX, columns=rm.SEED, values=rm.PREDICTION)
    table.columns = [int(seed) for seed in table.columns]
    return table.reindex(index=index, columns=seeds)


def load_items(ctx: ScoringContext, units: list) -> list[ots.ScoringInput]:
    paths, inputs, config = ctx.paths, ctx.inputs, ctx.config
    runner = inputs["runner"]
    test_rows = pd.read_parquet(paths.out_dir / config["outputs"]["test_rows"])
    ratings = pd.read_parquet(paths.out_dir / config["outputs"]["rating_predictions"])
    seeds = [int(seed) for seed in config["learner_seeds"]]
    items = []
    for target in config["targets"]:
        rows = (
            test_rows[test_rows[sp.TARGET] == target].set_index(sp.ROW_INDEX)
            if not test_rows.empty
            else pd.DataFrame()
        )
        target_units = [unit for unit in units if unit.target == target]
        if rows.empty:
            items.append(ots.ScoringInput(target, None, pd.DataFrame(), pd.DataFrame()))
            continue
        rows = rows.sort_index()
        models, floors = {}, {}
        for unit in target_units:
            frame = unit_frame(paths, runner, config, unit)
            assert_prediction_rows(unit, frame, rows.index, seeds)
            if unit.kind == FLOOR:
                floors[unit.learner] = frame.set_index(sp.ROW_INDEX)[rm.PREDICTION].reindex(
                    rows.index
                )
            else:
                models[(unit.learner, unit.feature_set)] = by_seed(frame, rows.index, seeds)
        meta = rows[[*META_COLUMNS, config["inputs"]["spacecraft_column"]]].copy()
        meta[sp.SITE] = meta[sp.SITE].astype(str)
        data_rows = rows[[sp.SITE, sp.DATE, sp.CV_GROUP, ots.OBSERVED, ots.OBSERVED_RAW]]
        data = scoring.TargetPredictions(target, data_rows, models, floors)
        chosen = ratings[ratings[sp.TARGET] == target]
        items.append(ots.ScoringInput(target, data, meta, chosen))
    return items


def read_labels(ctx: ScoringContext) -> dict:
    labels = pd.read_csv(ctx.paths.labels_path, dtype=str, keep_default_na=False)
    return ots.labels_by_target(labels, ctx.config)


def provenance(ctx: ScoringContext, checked: dict, tables: dict, written: dict) -> dict:
    state = primary_module.git_state(ctx.paths.repo_root)
    release = checked["release"]
    return {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": ctx.mode,
        **status_columns(ctx.config, ctx.mode),
        "git": {
            "head": state["head"],
            "dirty": state["dirty"],
            "dirty_files": sorted(state["dirty_files"]),
        },
        "tag": release.get("tag"),
        "tag_commit": release.get("tag_commit"),
        "ledger_sha256": release.get("ledger_sha256"),
        "run_dir": str(ctx.paths.out_dir),
        "run_checksums_sha256": checked["checksums"]["sha256"],
        "run_files": checked["checksums"]["files"],
        "labels_sha256": checked["labels_sha256"],
        "config_sha256": {
            name: ol.file_sha256(CODE_ROOT / name)
            for name in (oc.CONFIG_NAME, oc.SCENARIOS_NAME, oc.INPUTS_NAME, oc.RATING_NAME)
        },
        "tables": {name: int(len(frame)) for name, frame in tables.items()},
        "written_sha256": written,
        "versions": engine.package_versions(),
    }


def write_tables(out_dir: Path, config: dict, tables: dict, index: pd.DataFrame) -> dict[str, str]:
    outputs = config["scoring"]["outputs"]
    out_dir.mkdir(parents=True)
    written = {}
    for name, frame in {**tables, "index": index}.items():
        path = out_dir / outputs[name]
        frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")
        written[outputs[name]] = ol.file_sha256(path)
    return written


def partial_dir(out_dir: Path) -> Path:
    return out_dir.with_name(out_dir.name + PARTIAL_SUFFIX)


def write_all(out_dir: Path, ctx: ScoringContext, tables: dict, index, record_of) -> dict:
    partial = partial_dir(out_dir)
    if partial.exists():
        raise ol.OutDirError(f"{partial} exists; remove it before scoring again")
    try:
        written = write_tables(partial, ctx.config, tables, index)
        record = record_of(written)
        path = partial / ctx.config["scoring"]["outputs"]["provenance"]
        path.write_text(
            json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
        )
        os.rename(partial, out_dir)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return {"written": written, "provenance": record}


def score(ctx: ScoringContext) -> dict:
    checked = guards_in_order(ctx)
    counts = run_counts(ctx)
    settings, amendments = ctx.inputs["settings"], ctx.inputs["amendments"]
    items = load_items(ctx, checked["units"])
    status = status_columns(ctx.config, ctx.mode)
    labels = read_labels(ctx)
    score_ctx = {
        "settings": settings,
        "amendments": amendments,
        "config": ctx.config,
        "scenarios_config": scen.load_config(CODE_ROOT / oc.SCENARIOS_NAME),
        "gate_settings": am.pointed_values(amendments["n_eff_settings"], CODE_ROOT),
        "labels": labels,
        "spacecraft": ctx.config["inputs"]["spacecraft_column"],
        "status": status,
    }
    with scoring.Progress("out-of-time scoring targets", len(items)) as progress:
        tables = ots.score_all(items, score_ctx, progress)
    index = ots.index_table(ctx.config, status)

    def record_of(written: dict) -> dict:
        return {**provenance(ctx, checked, tables, written), "run_counts": counts}

    result = write_all(ctx.scoring_out_dir, ctx, tables, index, record_of)
    return {"tables": tables, **result}


def run_counts(ctx: ScoringContext) -> dict:
    path = ctx.paths.out_dir / ctx.config["outputs"]["counts"]
    counts = json.loads(path.read_text("utf-8"))
    missing = [key for key in COUNT_KEYS if key not in counts]
    needed = BUILD_KEYS[ctx.mode]
    missing += [f"build.{key}" for key in needed if key not in counts.get("build", {})]
    if missing:
        raise RunRecordError(f"{path} lacks {missing}; nothing is scored")
    build = counts["build"]
    return {
        "mode": counts["mode"],
        "wording": counts["wording"],
        "build": {key: build[key] for key in needed},
        "stations_without_files": counts["stations_without_files"],
        "rating": counts["rating"],
    }


def summary_lines(result: dict) -> list[str]:
    lines = [f"{name}: {len(frame)} rows" for name, frame in result["tables"].items()]
    return [*lines, f"written {len(result['written'])} tables and provenance.json"]
