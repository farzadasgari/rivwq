from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

import pandas as pd
import yaml

from rivwq.matching import primary as primary_module
from rivwq.validation import ext_check as ech
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_e1, ext_e2, ext_e3, ext_e4, ext_e5
from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_inputs as ei
from rivwq.validation import ext_oot_inputs as eo
from rivwq.validation import ext_refit as er
from rivwq.validation import features as ft
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation.runner_jobs import StopRunError

CODE_ROOT = ech.CODE_ROOT
STOPS = (
    eg.guards.GuardError,
    ec.ExtensionConfigError,
    StopRunError,
    FileNotFoundError,
    ft.SceneJoinError,
)
SKIPPED_IN_CHECKSUMS = ("progress", "lock")
FLOAT_FORMAT = "%.17g"


@dataclass(frozen=True)
class RunContext:
    paths: ec.ExtensionPaths
    sources: rd.Sources
    inputs: dict
    config: dict
    values: dict
    package: str
    run_real: bool
    machine: str | None
    workers: int
    resume: bool = False
    e4_sha256: str | None = None
    show_progress: bool = True
    memory_reader: Callable[[], int] | None = None
    stream: TextIO | None = None

    def check_context(self) -> ech.Context:
        return ech.Context(
            self.paths, self.inputs, self.config, self.values, self.run_real, self.machine
        )

    def package_context(self) -> ei.Context:
        units = tuple(rp.build_plan(self.inputs).units)
        return ei.Context(self.paths, self.sources, self.inputs, self.config, self.values, units)


def load_all(code_root: Path = CODE_ROOT) -> tuple[dict, dict, dict]:
    inputs, config = ech.load_all(code_root)
    values = ec.assert_config(config, code_root)
    return inputs, config, values


def real_sources(
    paths: ec.ExtensionPaths, inputs: dict, config: dict, run_real: bool
) -> rd.Sources:
    eg.assert_real_allowed(paths, config, run_real, CODE_ROOT)
    return rd.real_sources(paths.repo_root, paths.splits_dir, inputs)


def plan_lines(rc: RunContext) -> list[str]:
    config, inputs = rc.config, rc.inputs
    units = rp.build_plan(inputs).units
    counts = ech.package_counts(ech.needed_units(units, config), config, rc.values)
    lines = [
        f"extension config {ec.CONFIG_NAME}, tag {config['release']['tag']}",
        f"packages in run order: {', '.join(config['packages']['run_order'])}",
        *[
            f"  {name}: machines {', '.join(machines)}"
            for name, machines in config["packages"]["machines"].items()
        ],
        f"e1: {counts['e1_folds']} folds and {counts['e1_year_folds']} year folds",
        f"e2: {counts['e2_units']} units, {counts['e2_fits']} fits",
        f"e4: {counts['e4_units']} units, {counts['e4_inner_folds']} inner folds, "
        f"{counts['e4_fits']} fits",
        yaml.safe_dump(config, sort_keys=False).rstrip(),
    ]
    if rc.package in ("e1", "e2"):
        eg.assert_real_allowed(rc.paths, config, rc.run_real, CODE_ROOT)
        ctx = rc.package_context()
        if rc.package == "e1":
            lines += ext_e1.plan_lines(ext_e1.plan_counts(ctx))
        else:
            planned = ext_e2.plan(ctx)
            lines += ext_e2.plan_lines(ext_e2.parameter_types(ctx, planned), ctx)
        return lines
    return [*lines, "plan only: no data read"]


def manifest_ledger_sha256(run_dir: Path, runner: dict) -> str | None:
    manifest = engine.read_json(Path(run_dir) / runner["files"]["manifest"])
    sessions = manifest.get("sessions") or [{}]
    return sessions[0].get("extension", {}).get("ledger_sha256")


def guards_in_order(rc: RunContext) -> dict:
    paths, config, package = rc.paths, rc.config, rc.package
    runner = rc.inputs["runner"]
    reasons = eg.assert_real_allowed(paths, config, rc.run_real, CODE_ROOT)
    if reasons:
        eg.assert_configured(paths, config, rc.values, CODE_ROOT)
    eg.assert_machine(config, package, rc.machine)
    ec.assert_config(config, CODE_ROOT)
    copy = None
    if package in config["packages"]["needs_e4_output"]:
        copy = ext_e4.e4_output_check(rc.package_context(), rc.e4_sha256)
    checked = ech.inputs_check(rc.check_context(), parse_out_of_time=False)
    required = (
        list(config["release"]["out_of_time_lines"])
        if ec.reads_out_of_time(config, package)
        else []
    )
    release = eg.assert_tag(paths.repo_root, config, checked["values"], required)
    state = eg.assert_clean_at_tag(paths.repo_root, release)
    dirs = eg.assert_package_dirs(paths, config, package, rc.resume, runner["files"]["done_marker"])
    return {"checked": checked, "release": release, "state": state, "dirs": dirs, "copy": copy}


def ledger_step(rc: RunContext, found: dict) -> dict:
    paths, config, package, machine = rc.paths, rc.config, rc.package, rc.machine
    dirs = found["dirs"]
    if rc.resume:
        recorded = manifest_ledger_sha256(dirs["partial"], rc.inputs["runner"])
        path = eg.ledger_for_resume(paths, config, package, machine, recorded)
        return {"path": path, "sha256": primary_module.file_sha256(path), "removed_partial": None}
    attempt = eg.new_attempt(paths, config, package, machine)
    leftover = dirs["leftover_partial"]
    extra = {
        "removed_partial": None if leftover is None else eg.display_path(leftover, paths.repo_root),
        "e4_sha256": rc.e4_sha256 if found["copy"] is not None else None,
    }
    record = eg.ledger_record(
        paths,
        config,
        package,
        machine,
        found["release"],
        found["state"],
        attempt,
        rc.workers,
        extra,
    )
    digest = eg.write_ledger(attempt["path"], record)
    removed = eg.remove_leftover_partial(dirs)
    return {"path": attempt["path"], "sha256": digest, "removed_partial": removed}


def refit_tables(rc: RunContext, ctx: ei.Context, ledger: dict, partial: Path) -> dict:
    if rc.package == "e2":
        table = ext_e2.descriptor_table(rc.config, rc.values, ctx.settings()["scope"]["layer"])
        planned = ext_e2.plan(ctx)
        job = ext_e2.job(ctx, planned, table)
    else:
        planned = ext_e4.plan(ctx)
        job = ext_e4.job(ctx, planned)
    partial.mkdir(parents=True, exist_ok=True)
    extra = {
        "package": rc.package,
        "machine": rc.machine,
        "ledger": eg.display_path(ledger["path"], rc.paths.repo_root),
        "ledger_sha256": ledger["sha256"],
    }
    session = er.Session(
        rc.paths.repo_root,
        partial,
        rc.package,
        rc.inputs["runner"],
        rc.workers,
        rc.resume,
        extra,
        rc.show_progress,
        rc.memory_reader,
        rc.stream,
    )
    er.execute(session, planned["units"], job, ctx.seeds())
    if rc.package == "e2":
        return ext_e2.e2_tables(ctx, partial, planned, table)
    return ext_e4.e4_tables(ctx, partial, planned)


def package_tables(rc: RunContext, ctx: ei.Context, ledger: dict, partial: Path) -> tuple:
    package = rc.package
    oot = None
    if package in rc.config["packages"]["reads_out_of_time"]:
        oot = eo.assert_run(ctx, package)
    if ec.is_refit(rc.config, package):
        tables = refit_tables(rc, ctx, ledger, partial)
    elif package == "e1":
        tables = ext_e1.e1_tables(ctx)
    elif package == "e3":
        tables = ext_e3.e3_tables(ctx)
    elif package == "e3_oot":
        tables = ext_e3.e3_oot_tables(ctx)
    elif package == "e4_oot":
        tables = ext_e4.e4_oot_tables(ctx)
    else:
        tables = ext_e5.e5_tables(ctx)
    return tables, oot


def index_frame(config: dict, package: str, tables: dict, out_of_time: bool) -> pd.DataFrame:
    outputs = config["outputs"]
    rows = [{"order": 1, "file": outputs["provenance"], "rows": None}]
    for number, (name, file_name) in enumerate(outputs[package].items(), start=2):
        rows.append({"order": number, "file": file_name, "rows": int(len(tables[name]))})
    if package == "e4":
        rows.append(
            {
                "order": len(rows) + 1,
                "file": config["e4"]["pool_file"],
                "rows": int(len(tables["pool_file"])),
            }
        )
    return ei.with_status(pd.DataFrame(rows), config, out_of_time)


def write_checksums(folder: Path, config: dict, runner: dict) -> Path:
    skipped = {runner["files"][key] for key in SKIPPED_IN_CHECKSUMS} | {
        config["outputs"]["checksums"]
    }
    lines = []
    for path in sorted(item for item in folder.rglob("*") if item.is_file()):
        relative = path.relative_to(folder).as_posix()
        if relative not in skipped:
            lines.append(f"{primary_module.file_sha256(path)}  {relative}")
    target = folder / config["outputs"]["checksums"]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def provenance(rc: RunContext, found: dict, ledger: dict, oot, written: dict) -> dict:
    state = primary_module.git_state(rc.paths.repo_root)
    release = found["release"]
    record = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package": rc.package,
        **ec.status_columns(rc.config, ec.reads_out_of_time(rc.config, rc.package)),
        **eg.machine_record(rc.machine),
        "workers": rc.workers,
        "git": {
            "head": state["head"],
            "dirty": state["dirty"],
            "dirty_files": sorted(state["dirty_files"]),
        },
        "tag": release["tag"],
        "tag_commit": release["tag_commit"],
        "tag_values": release["values"],
        "lines_not_on_this_machine": release["lines_not_on_this_machine"],
        "config_sha256": primary_module.file_sha256(rc.paths.config_path),
        "ledger": eg.display_path(ledger["path"], rc.paths.repo_root),
        "ledger_sha256": ledger["sha256"],
        "removed_partial": ledger["removed_partial"],
        "versions": engine.package_versions(),
        "written_sha256": written,
    }
    if oot is not None:
        record["out_of_time"] = {
            "access": eo.wording(oot),
            "run_checksums_sha256": oot["checksums_sha256"],
            "ledger_sha256": oot["ledger_sha256"],
        }
    if found["copy"] is not None:
        record["e4_sha256_given"] = rc.e4_sha256
    return record


def write_outputs(rc: RunContext, found: dict, ledger: dict, tables: dict, oot) -> dict:
    config, package, runner = rc.config, rc.package, rc.inputs["runner"]
    final, partial = found["dirs"]["final"], found["dirs"]["partial"]
    refit = ec.is_refit(config, package)
    partial.mkdir(parents=True, exist_ok=refit)
    outputs = config["outputs"]
    written_paths, written = [], {}
    try:
        for name, file_name in outputs[package].items():
            path = partial / file_name
            tables[name].to_csv(path, index=False, lineterminator="\n", float_format=FLOAT_FORMAT)
            written_paths.append(path)
            written[file_name] = primary_module.file_sha256(path)
        if package == "e4":
            path = partial / config["e4"]["pool_file"]
            path.write_bytes(rm.parquet_bytes(tables["pool_file"]))
            written_paths.append(path)
            written[path.name] = primary_module.file_sha256(path)
        out_of_time = ec.reads_out_of_time(config, package)
        index_path = partial / outputs["index"]
        index_frame(config, package, tables, out_of_time).to_csv(
            index_path, index=False, lineterminator="\n"
        )
        written_paths.append(index_path)
        written[index_path.name] = primary_module.file_sha256(index_path)
        record_path = partial / outputs["provenance"]
        record = provenance(rc, found, ledger, oot, written)
        record_path.write_text(
            json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
        )
        written_paths.append(record_path)
        checksums = write_checksums(partial, config, runner)
        written_paths.append(checksums)
        os.rename(partial, final)
    except BaseException:
        if refit:
            eg.remove_written(written_paths)
        else:
            shutil.rmtree(partial, ignore_errors=True)
        raise
    eg.make_read_only(final)
    listing = final / outputs["checksums"]
    return {
        "folder": final,
        "written": written,
        "checksums": listing,
        "checksums_sha256": primary_module.file_sha256(listing),
    }


def run(rc: RunContext) -> dict:
    found = guards_in_order(rc)
    ledger = ledger_step(rc, found)
    ctx = rc.package_context()
    tables, oot = package_tables(rc, ctx, ledger, found["dirs"]["partial"])
    result = write_outputs(rc, found, ledger, tables, oot)
    return {
        **result,
        "ledger": ledger,
        "tables": {name: len(frame) for name, frame in tables.items()},
    }


def result_lines(result: dict, rc: RunContext) -> list[str]:
    lines = [f"ledger {result['ledger']['path']} sha256 {result['ledger']['sha256']}"]
    if result["ledger"]["removed_partial"]:
        lines.append(f"removed leftover partial folder {result['ledger']['removed_partial']}")
    lines += [f"{name}: {rows} rows" for name, rows in result["tables"].items()]
    lines += [
        f"written {name} sha256 {digest}" for name, digest in sorted(result["written"].items())
    ]
    lines.append(f"{result['checksums']} sha256 {result['checksums_sha256']}")
    if rc.package == "e4":
        lines.append(f"give this value to the pc as --e4-sha256: {result['checksums_sha256']}")
    lines.append("counts, file names and hashes only; no score is printed")
    return lines
