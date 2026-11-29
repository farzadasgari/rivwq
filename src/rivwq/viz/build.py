from __future__ import annotations

from pathlib import Path

from rivwq.validation.scoring import Progress
from rivwq.viz import (
    docx_tables,
    fig_m2,
    fig_m3,
    fig_m7,
    fig_m8,
    fig_m9,
    inputs,
    output,
    settings,
    tables,
)

FIGURES = {"m2": fig_m2, "m3": fig_m3, "m7": fig_m7, "m8": fig_m8, "m9": fig_m9}
TABLES = tables.BUILDERS
TABLE_SOURCES = {"headline": ["headline"], "ext_e1": ["e1"], "ext_e2": ["e2"], "ext_e3": ["e3"]}
FIGURE_SOURCES = {
    "m2": [],
    "m3": fig_m3.SOURCES,
    "m7": fig_m7.SOURCES,
    "m8": fig_m8.SOURCES,
    "m9": ["e3", "e4"],
}


class RefusedBuildError(RuntimeError):
    pass


def needed_sources(names, kind: str) -> list[str]:
    mapping = FIGURE_SOURCES if kind == "figures" else TABLE_SOURCES
    found = []
    for name in names:
        for source in mapping[name]:
            if source not in found:
                found.append(source)
    return found


def check_only(names, kind: str, config: dict, repo_root: Path) -> list[str]:
    guard = inputs.GuardedInputs(config, repo_root)
    lines = []
    sources = needed_sources(names, kind)
    total = sum(len(guard.configured_files(source)) for source in sources)
    with Progress("hash check", total) as progress:
        for source in sources:
            for file_name in guard.configured_files(source):
                try:
                    guard.verified_bytes(source, file_name)
                    lines.append(f"PASS {source}/{file_name}")
                except (inputs.InputHashError, FileNotFoundError, PermissionError) as error:
                    lines.append(f"FAIL {source}/{file_name}: {type(error).__name__}")
                progress.step()
    failed = sum(line.startswith("FAIL") for line in lines)
    lines.append(f"checked {len(lines)} files, {failed} failed")
    return lines


def assert_may_build(run_real: bool, allow_dirty: bool, config: dict, repo_root: Path) -> dict:
    if config["build"]["run_real_needed"] and not run_real:
        raise RefusedBuildError("a build reads the frozen files and needs --run-real")
    state = output.git_record(settings.REPO_ROOT)
    if config["build"]["clean_tree_needed"] and state["dirty"] and not allow_dirty:
        raise RefusedBuildError("the tree is not clean; commit first or pass --allow-dirty")
    return state


def provenance(kind, names, state, allow_dirty, guard, items, config) -> dict:
    return {
        "kind": kind,
        "items": names,
        "git_head": state["head"],
        "git_dirty": state["dirty"],
        "git_dirty_files": state["dirty_files"],
        "allow_dirty": allow_dirty,
        "config_sha256": inputs.sha256_bytes(settings.CONFIG_PATH.read_bytes()),
        "inputs": guard.record(),
        "outputs": items,
    }


def default_out_dir(kind: str, config: dict, repo_root: Path) -> Path:
    key = "out_dir" if kind == "figures" else "tables_out_dir"
    return repo_root / config["build"][key]


def build_figures(names, out_dir, config, repo_root, run_real, allow_dirty) -> Path:
    state = assert_may_build(run_real, allow_dirty, config, repo_root)
    target = output.make_out_dir(out_dir, config, repo_root)
    guard = inputs.GuardedInputs(config, repo_root)
    items = []
    with Progress("figures", len(names)) as progress:
        for name in names:
            specs = FIGURES[name].build(guard, config)
            for spec in specs if isinstance(specs, list) else [specs]:
                items.append(output.write_figure(spec, target, config))
            progress.step()
    record = provenance("figures", names, state, allow_dirty, guard, items, config)
    output.write_provenance(target, config, record)
    output.write_checksums(target, config)
    return target


def build_tables(names, out_dir, config, repo_root, run_real, allow_dirty) -> Path:
    state = assert_may_build(run_real, allow_dirty, config, repo_root)
    target = output.make_out_dir(out_dir, config, repo_root)
    guard = inputs.GuardedInputs(config, repo_root)
    items = []
    with Progress("tables", len(names)) as progress:
        for name in names:
            items.append(docx_tables.write(TABLES[name](guard, config), target, config))
            progress.step()
    record = provenance("tables", names, state, allow_dirty, guard, items, config)
    output.write_provenance(target, config, record)
    output.write_checksums(target, config)
    return target
