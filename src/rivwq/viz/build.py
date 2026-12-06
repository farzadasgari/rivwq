from __future__ import annotations

from pathlib import Path

from rivwq.validation.scoring import Progress
from rivwq.viz import (
    checks,
    contact,
    docx_tables,
    fig_m1,
    fig_m3,
    fig_m4,
    fig_m5,
    fig_m6,
    fig_m7,
    fig_m8,
    fig_m9,
    fig_s_ext,
    fig_s_oot,
    fig_s_overpass,
    fig_s_quality,
    fig_s_roi,
    fig_s_sample,
    fig_s_sens,
    fig_s_tuning,
    fonts,
    inputs,
    output,
    predictions,
    settings,
    tables,
)
from rivwq.viz import text as text_module

FIGURES = {
    "m1": fig_m1.build,
    "m3": fig_m3.build,
    "m4": fig_m4.build,
    "m5": fig_m5.build,
    "m6": fig_m6.build,
    "m7": fig_m7.build,
    "m8": fig_m8.build,
    "m9": fig_m9.build,
    "s1": fig_s_roi.build_s1,
    "s2": fig_s_sample.build_s2,
    "s3": fig_s_sample.build_s3,
    "s4": fig_s_sample.build_s4,
    "s5": fig_s_overpass.build_s5,
    "s6": fig_s_overpass.build_s6,
    "s7": fig_s_tuning.build_s7,
    "s8": fig_s_tuning.build_s8,
    "s9": fig_s_quality.build_s9,
    "s10": fig_s_quality.build_s10,
    "s11": fig_s_sample.build_s11,
    "s12": fig_s_ext.build_s12,
    "s13": fig_s_oot.build_s13,
    "s14": fig_s_oot.build_s14,
    "s15": fig_s_oot.build_s15,
    "s16": fig_s_sens.build_s16,
    "s17": fig_s_sens.build_s17,
    "s18": fig_s_ext.build_s18,
    "s19": fig_s_oot.build_s19,
    "s20": fig_s_ext.build_s20,
    "s21": fig_s_oot.build_s21,
}
TABLES = tables.BUILDERS
TABLE_SOURCES = {"headline": ["headline"], "ext_e1": ["e1"], "ext_e2": ["e2"], "ext_e3": ["e3"]}
FIGURE_SOURCES = {
    "m1": ["sites", "naturalearth", "wbd", "headline", "oot_scoring"],
    "m3": fig_m3.SOURCES,
    "m4": ["sites", "naturalearth", "wbd", "headline"],
    "m5": ["headline"],
    "m6": ["oot_scoring", "sites"],
    "m7": fig_m7.SOURCES,
    "m8": fig_m8.SOURCES,
    "m9": fig_m9.SOURCES,
    "s1": ["figure_inputs", "sites", "rule_configs"],
    "s2": ["figure_inputs", "features"],
    "s3": ["figure_inputs"],
    "s4": ["figure_inputs", "sites"],
    "s5": ["figure_inputs", "sites"],
    "s6": ["figure_inputs"],
    "s7": ["convergence", "figure_inputs"],
    "s8": ["figure_inputs", "rule_configs"],
    "s9": ["figure_inputs", "oot_scoring", "sites"],
    "s10": ["figure_inputs", "features", "sites"],
    "s11": ["figure_inputs"],
    "s12": ["e5"],
    "s13": ["oot_scoring"],
    "s14": ["oot_scoring"],
    "s15": ["oot_scoring"],
    "s16": ["sensitivity"],
    "s17": ["ladder"],
    "s18": ["e1"],
    "s19": ["e3_oot"],
    "s20": ["e4"],
    "s21": ["e4_oot"],
}
PREDICTION_FIGURES = ("m1", "m5")


class RefusedBuildError(RuntimeError):
    pass


def sheet_kind(name: str, config: dict) -> str:
    default = "supplement" if name.startswith("s") else "main"
    return config["build"]["sheet_of"].get(name, default)


def write_m2_legend(target: Path, config: dict) -> Path:
    spec = config["m2"]
    problems = checks.legend_problems(spec["legend"].split(". ")[0] + ".", spec["legend"], config)
    if problems:
        raise checks.BuildCheckError("M2 legend: " + "; ".join(problems))
    text_module.assert_visible_clean([spec["legend"]], config)
    path = target / f"{spec['name']}{config['build']['legend_suffix']}"
    path.write_text(spec["legend"] + "\n", encoding="utf-8")
    return path


def figure_number(name: str) -> tuple[str, int]:
    prefix = name.split("_")[0]
    return prefix[0], int(prefix[1:])


def sheet_entries(kind: str, names: list[str], config: dict) -> list:
    entries = sorted(names, key=figure_number)
    for note in config["contact"]["notes"]:
        if note["sheet"] != kind:
            continue
        spec = config[note["figure"]]
        page = {"note": spec["contact_note"], "legend": spec["legend"]}
        anchor = note["after"]
        position = entries.index(anchor) + 1 if anchor in entries else 0
        entries.insert(position, page)
    return entries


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
    if kind == "figures" and any(name in PREDICTION_FIGURES for name in names):
        lines += predictions.check_lines(guard, config)
    if kind == "figures" and "m6" in names:
        lines += fig_m6.check_lines(config)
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
        "font": fonts.resolve(config).record(),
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
    sheets = {kind: [] for kind in config["build"]["contact_sheets"]}
    with Progress("figures", len(names)) as progress:
        for name in names:
            specs = FIGURES[name](guard, config)
            for spec in specs if isinstance(specs, list) else [specs]:
                item = output.write_figure(spec, target, config)
                items.append(item)
                sheets[sheet_kind(name, config)].append(item["name"])
            progress.step()
    written = []
    for kind, sheet_names in sheets.items():
        if sheet_names:
            stem = config["build"]["contact_sheets"][kind]
            entries = sheet_entries(kind, sheet_names, config)
            written += contact.write(target, entries, config, stem)
    legends = [write_m2_legend(target, config)] if sheets["main"] else []
    record = provenance("figures", names, state, allow_dirty, guard, items, config)
    record["contact_sheets"] = sorted(path.name for path in written)
    record["legends_without_figure"] = sorted(path.name for path in legends)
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
