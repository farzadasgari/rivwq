from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rivwq.supp import (
    cells,
    document,
    parts,
    registry,
    result_tables,
    rules,
    rules_tables,
    settings,
    software,
    sources,
    variables,
)
from rivwq.validation.scoring import Progress
from rivwq.viz import inputs, output

SPECIAL_SOURCES = {
    "stations": ["configs"],
    "screening": ["screening", "configs"],
    "qc_counts": ["configs"],
    "sufficiency": ["configs", "figure_inputs", "table_inputs"],
    "variables": ["configs", "features"],
    "sample_accounting": ["features"],
    "tuning": ["configs"],
    "software": [
        "environment",
        "runner",
        "headline",
        "oot_scoring",
        "ladder",
        "e1",
        "e2",
        "e3",
        "e3_oot",
        "e4",
        "e4_oot",
        "e5",
    ],
}


DICTIONARY_COLUMNS = ["file", "column", "meaning", "unit"]


class RefusedBuildError(RuntimeError):
    pass


class DictionaryError(KeyError):
    pass


@dataclass
class TableOutput:
    slug: str
    parts: dict[str | None, pd.DataFrame]
    doc: document.DocSpec | None = None
    files: list[str] = field(default_factory=list)


def needed_sources(slugs: list[str], config: dict) -> list[str]:
    found = []
    for slug in slugs:
        names = list(SPECIAL_SOURCES.get(slug, []))
        for spec in config["parts"].get(slug, []):
            for piece in spec.get("sources", [spec]):
                names.append(parts.split_source(piece["source"])[0])
        for name in names:
            if name not in found:
                found.append(name)
    return found


def check_only(slugs: list[str], config: dict, repo_root: Path) -> list[str]:
    guarded = sources.guard(config, repo_root)
    lines = []
    chosen = needed_sources(slugs, config)
    total = sum(len(guarded.configured_files(name)) for name in chosen)
    with Progress("hash check", total) as progress:
        for name in chosen:
            for file_name in guarded.configured_files(name):
                try:
                    guarded.verified_bytes(name, file_name)
                    lines.append(f"PASS {name}/{file_name}")
                except (inputs.InputHashError, FileNotFoundError, PermissionError) as error:
                    lines.append(f"FAIL {name}/{file_name}: {type(error).__name__}")
                progress.step()
    failed = sum(line.startswith("FAIL") for line in lines)
    lines.append(f"checked {len(lines)} files, {failed} failed")
    return lines


def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def make_out_dir(path: Path, config: dict, repo_root: Path) -> Path:
    target = Path(os.path.abspath(path))
    root = Path(os.path.abspath(repo_root))
    for protected in config["build"]["protected_roots"]:
        if inside(target, root / protected):
            raise RefusedBuildError(f"refused to write under {protected}: {target}")
    if target.exists():
        raise RefusedBuildError(f"out dir already exists: {target}")
    if inside(target, root):
        allowed = [root / name for name in config["build"]["allowed_out_roots"]]
        if not any(inside(target, base) and target != base for base in allowed):
            raise RefusedBuildError(f"out dir inside the repository must be under {allowed}")
    target.mkdir(parents=True)
    return target


def folder_hashes(folder: Path) -> dict[str, str]:
    if not folder.is_dir():
        return {}
    return {
        path.relative_to(folder).as_posix(): inputs.sha256_bytes(path.read_bytes())
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def guard_result(before: dict[str, str], after: dict[str, str]) -> str:
    return "PASS" if before == after and before else "FAIL"


def make_words(guarded, config: dict, figure_config: dict) -> cells.Words:
    words = cells.build_words(config, figure_config)
    words.orders["sets"] = list(config["display_order"]["sets"])
    words.station_order = registry.station_order(guarded, figure_config)
    return words


def table_output(slug: str, guarded, words, config, figure_config, repo_root) -> TableOutput:
    generic = parts.build_table(slug, config, guarded, words) if slug in config["parts"] else {}
    if slug == "stations":
        frame = registry.stations_frame(guarded, words, config, figure_config)
        return TableOutput(slug, {None: frame}, registry.stations_document(frame, words, config))
    if slug == "screening":
        return TableOutput(slug, {None: registry.screening_frame(guarded, words, config)})
    if slug == "qc_counts":
        return TableOutput(
            slug, {"rules": rules_tables.qc_rules_frame(guarded, words, config), **generic}
        )
    if slug == "sufficiency":
        frame = rules_tables.sufficiency_frame(guarded, words, config, figure_config)
        return TableOutput(slug, {None: frame}, rules_tables.sufficiency_document(frame, config))
    if slug == "variables":
        frame = variables.variables_frame(guarded, words, config)
        sizes = variables.set_sizes_frame(guarded, words, config)
        doc = variables.variables_document(frame, config)
        return TableOutput(slug, {None: frame, "set_sizes": sizes}, doc)
    if slug == "sample_accounting":
        rows = variables.modelling_rows_frame(guarded, words, config)
        return TableOutput(slug, {**generic, "modelling_rows": rows})
    if slug == "tuning":
        search = rules_tables.search_space_frame(guarded, words, config)
        return TableOutput(slug, {"a_search_space": search, **generic})
    if slug == "regimes":
        flagged = result_tables.regimes_parts(generic, config)
        return TableOutput(slug, flagged, result_tables.regimes_document(flagged, config))
    if slug == "software":
        found = software.software_parts(guarded, repo_root, config)
        return TableOutput(slug, found, software.software_document(found, config))
    if slug == "oot_main":
        return TableOutput(slug, generic, result_tables.oot_document(generic, words, config))
    return TableOutput(slug, generic)


def check_texts(table: TableOutput, config: dict) -> None:
    for frame in table.parts.values():
        rules.assert_clean_frame(frame, table.slug, config)
    if table.doc is not None:
        exempt = config["text_rules"]["exempt_document_columns"].get(table.slug, {})
        texts = []
        for index, block in enumerate(table.doc.blocks):
            skipped = set(exempt.get(index, []))
            texts += [block.label, *block.header]
            for row in block.rows:
                texts += [value for column, value in enumerate(row) if column not in skipped]
        rules.assert_clean_texts([text for text in texts if text], table.slug, config)
        missing = document.missing_glyph_texts(table.doc, config)
        if missing:
            raise RefusedBuildError(f"{table.slug}: glyphs missing from the font {missing}")


def dictionary_rows(name: str, frame: pd.DataFrame, config: dict) -> list[dict]:
    known = config["columns"]
    rows = []
    for column in frame.columns:
        if column not in known:
            raise DictionaryError(f"{name}: column {column} has no dictionary entry")
        entry = known[column]
        rows.append(
            {
                "file": name,
                "column": column,
                "meaning": entry["meaning"],
                "unit": entry.get("unit", ""),
            }
        )
    return rows


def write_table(table: TableOutput, target: Path, config: dict) -> list[dict]:
    rows = []
    for part, frame in table.parts.items():
        path = target / f"{settings.file_stem(table.slug, config, part)}.csv"
        cells.write_csv(frame, path, config)
        table.files.append(path.name)
        rows += dictionary_rows(path.name, frame, config)
    if table.doc is not None:
        path = target / f"{settings.file_stem(table.slug, config)}.docx"
        document.write(table.doc, path, config)
        table.files.append(path.name)
    return rows


def write_checksums(target: Path, config: dict) -> Path:
    list_path = target / config["build"]["checksums"]
    lines = [
        f"{inputs.sha256_bytes(path.read_bytes())}  {path.name}"
        for path in sorted(target.iterdir())
        if path.is_file() and path.name != list_path.name
    ]
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def assert_may_build(run_real: bool, allow_dirty: bool) -> dict:
    if not run_real:
        raise RefusedBuildError("a build reads the frozen files and needs --run-real")
    state = output.git_record(settings.REPO_ROOT)
    if state["dirty"] and not allow_dirty:
        raise RefusedBuildError("the tree is not clean; commit first or pass --allow-dirty")
    return state


def build(slugs, out_dir, config, repo_root, run_real, allow_dirty) -> Path:
    order = settings.check_table_map(config)
    state = assert_may_build(run_real, allow_dirty)
    figures_dir = Path(repo_root) / config["build"]["figures_guard_dir"]
    figures_before = folder_hashes(figures_dir)
    target = make_out_dir(Path(out_dir), config, repo_root)
    figure_config = settings.figure_words()
    guarded = sources.guard(config, repo_root)
    words = make_words(guarded, config, figure_config)
    chosen = [slug for slug in order if slug in slugs]
    dictionary = []
    items = []
    with Progress("tables", len(chosen)) as progress:
        for slug in chosen:
            table = table_output(slug, guarded, words, config, figure_config, repo_root)
            check_texts(table, config)
            dictionary += write_table(table, target, config)
            items.append(
                {"slug": slug, "number": config["tables"][slug]["number"], "files": table.files}
            )
            progress.step()
    columns = pd.DataFrame(dictionary, columns=DICTIONARY_COLUMNS)
    own = dictionary_rows(config["build"]["columns_file"], columns, config)
    columns = pd.concat([columns, pd.DataFrame(own, columns=DICTIONARY_COLUMNS)], ignore_index=True)
    rules.assert_clean_frame(columns, "columns", config)
    cells.write_csv(columns, target / config["build"]["columns_file"], config)
    figures_after = folder_hashes(figures_dir)
    record = {
        "kind": "supplementary tables",
        "build_id": config["build"]["build_id"],
        "tables": items,
        "git_head": state["head"],
        "git_dirty": state["dirty"],
        "git_dirty_files": state["dirty_files"],
        "allow_dirty": allow_dirty,
        "config_sha256": inputs.sha256_bytes(settings.CONFIG_PATH.read_bytes()),
        "inputs": guarded.record(),
        "figures_guard": {
            "folder": config["build"]["figures_guard_dir"],
            "files": len(figures_after),
            "result": guard_result(figures_before, figures_after),
        },
    }
    (target / config["build"]["provenance"]).write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_checksums(target, config)
    if record["figures_guard"]["result"] != "PASS":
        raise RefusedBuildError("the figures folder changed during the build")
    return target
