from __future__ import annotations

from pathlib import Path

import yaml

from rivwq.viz import settings as figure_settings

REPO_ROOT = figure_settings.REPO_ROOT
CONFIG_PATH = REPO_ROOT / "config" / "tables_supp.yaml"
EXPECTED_TABLES = 24


class TableMapError(ValueError):
    pass


def load(path: Path | None = None) -> dict:
    source = CONFIG_PATH if path is None else Path(path)
    return yaml.safe_load(source.read_text(encoding="utf-8"))


def figure_words() -> dict:
    return figure_settings.load()


def number_value(number: str) -> int:
    if not number.startswith("S") or not number[1:].isdigit():
        raise TableMapError(f"table number {number!r} is not of the form S<n>")
    return int(number[1:])


def check_table_map(config: dict) -> list[str]:
    tables = config["tables"]
    if len(tables) != EXPECTED_TABLES:
        raise TableMapError(f"the table map holds {len(tables)} tables, not {EXPECTED_TABLES}")
    numbers = [spec["number"] for spec in tables.values()]
    if len(set(numbers)) != len(numbers):
        raise TableMapError("a table number appears more than once")
    values = sorted(number_value(number) for number in numbers)
    if values != list(range(1, EXPECTED_TABLES + 1)):
        raise TableMapError("table numbers are not S1 to S24")
    forms = {spec["form"] for spec in tables.values()}
    if not forms <= {"document", "csv"}:
        raise TableMapError(f"unknown table forms {sorted(forms - {'document', 'csv'})}")
    return sorted(tables, key=lambda slug: number_value(tables[slug]["number"]))


def document_tables(config: dict) -> list[str]:
    return [
        slug for slug in check_table_map(config) if config["tables"][slug]["form"] == "document"
    ]


def file_stem(slug: str, config: dict, part: str | None = None) -> str:
    stem = f"{config['build']['file_prefix']}{slug}"
    return stem if part is None else f"{stem}_{part}"
