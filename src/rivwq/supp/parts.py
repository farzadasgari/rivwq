from __future__ import annotations

import pandas as pd

from rivwq.supp import cells, sources

LIST_KINDS = {"group_list": "group"}
PLAIN_KINDS = {"station"}
CONSTANT = "="


class PartSpecError(ValueError):
    pass


def split_source(text: str) -> tuple[str, str]:
    source, file_name = text.split("/", 1)
    return source, file_name


def filtered(frame: pd.DataFrame, rules: dict) -> pd.DataFrame:
    kept = frame
    for column, allowed in (rules or {}).items():
        if column not in kept.columns:
            raise PartSpecError(f"filter column {column} is missing")
        kept = kept[kept[column].isin([str(value) for value in allowed])]
    return kept.reset_index(drop=True)


def raw_column(frame: pd.DataFrame, source_column: str) -> pd.Series:
    if source_column.startswith(CONSTANT):
        return pd.Series([source_column[1:]] * len(frame), dtype=object)
    if source_column not in frame.columns:
        raise PartSpecError(f"source column {source_column} is missing")
    return frame[source_column].astype(str).reset_index(drop=True)


def shown_column(raw: pd.Series, kind: str | None, words: cells.Words) -> pd.Series:
    if kind is None or kind in PLAIN_KINDS:
        return raw
    if kind in LIST_KINDS:
        return raw.map(lambda value: words.words(LIST_KINDS[kind], value))
    return raw.map(lambda value: "" if value == "" else words.word(kind, value))


def rank_key(raw: pd.Series, kind: str | None, words: cells.Words) -> pd.Series:
    if kind is not None and kind not in LIST_KINDS:
        return raw.map(lambda value: len(raw) * 10 if value == "" else words.rank(kind, value))
    numeric = pd.to_numeric(raw, errors="coerce")
    if numeric.notna().all():
        return numeric
    return raw


def one_source(spec: dict, guarded, words: cells.Words) -> tuple[pd.DataFrame, pd.DataFrame]:
    source, file_name = split_source(spec["source"])
    frame = filtered(sources.text_table(guarded, source, file_name), spec.get("filter"))
    shown = {}
    keys = {}
    for item in spec["columns"]:
        name, source_column = item[0], item[1]
        kind = item[2] if len(item) > 2 else None
        raw = raw_column(frame, source_column)
        shown[name] = shown_column(raw, kind, words)
        keys[name] = rank_key(raw, kind, words)
    return pd.DataFrame(shown), pd.DataFrame(keys)


def build(spec: dict, guarded, words: cells.Words) -> pd.DataFrame:
    pieces = spec["sources"] if "sources" in spec else [spec]
    shown_parts = []
    key_parts = []
    for piece in pieces:
        shown, keys = one_source({**spec, **piece}, guarded, words)
        shown_parts.append(shown)
        key_parts.append(keys)
    names = [list(part.columns) for part in shown_parts]
    if any(columns != names[0] for columns in names):
        raise PartSpecError("concatenated sources give different columns")
    shown = pd.concat(shown_parts, ignore_index=True)
    keys = pd.concat(key_parts, ignore_index=True)
    order = spec.get("sort", [])
    if order:
        keys = keys.astype({column: object for column in order})
        positions = keys.sort_values(order, kind="mergesort").index
        shown = shown.loc[positions].reset_index(drop=True)
    return shown


def build_table(slug: str, config: dict, guarded, words: cells.Words) -> dict[str, pd.DataFrame]:
    found = {}
    for spec in config["parts"][slug]:
        found[spec.get("part")] = build(spec, guarded, words)
    return found
