from __future__ import annotations

import re

import pandas as pd


class TextRuleError(ValueError):
    pass


def hits(text: str, config: dict) -> list[str]:
    return [
        pattern
        for pattern in config["text_rules"]["forbidden_patterns"]
        if re.search(pattern, text)
    ]


def exempt_columns(slug: str, config: dict) -> set[str]:
    return set(config["text_rules"]["exempt_columns"].get(slug, []))


def frame_problems(frame: pd.DataFrame, slug: str, config: dict) -> list[str]:
    exempt = exempt_columns(slug, config)
    problems = []
    for column in frame.columns:
        found = hits(str(column), config)
        if found:
            problems.append(f"header {column!r}: {found}")
        if column in exempt:
            continue
        for value in frame[column].astype(str):
            found = hits(value, config)
            if found:
                problems.append(f"{column} cell {value!r}: {found}")
    return problems


def text_problems(texts, config: dict) -> list[str]:
    problems = []
    for text in texts:
        found = hits(str(text), config)
        if found:
            problems.append(f"{text!r}: {found}")
    return problems


def assert_clean_frame(frame: pd.DataFrame, slug: str, config: dict) -> None:
    problems = frame_problems(frame, slug, config)
    if problems:
        raise TextRuleError(f"{slug}: " + "; ".join(problems[:10]))


def assert_clean_texts(texts, label: str, config: dict) -> None:
    problems = text_problems(texts, config)
    if problems:
        raise TextRuleError(f"{label}: " + "; ".join(problems[:10]))
