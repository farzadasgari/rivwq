from __future__ import annotations

import re
import string


class TextRuleError(ValueError):
    pass


class MissingValueError(KeyError):
    pass


class StrictValues(dict):
    def __missing__(self, key):
        raise MissingValueError(f"no value for placeholder {key}")


def forbidden_hits(text: str, config: dict) -> list[str]:
    return [
        pattern
        for pattern in config["text_rules"]["forbidden_patterns"]
        if re.search(pattern, text)
    ]


def placeholder_hits(text: str, config: dict) -> list[str]:
    return re.findall(config["text_rules"]["placeholder_pattern"], text)


def assert_visible_clean(texts, config: dict) -> None:
    problems = []
    for text in texts:
        hits = forbidden_hits(text, config)
        if hits:
            problems.append(f"forbidden {hits} in {text!r}")
        left = placeholder_hits(text, config)
        if left:
            problems.append(f"unfilled {left} in {text!r}")
    if problems:
        raise TextRuleError("; ".join(problems))


def template_fields(template: str) -> list[str]:
    return [field for _, field, _, _ in string.Formatter().parse(template) if field]


def fill(template: str, values: dict, config: dict) -> str:
    text = template.format_map(StrictValues(values))
    left = placeholder_hits(text, config)
    if left:
        raise TextRuleError(f"unfilled {left} in {text!r}")
    return text


def number(value: float, kind: str, config: dict) -> str:
    digits = config["digits"][kind]
    text = f"{float(value):.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text


def count(value: int, config: dict) -> str:
    return f"{int(value):,}".replace(",", config["digits"]["thousands_separator"])


def p_value(value: float, config: dict) -> str:
    floor = config["digits"]["p_value_floor"]
    if float(value) < floor:
        return f"< {floor}"
    return number(value, "p_value", config)


def status_lines(sources, config: dict) -> list[str]:
    lines = []
    for source in sources:
        for key in config["source_status"][source]:
            line = config["status_lines"][key]
            if line not in lines:
                lines.append(line)
    return lines


def status_sentence(lines: list[str]) -> str:
    return "Status: " + "; ".join(lines) + "."


def caption(sentences: list[str], sources, config: dict, extra_status: list[str] | None = None):
    lines = status_lines(sources, config)
    for key in extra_status or []:
        line = config["status_lines"][key]
        if line not in lines:
            lines.append(line)
    return " ".join([*sentences, status_sentence(lines)])


def assert_status_present(caption_text: str, sources, config: dict) -> None:
    missing = [line for line in status_lines(sources, config) if line not in caption_text]
    if missing:
        raise TextRuleError(f"caption lacks status lines {missing}")
