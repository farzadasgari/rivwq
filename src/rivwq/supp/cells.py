from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
NUMBER = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")
TRUE_MINUS = "−"
FOLD = "fold"


class UnknownValueError(KeyError):
    pass


class CellFormatError(ValueError):
    pass


@dataclass
class Words:
    maps: dict[str, dict[str, str]]
    orders: dict[str, list[str]]
    basin_pattern: str
    station_order: list[str] = field(default_factory=list)

    def word(self, kind: str, raw: str) -> str:
        if kind == "group" and re.fullmatch(self.basin_pattern, raw):
            return raw
        if kind == FOLD:
            if raw in self.maps["group"]:
                return self.maps["group"][raw]
            return self.maps["fold_extra"].get(raw, raw)
        names = self.maps[kind]
        if raw not in names:
            raise UnknownValueError(f"no {kind} word for {raw!r}")
        return names[raw]

    def words(self, kind: str, raw: str, separator: str = ";") -> str:
        if raw == "":
            return ""
        return "; ".join(self.word(kind, part) for part in raw.split(separator))

    def rank(self, kind: str, raw: str):
        if kind == FOLD:
            if raw in self.maps["group"]:
                return (0, self.rank("group", raw), "")
            return (1, 0, raw)
        if kind == "station":
            return (
                self.station_order.index(raw)
                if raw in self.station_order
                else len(self.station_order)
            )
        order = self.orders.get(kind) or list(self.maps[kind])
        if kind == "group" and raw not in order:
            return len(order)
        if raw not in order:
            raise UnknownValueError(f"no {kind} rank for {raw!r}")
        return order.index(raw)


def group_order(figure_config: dict, extra: dict[str, str]) -> list[str]:
    names = {**figure_config["display_names"]["groups"], **extra}
    return sorted(names, key=lambda group: names[group].lower())


def build_words(config: dict, figure_config: dict) -> Words:
    shown = figure_config["display_names"]
    names = config["names"]
    maps = {kind: dict(values) for kind, values in config["vocab"].items()}
    maps["targets"] = dict(shown["targets"])
    maps["learners"] = {**shown["learners"], "none": ""}
    maps["scenarios"] = dict(shown["scenario_short"])
    maps["sets"] = {**shown["sets"], **names["sets_extra"]}
    maps["group"] = {**shown["groups"], **names["extra_groups"]}
    maps["layer"] = dict(names["layers"])
    maps["period"] = dict(names["periods"])
    maps["outcome"] = dict(names["outcomes"])
    maps["rule_outcome"] = dict(names["rule_outcomes"])
    maps["agreement"] = dict(names["agreement"])
    maps["scenario_code"] = {
        code: maps["scenarios"][key] for code, key in names["scenarios_by_code"].items()
    }
    maps["scenario_name"] = {
        name: maps["scenarios"][key] for name, key in names["scenarios_by_name"].items()
    }
    orders = {
        "targets": list(config["display_order"]["targets"]),
        "learners": [*config["display_order"]["learners"], "none"],
        "scenario_code": list(names["scenarios_by_code"]),
        "scenario_name": list(names["scenarios_by_name"]),
        "group": group_order(figure_config, names["extra_groups"]),
    }
    return Words(maps=maps, orders=orders, basin_pattern=names["basin_pattern"])


def is_flag_column(values: pd.Series, config: dict) -> bool:
    spec = config["csv"]
    flags = set(spec["source_true"]) | set(spec["source_false"])
    present = [value for value in values if value != ""]
    return bool(present) and all(value in flags for value in present)


def flags_as_text(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    spec = config["csv"]
    mapping = {value: spec["true_text"] for value in spec["source_true"]}
    mapping |= {value: spec["false_text"] for value in spec["source_false"]}
    result = frame.copy()
    for column in result.columns:
        if is_flag_column(result[column], config):
            result[column] = result[column].map(lambda value: mapping.get(value, value))
    return result


def csv_problems(frame: pd.DataFrame, config: dict) -> list[str]:
    refused = set(config["csv"]["refused_cells"])
    problems = []
    for column in frame.columns:
        if column != column.lower() or " " in column:
            problems.append(f"column name {column!r} is not snake_case")
        for value in frame[column]:
            if not isinstance(value, str):
                problems.append(f"{column}: cell {value!r} is not text")
                break
            if value in refused:
                problems.append(f"{column}: refused cell {value!r}")
                break
            if TRUE_MINUS in value and NUMBER.match(value.replace(TRUE_MINUS, "-")):
                problems.append(f"{column}: true minus in a numeric cell")
                break
            if THOUSANDS.match(value):
                problems.append(f"{column}: thousands separator in {value!r}")
                break
    return problems


def write_csv(frame: pd.DataFrame, path: Path, config: dict) -> Path:
    shown = flags_as_text(frame, config)
    problems = csv_problems(shown, config)
    if problems:
        raise CellFormatError(f"{path.name}: " + "; ".join(problems))
    shown.to_csv(path, index=False, encoding=config["csv"]["encoding"], lineterminator="\n")
    return path


def signed(shown: str, config: dict) -> str:
    if shown.startswith("-"):
        return config["document"]["minus"] + shown[1:]
    return shown


def decimal(raw: str, kind: str, config: dict) -> str:
    if raw == "":
        return ""
    digits = config["document"]["digits"][kind]
    shown = f"{float(raw):.{digits}f}"
    if float(shown) == 0:
        shown = shown.lstrip("-")
    return signed(shown, config)


def count(raw: str, config: dict) -> str:
    if raw == "":
        return ""
    value = float(raw)
    if value != int(value):
        raise CellFormatError(f"count {raw!r} is not a whole number")
    whole = int(value)
    if len(str(abs(whole))) >= config["document"]["thousands_min_digits"]:
        return f"{whole:,}"
    return str(whole)


def percent(raw_share: str, config: dict) -> str:
    if raw_share == "":
        return ""
    digits = config["document"]["digits"]["share_percent"]
    return f"{100 * float(raw_share):.{digits}f}%"


def interval(lower: str, upper: str, kind: str, config: dict) -> str:
    if lower == "" or upper == "":
        return ""
    joiner = config["document"]["interval_joiner"]
    return decimal(lower, kind, config) + joiner + decimal(upper, kind, config)


def with_interval(value: str, lower: str, upper: str, kind: str, config: dict) -> str:
    if value == "":
        return ""
    shown = decimal(value, kind, config)
    if lower == "" or upper == "":
        return shown
    return f"{shown} ({interval(lower, upper, kind, config)})"
