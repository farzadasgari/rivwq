from __future__ import annotations

import math

import numpy as np
import pandas as pd

LIST_SEPARATOR = ";"
LEVEL_TOLERANCE = 1e-12
GAIN_TOLERANCE = 1e-9


class FrameError(ValueError):
    pass


def ratio(delta):
    return np.exp(delta)


def gain_from_mean_delta(mean_delta: float) -> float:
    return 1.0 - math.exp(mean_delta)


def gain_interval(delta_lower: float, delta_upper: float) -> tuple[float, float]:
    return gain_from_mean_delta(delta_upper), gain_from_mean_delta(delta_lower)


def assert_gain_matches(mean_delta: float, gain: float, name: str) -> None:
    if abs(gain_from_mean_delta(mean_delta) - gain) > GAIN_TOLERANCE:
        raise FrameError(f"gain of {name} does not equal 1 - exp(mean delta)")


def select(frame: pd.DataFrame, **filters) -> pd.DataFrame:
    mask = pd.Series(True, index=frame.index)
    for column, value in filters.items():
        if column not in frame.columns:
            raise FrameError(f"column {column} is missing")
        if isinstance(value, list | tuple | set):
            mask &= frame[column].isin(list(value))
        else:
            mask &= frame[column] == value
    return frame[mask]


def one_row(frame: pd.DataFrame, **filters) -> pd.Series:
    rows = select(frame, **filters)
    if len(rows) != 1:
        raise FrameError(f"expected one row for {filters}, found {len(rows)}")
    return rows.iloc[0]


def split_list(text) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    return text.split(LIST_SEPARATOR)


def display(config: dict, kind: str, code: str) -> str:
    names = config["display_names"][kind]
    if code not in names:
        raise FrameError(f"no display name for {kind} {code}")
    return names[code]


def group_order(config: dict, groups) -> list[str]:
    unique = sorted(set(groups))
    return sorted(unique, key=lambda group: display(config, "groups", group).lower())


def level_percent(level: float) -> int:
    percent = round(float(level) * 100)
    if abs(float(level) - percent / 100) > LEVEL_TOLERANCE:
        raise FrameError(f"level {level} is not a whole percent")
    return percent


def level_text(level: float) -> str:
    return f"{level_percent(level)}%"


def same_level(level: float, wanted: float) -> bool:
    return abs(float(level) - float(wanted)) <= LEVEL_TOLERANCE


def comparison_parts(comparison: str) -> tuple[str, str]:
    model, reference = comparison.split("_vs_")
    return model, reference
