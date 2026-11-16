import copy

import numpy as np
import pandas as pd

from rivwq.validation import amendments, splits

GROUP = splits.CV_GROUP
SITE = splits.SITE
DATE = splits.DATE
OBSERVED = "observed"
FULL = "Full"
REFERENCE = "R"
ROWS = 40
REFERENCE_PREDICTION = 1.0
S_H_PREDICTION = 1.5
S_PREDICTION = 2.0


def settings() -> dict:
    return splits.load_config()


def amendment_settings() -> dict:
    return amendments.load_amendments()


def with_seed(base: dict, seed: int) -> dict:
    changed = copy.deepcopy(base)
    changed["bootstrap"]["seed"] = seed
    return changed


def group_frame(name: str, delta: float, rows: int, start: str = "2020-01-01") -> pd.DataFrame:
    return pd.DataFrame(
        {
            GROUP: name,
            SITE: f"{name}_site",
            DATE: pd.date_range(start, periods=rows, freq="D"),
            OBSERVED: 0.0,
            REFERENCE: REFERENCE_PREDICTION,
            FULL: float(np.exp(delta / 2.0)),
            "S_H": S_H_PREDICTION,
            "S": S_PREDICTION,
        }
    )


def frame_with_deltas(deltas: dict, rows: dict | None = None) -> pd.DataFrame:
    counts = rows or {}
    parts = [group_frame(name, delta, counts.get(name, ROWS)) for name, delta in deltas.items()]
    return pd.concat(parts, ignore_index=True)


def named_deltas(values: list[float]) -> dict:
    return {f"g{index:02d}": value for index, value in enumerate(values)}
