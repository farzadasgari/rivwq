from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import rating_baseline as rb
from rivwq.validation import rating_baseline_run as rbr
from tests import support_runner as support

REPO_ROOT = support.REPO_ROOT
DATES_PER_YEAR = 6
STATION_SEED = 20261123
INPUTS: dict = {}


def inputs() -> dict:
    if not INPUTS:
        INPUTS.update(support.inputs())
    return INPUTS


def config() -> dict:
    return rb.load_config()


def config_copy() -> dict:
    return copy.deepcopy(config())


def station_frame(
    n: int, intercept: float, slope: float, site_no: str = "00000001", seed: int = STATION_SEED
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            rb.ROW_INDEX: np.arange(n, dtype="int64"),
            rb.SITE: site_no,
            "log_q_spec": rng.normal(size=n),
        }
    )
    for name in config()["harmonics"]:
        frame[name] = rng.normal(size=n)
    frame[rb.OBSERVED] = intercept + slope * frame["log_q_spec"]
    return frame


def synthetic_sources(root: Path):
    saved = support.DATES_PER_YEAR
    support.DATES_PER_YEAR = DATES_PER_YEAR
    try:
        return support.write_synthetic_sources(root, support.synthetic_tables())
    finally:
        support.DATES_PER_YEAR = saved


def run(sources, root: Path, mode: str, name: str = "out") -> dict:
    return rbr.run(sources, inputs(), config(), mode, root / name, False)
