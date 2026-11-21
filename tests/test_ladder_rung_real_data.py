import collections
import hashlib

import pandas as pd
import pytest

from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import ladder_rung_run as lr
from rivwq.validation import runner_plan as rp
from tests import support_ladder_rung as sl
from tests import support_runner as support

MODELS_RUN = support.REPO_ROOT / "data" / "interim" / "validation_runner" / "runs" / "models_v1"
SPLITS_DIR = support.REPO_ROOT / "data" / "interim" / "validation_splits" / "gee_20261109"
EXPECTED = {"turbidity": 6915, "dissolved_oxygen": 6317}

pytestmark = pytest.mark.skipif(
    not (MODELS_RUN / "plan.csv").exists() or not SPLITS_DIR.exists(),
    reason="the models_v1 run folder or the split files are not present",
)


def test_models_v1_plan_csv_has_the_recorded_hash():
    digest = hashlib.sha256((MODELS_RUN / "plan.csv").read_bytes()).hexdigest()
    assert digest == sl.MODELS_V1_PLAN_SHA256


def test_models_v1_is_the_finished_source_run():
    record = lg.check_models_run(MODELS_RUN, sl.rung(), support.settings())
    assert record["run_id"] == "models_v1"
    assert record["units_done"] == record["units_total"] == 4114


def test_every_needed_frozen_bo_unit_has_a_marker_and_matching_rows():
    sources = lg.frozen_bo_sources(
        MODELS_RUN, sl.rung(), sl.plan().units, support.settings(), verify_hashes=False
    )
    assert len(sources) == 24
    rows = collections.Counter(entry["rows_used"] for entry in sources.values())
    assert rows == {6915: 12, 6317: 12}
    assert all(entry["hashes_verified"] is False for entry in sources.values())


def test_headline_refit_rows_add_up_to_the_expected_totals():
    rows = lg.headline_rows(MODELS_RUN, sl.rung(), sl.plan().units, support.settings())
    for target, expected in EXPECTED.items():
        assert sum(entry["test_rows"] for entry in rows[target].values()) == expected
        planned = sorted({unit.fold for unit in sl.plan().units if unit.target == target})
        assert sorted(rows[target]) == planned


def test_split_files_hold_the_planned_folds_and_enough_rows():
    folds = lr.split_fold_counts(SPLITS_DIR, sl.rung(), support.inputs())
    rows = lg.headline_rows(MODELS_RUN, sl.rung(), sl.plan().units, support.settings())
    inputs = support.inputs()
    for target in EXPECTED:
        assert folds[target]["folds"] == rp.headline_folds(inputs, target)
        before = folds[target]["test_rows_before_complete_case"]
        for fold, entry in rows[target].items():
            assert before[fold] >= entry["test_rows"]


def test_rung_units_are_not_in_the_models_v1_plan():
    planned = set(pd.read_csv(MODELS_RUN / "plan.csv", usecols=["unit_id"])["unit_id"])
    assert not planned & {unit.unit_id for unit in sl.plan().units}
    assert set(sl.plan().records["frozen_bo_units"]) <= planned
