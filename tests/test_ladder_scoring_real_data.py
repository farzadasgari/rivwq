import re

import pytest

from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import ladder_scoring_run as lsr
from tests import support_ladder_scoring as sls
from tests import support_runner as support

CONFIG = sls.config()
MODELS = support.REPO_ROOT / CONFIG["inputs"]["models_run"]["dir"]
RUNG = support.REPO_ROOT / CONFIG["inputs"]["rung_run"]["dir"]

pytestmark = pytest.mark.skipif(
    not (MODELS / "plan.csv").is_file() or not (RUNG / "plan.csv").is_file(),
    reason="real run folders are not present",
)


@pytest.fixture(scope="module")
def summary():
    paths = lsr.Paths(MODELS, RUNG)
    return lsr.check_only(paths, sls.inputs(), CONFIG, sls.rs.rung(), support.REPO_ROOT)


def test_real_hash_only_check_counts_every_unit(summary):
    assert summary["units"][lsg.LADDER] == 768
    assert summary["units"][lsg.RUNG] == 288
    assert summary["units"][lsg.FROZEN_BO] == 36
    assert summary["per_target"][lsg.RUNG] == {"turbidity": 156, "dissolved_oxygen": 132}


def test_real_hash_only_check_verifies_rows_and_gives_a_digest(summary):
    assert summary["rows"]["ladder_test_rows_per_target"] == {
        "turbidity": 6915 * 6 * 2 * 6,
        "dissolved_oxygen": 6317 * 6 * 2 * 6,
    }
    assert summary["rows"]["rung_folds_checked"] == 24
    assert re.fullmatch("[0-9a-f]{64}", summary["digest"])
    assert summary["rung"]["tag_commit"] == sls.rung_commit()
