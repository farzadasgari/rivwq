import pandas as pd
import pytest

from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import runner_engine as engine
from rivwq.validation import sensitivity_scoring_guards as ssg
from tests import support_runner as support
from tests import support_sensitivity_scoring as sss

CONFIG = sss.config()
MODELS = support.REPO_ROOT / CONFIG["inputs"]["models_run"]["dir"]

pytestmark = pytest.mark.skipif(
    not (MODELS / "plan.csv").is_file(), reason="real run folder is not present"
)


def test_real_plan_and_status_match_the_config():
    status = ssg.check_models_run(MODELS, sss.models_units(), sss.runner(), CONFIG)
    assert status["units"] == 4114
    assert status["units_failed"] == 0
    ids = set(pd.read_csv(MODELS / "plan.csv")["unit_id"])
    for name in ssg.GROUPS:
        assert {unit.unit_id for unit in sss.groups()[name]} <= ids


def test_real_summaries_give_the_configured_rows_per_scenario():
    summaries = {}
    for name in ssg.GROUPS:
        summaries[name] = {}
        for unit in sss.groups()[name]:
            unit_dir = engine.unit_directory(MODELS, sss.runner(), unit.unit_id)
            _, summaries[name][unit.unit_id] = lg.marked_summary(
                unit_dir, unit.unit_id, sss.runner()
            )
    rows = ssg.row_count_checks(sss.groups(), summaries, CONFIG)
    per_scenario = rows["sensitivity_test_rows_per_scenario"]
    assert per_scenario["without_cv_groups_kansas"] == {
        "turbidity": 5311 * 12,
        "dissolved_oxygen": 4690 * 12,
    }
    assert per_scenario["with_stations_09180500"] == {"dissolved_oxygen": 6466 * 12}
    assert rows["set_totals_checked"] == 196
