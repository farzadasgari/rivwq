import pytest

from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import rating_baseline_run as rbr
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_plan as rp
from tests import support_rating_baseline as srb

CONFIG = srb.config()
REPO = srb.REPO_ROOT
MODELS = REPO / "data" / "interim" / "validation_runner" / "runs" / "models_v1"
SPLITS = REPO / CONFIG["training_rows"]["splits_dir"]

pytestmark = pytest.mark.skipif(
    not (MODELS / "plan.csv").is_file() or not SPLITS.is_dir(),
    reason="real data folders are not present",
)


def test_frozen_bo_summaries_give_the_configured_rows():
    inputs = srb.inputs()
    runner = inputs["runner"]
    rows = {}
    for learner in rp.learners(inputs):
        for unit in rp.frozen_bo_units(inputs, learner):
            unit_dir = engine.unit_directory(MODELS, runner, unit.unit_id)
            _, summary = lg.marked_summary(unit_dir, unit.unit_id, runner)
            rows.setdefault(unit.target, set()).add(summary["rows_used"])
    assert rows == {
        target: {count} for target, count in CONFIG["training_rows"]["rows_used_final"].items()
    }


def test_guarded_loader_gives_the_configured_row_counts():
    inputs = srb.inputs()
    sources = rd.real_sources(REPO, SPLITS, inputs)
    loaded = rbr.load_rows(sources, inputs, CONFIG, "final")
    assert loaded["counts"] == CONFIG["training_rows"]["rows_used_final"]
    for target in CONFIG["targets"]:
        frame = loaded["rows"][target]
        assert frame["year"].between(2018, 2024).all()
        assert set(frame["site_no"]) <= set(rbr.station_list(inputs, target))


def test_rating_real_sources_equal_the_runner_real_sources():
    inputs = srb.inputs()
    assert rbr.real_sources(REPO, SPLITS, inputs) == rd.real_sources(REPO, SPLITS, inputs)
