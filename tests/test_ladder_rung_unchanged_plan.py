import hashlib

from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import runner_plan as rp
from tests import support_ladder_rung as sl


def models_plan_csv_sha256(out_dir) -> str:
    inputs = rp.load_inputs()
    plan = rp.build_plan(inputs)
    paths = rp.write_plan(plan, rp.select(plan), out_dir, inputs["runner"]["files"])
    return hashlib.sha256(paths["plan"].read_bytes()).hexdigest()


def test_models_v1_plan_is_byte_identical(tmp_path):
    assert models_plan_csv_sha256(tmp_path) == sl.MODELS_V1_PLAN_SHA256


def test_models_v1_plan_is_unchanged_after_building_the_rung_plan(tmp_path):
    lp.build_rung_plan(lp.load_rung_config(), rp.load_inputs())
    assert models_plan_csv_sha256(tmp_path) == sl.MODELS_V1_PLAN_SHA256


def test_models_plan_counts_are_unchanged():
    plan = rp.build_plan(rp.load_inputs())
    assert len(plan.units) == 4114
    assert not any(unit.scenario == "rung_frozen_logo" for unit in plan.units)
