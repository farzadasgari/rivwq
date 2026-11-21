import collections

import numpy as np
import pytest

from rivwq.validation import features as ft
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import ladder_rung_plan as lp
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import REFIT_ONLY
from tests import support_ladder_rung as sl
from tests import support_runner as support

TARGETS = ["turbidity", "dissolved_oxygen"]
LEARNERS = ["random_forest", "hist_gradient_boosting"]
SETS = ["S", "S_H", "R", "O", "O_S", "Full"]
FOLDS = {"turbidity": 13, "dissolved_oxygen": 11}
RUNG_PLAN_SHA256 = "f4f7204eb1486130b2c44a0fbd7a8e0d3ceabe06038c348d965c8640323c2737"


def test_plan_has_288_units():
    assert len(sl.plan().units) == 288
    assert sl.rung()["expected_units"] == 288


def test_units_per_target_learner_set_and_fold():
    units = sl.plan().units
    per_target = collections.Counter(unit.target for unit in units)
    assert per_target == {"turbidity": 156, "dissolved_oxygen": 132}
    assert collections.Counter(unit.learner for unit in units) == {name: 144 for name in LEARNERS}
    cells = collections.Counter((unit.target, unit.learner, unit.feature_set) for unit in units)
    assert set(cells) == {(t, lr, s) for t in TARGETS for lr in LEARNERS for s in SETS}
    for (target, _, _), count in cells.items():
        assert count == FOLDS[target]


def test_folds_are_the_headline_cv_groups():
    inputs = support.inputs()
    for target in TARGETS:
        folds = sorted({unit.fold for unit in sl.plan().units if unit.target == target})
        assert folds == rp.headline_folds(inputs, target)
        assert len(folds) == FOLDS[target]


def test_unit_ids_are_unique_stable_and_follow_the_runner_format():
    first = [unit.unit_id for unit in sl.plan().units]
    again = [unit.unit_id for unit in lp.build_rung_plan(sl.fresh_rung(), support.inputs()).units]
    assert first == again
    assert len(set(first)) == 288
    for unit in sl.plan().units:
        expected = rp.unit_id(
            REFIT_ONLY, unit.target, unit.learner, unit.feature_set, "rung_frozen_logo", unit.fold
        )
        assert unit.unit_id == expected
    assert rp.plan_hash(sl.plan().units) == RUNG_PLAN_SHA256


def test_example_unit_id():
    ids = {unit.unit_id for unit in sl.plan().units}
    assert "refit_only__turbidity__random_forest__Full__rung_frozen_logo__kansas" in ids


def test_no_fchl_no_floors_no_bo_and_no_headline_unit():
    units = sl.plan().units
    assert {unit.target for unit in units} == set(TARGETS)
    assert {unit.kind for unit in units} == {REFIT_ONLY}
    assert {unit.scenario for unit in units} == {"rung_frozen_logo"}
    assert all(not unit.scenario.startswith("leakage_ladder_") for unit in units)
    assert {unit.learner for unit in units} == set(LEARNERS)


def test_every_unit_refits_five_seeds_with_frozen_hyperparameters_and_no_engine_dependency():
    for unit in sl.plan().units:
        assert unit.fits == 5
        assert unit.inner_folds == 0
        assert unit.depends_on is None
        assert unit.hyperparameters_run == "frozen"
    assert sl.plan().seeds == [0, 1, 2, 3, 4]


def test_hyperparameters_come_from_the_frozen_bo_of_the_same_target_learner_and_set():
    inputs = support.inputs()
    sources = sl.plan().records["hyperparameter_sources"]
    for unit in sl.plan().units:
        expected = rp.frozen_bo_id(inputs, unit.target, unit.learner, unit.feature_set)
        assert sources[unit.unit_id] == expected
        assert expected == f"bo__{unit.target}__{unit.learner}__{unit.feature_set}__frozen__all"
    assert len(sl.plan().records["frozen_bo_units"]) == 24


def test_frozen_bo_units_exist_in_the_models_plan():
    models_ids = {unit.unit_id for unit in support.plan().units}
    assert set(sl.plan().records["frozen_bo_units"]) <= models_ids


def test_rung_unit_ids_are_not_in_the_models_plan():
    models_ids = {unit.unit_id for unit in support.plan().units}
    assert not models_ids & {unit.unit_id for unit in sl.plan().units}


def test_expected_held_out_rows_are_recorded():
    assert sl.rung()["expected_test_rows"] == {"turbidity": 6915, "dissolved_oxygen": 6317}
    assert sl.plan().records["expected_test_rows"] == sl.rung()["expected_test_rows"]


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("targets", ["turbidity", "dissolved_oxygen", "fchl"], "fchl"),
        ("feature_sets", ["S", "R"], "feature sets"),
        ("seeds", [0, 1, 2], "seeds"),
        ("learners", ["random_forest"], "learners"),
        ("scenario", "leakage_ladder_rung", "collides"),
        ("scenario", "headline", "collides"),
        ("headline_unit", True, "no headline unit"),
        ("floor_units", True, "no floor unit"),
        ("run_id", "models_v1", "source run id"),
        ("expected_units", 287, "config expects 287"),
    ],
)
def test_config_that_differs_from_the_registration_is_refused(key, value, message):
    config = sl.fresh_rung()
    config[key] = value
    with pytest.raises(lp.RungConfigError, match=message):
        lp.build_rung_plan(config, support.inputs())


def test_wrong_fold_count_is_refused():
    config = sl.fresh_rung()
    config["fold_source"]["folds"]["turbidity"] = 12
    with pytest.raises(lp.RungConfigError, match="13 headline folds"):
        lp.build_rung_plan(config, support.inputs())


def test_fold_source_is_the_headline_split_file():
    config = sl.rung()
    assert lp.split_file_name(config, "turbidity") == (
        "headline_leave_one_cv_group_out__turbidity.parquet"
    )
    unit = sl.plan().units[0]
    names = md.split_names(lj.data_unit(unit), support.inputs())
    assert names == [lp.split_file_name(config, unit.target)]


@pytest.mark.parametrize("target", TARGETS)
def test_rows_per_fold_are_the_split_file_rows_restricted_to_complete_cases(model_sources, target):
    inputs = support.inputs()
    units = sl.pick("random_forest", target, "Full")
    split = ft.read_split(
        model_sources.splits_dir / lp.split_file_name(sl.rung(), target), inputs["settings"]
    )
    held_out = []
    for unit in units:
        data = md.load_unit_data(lj.data_unit(unit), model_sources, inputs)
        (fold,) = data.folds
        rows = split[split["fold"].astype(str) == unit.fold]
        test = np.intersect1d(rows.loc[rows["role"] == sp.TEST, sp.ROW_INDEX], data.rows)
        train = np.intersect1d(rows.loc[rows["role"] == sp.TRAIN, sp.ROW_INDEX], data.rows)
        assert np.array_equal(fold.test, test)
        assert np.array_equal(fold.train, train)
        assert not np.intersect1d(fold.train, fold.test).size
        held_out.append(fold.test)
    combined = np.concatenate(held_out)
    assert len(combined) == len(np.unique(combined)) == len(data.rows)


def test_rung_rows_equal_the_headline_refit_rows(model_sources):
    inputs = support.inputs()
    for unit in sl.pick("hist_gradient_boosting", "dissolved_oxygen", "S", folds=3):
        rung_data = md.load_unit_data(lj.data_unit(unit), model_sources, inputs)
        headline = next(
            item
            for item in support.plan().units
            if item.kind == "refit"
            and (item.target, item.learner, item.feature_set, item.fold)
            == (unit.target, unit.learner, unit.feature_set, unit.fold)
        )
        headline_data = md.load_unit_data(headline, model_sources, inputs)
        assert np.array_equal(rung_data.folds[0].test, headline_data.folds[0].test)
        assert np.array_equal(rung_data.folds[0].train, headline_data.folds[0].train)


def test_plan_files_are_written(tmp_path):
    paths = lp.write_plan(sl.plan(), tmp_path, support.settings()["files"])
    assert sorted(path.name for path in paths.values()) == [
        "plan.csv",
        "plan_counts.csv",
        "plan_records.json",
    ]
    assert len(paths["plan"].read_text(encoding="utf-8").splitlines()) == 289
