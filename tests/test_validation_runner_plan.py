import json
import math

import pandas as pd
import pytest

from rivwq.validation import features as ft
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, FLOOR, REFIT, REFIT_ONLY
from tests import support_runner as support

LEARNERS = ["random_forest", "hist_gradient_boosting"]
HEADLINE_TARGETS = ["turbidity", "dissolved_oxygen"]
REPORT_09_SPLIT_FOLDS_PER_SET_WITHOUT_DN = 184 - 24
REPORT_09_LADDER_FOLDS_PER_SET = 64
REPORT_09_VARIANT_UNITS_PER_LEARNER = 240


def inputs():
    return support.inputs()


def plan():
    return support.plan()


def units(**match):
    return [
        unit
        for unit in plan().units
        if all(getattr(unit, name) == value for name, value in match.items())
    ]


def settings():
    return inputs()["settings"]


def models():
    return inputs()["models"]


def bo_set_count():
    return len(settings()["features"]["sets"])


def cv_groups(target):
    return settings()["targets"][target]["cv_groups"]


def year_count():
    return len(sp.training_years(settings()))


def fchl_outer_folds():
    return settings()["splits"]["fchl"]["station_folds"] + year_count()


def core_sites(target):
    return [
        site
        for site, info in inputs()["sites"].items()
        if info["layer"] == "core" and info["targets"].get(target)
    ]


def distinct(field, target, without=None):
    return len({inputs()["sites"][s][field] for s in core_sites(target) if s != without})


def split_sensitivity_folds(target):
    rules = settings()["splits"]["sensitivities"]
    groups = cv_groups(target)
    station = str(rules["without_stations"][0])
    folds = 2 * groups
    folds += groups - len(rules["without_cv_groups"])
    folds += distinct("cv_group", target, without=station)
    folds += distinct("river_group", target) + distinct("basin_group", target)
    if target in models()["refit_only"]["rules"]["with_stations"]["targets"]:
        added = {inputs()["sites"][str(s)]["cv_group"] for s in rules["with_stations"]}
        folds += len(added | {inputs()["sites"][s]["cv_group"] for s in core_sites(target)})
    return folds


def ladder_folds():
    ladder = settings()["splits"]["leakage_ladder"]
    return year_count() + ladder["random_folds"] * len(ladder["seeds"])


def variant_set_count():
    features = settings()["features"]
    added = ft.added_feature_sets(settings(), inputs()["amendments"])
    count = len(features["sensitivity_r0"]["sets"])
    count += len(features["ablations"]["drop_one_group"]) + 1
    return count + len(added)


def test_ten_variant_sets_as_in_report_09():
    assert variant_set_count() == 10


def expected_counts():
    sets = bo_set_count()
    expected = {}
    for learner in LEARNERS:
        for target in HEADLINE_TARGETS:
            headline_bo = cv_groups(target) * sets
            expected[(target, learner, BO)] = headline_bo + sets
            expected[(target, learner, REFIT)] = headline_bo
            expected[(target, learner, REFIT_ONLY)] = (
                sets * split_sensitivity_folds(target)
                + sets * ladder_folds()
                + variant_set_count() * cv_groups(target)
            )
        fchl_bo = fchl_outer_folds() * sets
        expected[("fchl", learner, BO)] = fchl_bo + sets
        expected[("fchl", learner, REFIT)] = fchl_bo
    return expected


def test_unit_counts_per_target_learner_and_kind_equal_the_plan_files():
    counts = rp.count_frame(plan().units)
    found = {
        (row.target, row.learner, row.kind): row.units
        for row in counts.itertuples()
        if row.kind != FLOOR
    }
    assert found == expected_counts()


def test_known_totals():
    assert len(plan().units) == 4114
    assert sum(unit.fits for unit in plan().units if unit.kind != FLOOR) == 228540


def test_refit_only_counts_match_report_09_without_the_dn_flag_folds():
    for learner in LEARNERS:
        split = [u for u in units(learner=learner, phase=rp.REFIT_ONLY_PHASE, feature_set="Full")]
        ladder = [u for u in units(learner=learner, rule=rp.LADDER_RULE, feature_set="Full")]
        variants = [u for u in units(learner=learner) if u.rule in rp.VARIANT_RULES]
        assert len(split) == REPORT_09_SPLIT_FOLDS_PER_SET_WITHOUT_DN
        assert len(ladder) == REPORT_09_LADDER_FOLDS_PER_SET
        assert len(variants) == REPORT_09_VARIANT_UNITS_PER_LEARNER


@pytest.mark.parametrize(
    ("target", "scenario", "outer", "inner"),
    [
        ("turbidity", "headline", 13, 12),
        ("dissolved_oxygen", "headline", 11, 10),
        ("fchl", "fchl_leave_one_station_out", 4, 3),
        ("fchl", "fchl_leave_year_out", 7, 6),
    ],
)
def test_headline_and_fchl_fold_counts(target, scenario, outer, inner):
    for learner in LEARNERS:
        bo = units(kind=BO, target=target, scenario=scenario, learner=learner, feature_set="R")
        assert len(bo) == outer
        assert {unit.inner_folds for unit in bo} == {inner}


def test_fchl_inner_totals_are_twelve_and_forty_two():
    bo = units(kind=BO, target="fchl", learner="random_forest", feature_set="S")
    by_scheme = {}
    for unit in bo:
        by_scheme[unit.scenario] = by_scheme.get(unit.scenario, 0) + unit.inner_folds
    assert by_scheme["fchl_leave_one_station_out"] == 12
    assert by_scheme["fchl_leave_year_out"] == 42


def test_headline_inner_totals_are_156_and_110():
    for target, total in (("turbidity", 156), ("dissolved_oxygen", 110)):
        bo = units(kind=BO, target=target, scenario="headline", learner="random_forest")
        assert sum(unit.inner_folds for unit in bo if unit.feature_set == "O") == total


@pytest.mark.parametrize(
    ("target", "inner"), [("turbidity", 13), ("dissolved_oxygen", 11), ("fchl", 7)]
)
def test_frozen_inner_folds(target, inner):
    frozen = units(kind=BO, target=target, scenario=rp.FROZEN)
    assert {unit.inner_folds for unit in frozen} == {inner}
    assert {unit.fold for unit in frozen} == {settings_runner()["frozen_bo_fold"]}


def settings_runner():
    return inputs()["runner"]


def test_frozen_bo_count_equals_targets_times_sets_times_learners():
    frozen_targets = models()["bo_runs"]["frozen"]["targets"]
    learners = models()["bo_runs"]["learners"]
    expected = len(frozen_targets) * bo_set_count() * len(learners)
    assert expected == 36
    assert len(units(kind=BO, scenario=rp.FROZEN)) == expected


def test_frozen_bo_has_no_refit_unit():
    frozen_ids = {unit.unit_id for unit in units(kind=BO, scenario=rp.FROZEN)}
    assert not [unit for unit in units(kind=REFIT) if unit.depends_on in frozen_ids]


def test_floor_count_equals_targets_references_schemes_and_outer_folds():
    references = inputs()["names"][models()["floors"]["references_pointer"]]
    outer = sum(cv_groups(t) for t in HEADLINE_TARGETS) + fchl_outer_folds()
    expected = len(references) * outer
    floors = units(kind=FLOOR)
    assert expected == 70
    assert len(floors) == expected
    assert {unit.phase for unit in floors} == {rp.FLOORS}
    assert all(unit.depends_on is None and unit.fits == 1 for unit in floors)


def test_every_refit_and_refit_only_unit_depends_on_a_bo_unit():
    by_id = {unit.unit_id: unit for unit in plan().units}
    for unit in plan().units:
        if unit.kind in (REFIT, REFIT_ONLY):
            parent = by_id[unit.depends_on]
            assert parent.kind == BO
            assert (parent.target, parent.learner) == (unit.target, unit.learner)
        else:
            assert unit.depends_on is None


def test_condition_1_refit_depends_only_on_its_bo_and_refit_only_never_on_a_refit():
    by_id = {unit.unit_id: unit for unit in plan().units}
    refit_ids = {unit.unit_id for unit in units(kind=REFIT)}
    for unit in units(kind=REFIT):
        parent = by_id[unit.depends_on]
        assert parent.kind == BO
        assert (parent.target, parent.learner, parent.feature_set) == (
            unit.target,
            unit.learner,
            unit.feature_set,
        )
        assert (parent.scenario, parent.fold) == (unit.scenario, unit.fold)
    for unit in units(kind=REFIT_ONLY):
        assert unit.depends_on not in refit_ids
        assert by_id[unit.depends_on].kind == BO


def test_condition_3_every_bo_unit_must_save_best_hyperparameters_and_trial_log():
    required = set(engine.bo_output_names(inputs()["runner"]))
    job = support.dummy_job()
    for unit in units(kind=BO):
        assert required <= set(job.output_names(unit))
    engine.assert_job_contract(plan().units, job, inputs()["runner"])
    with pytest.raises(engine.JobContractError, match="does not save"):
        engine.assert_job_contract(plan().units, support.NoBestJob(), inputs()["runner"])


def test_condition_3_bo_marker_lists_the_saved_hyperparameters_and_trial_log(tmp_path):
    bo = [unit for unit in support.small_units() if unit.kind == BO][:1]
    support.run(bo, tmp_path / "run")
    marker = support.marker(tmp_path / "run", bo[0].unit_id)
    assert set(engine.bo_output_names(inputs()["runner"])) <= set(marker["files"])
    saved = engine.saved_hyperparameters(tmp_path / "run", inputs()["runner"], bo[0].unit_id)
    assert inputs()["runner"]["bo_best_key"] in saved


def test_condition_3_bo_without_best_hyperparameters_is_never_marked_done(tmp_path):
    units_ = support.small_units()
    bo = [unit for unit in units_ if unit.kind == BO]
    outcome = support.run(units_, tmp_path / "run", job=support.BadBestJob())
    assert sorted(outcome.failed) == sorted(unit.unit_id for unit in bo)
    assert sorted(outcome.blocked) == sorted(u.unit_id for u in units_ if u.kind == REFIT)
    assert outcome.completed == []
    with pytest.raises(engine.JobContractError):
        support.run(units_, tmp_path / "other", job=support.NoBestJob())
    assert not (tmp_path / "other" / "units").exists() or not any(
        (tmp_path / "other" / "units").iterdir()
    )


def test_refit_depends_on_its_own_bo_unit():
    for unit in units(kind=REFIT):
        assert unit.depends_on == unit.unit_id.replace(f"{REFIT}__", f"{BO}__", 1)


@pytest.mark.parametrize("rule", ["same_date_exclusion", "training_weights"])
def test_identical_fold_rules_use_the_same_headline_fold(rule):
    for unit in units(rule=rule):
        assert unit.depends_on == rp.headline_bo_id(
            unit.target, unit.learner, unit.feature_set, unit.fold
        )


def test_grouping_units_use_the_headline_fold_of_their_cv_group():
    sites = inputs()["sites"]
    for unit in units(rule="groupings"):
        field = sp.GROUPING_FIELDS[unit.scenario.removeprefix("grouping_")]
        groups = {info["cv_group"] for info in sites.values() if str(info[field]) == unit.fold}
        parent = unit.depends_on.split("__")[-1]
        assert parent in groups


def test_colorado_fold_uses_the_frozen_configuration():
    colorado = units(rule="with_stations", fold="colorado")
    assert len(colorado) == bo_set_count() * len(LEARNERS)
    for unit in colorado:
        assert unit.target == "dissolved_oxygen"
        assert unit.hyperparameters_run == rp.FROZEN
        assert unit.depends_on.split("__")[4] == rp.FROZEN
    others = [u for u in units(rule="with_stations") if u.fold != "colorado"]
    assert all(u.depends_on.split("__")[4] == rp.HEADLINE for u in others)


def test_ladder_uses_the_frozen_configuration():
    for unit in units(rule=rp.LADDER_RULE):
        assert unit.depends_on == rp.frozen_bo_id(
            inputs(), unit.target, unit.learner, unit.feature_set
        )


def test_variants_use_their_base_set_hyperparameters():
    for unit in units(rule="sensitivity_r0"):
        base = unit.feature_set.split("_without_")[0]
        assert unit.depends_on.split("__")[3] == base
    for rule in ("ablations", "added_feature_sensitivities"):
        for unit in units(rule=rule):
            assert unit.depends_on.split("__")[3] == "Full"
            assert unit.target in HEADLINE_TARGETS


def test_no_fchl_variant_or_ladder_unit_and_they_are_listed_as_not_pre_registered():
    for rule in (*rp.VARIANT_RULES, rp.LADDER_RULE):
        assert not units(rule=rule, target="fchl")
        assert f"{rule} for fchl" in plan().records["not_pre_registered"]


def test_dn_flag_unit_recorded_as_equal_to_headline():
    record = plan().records["dn_flag_exclusion"]
    assert record["status"] == "equal_to_headline"
    assert record["units_listed"] == 0
    assert record["units_if_flagged_rows_appear"] == 288
    assert not units(rule=rp.DN_FLAG_RULE)


def test_planned_costs_present_and_positive():
    for unit in plan().units:
        assert math.isfinite(unit.planned_cost)
        assert unit.planned_cost > 0


def test_bo_costs_more_than_its_refit():
    by_id = {unit.unit_id: unit for unit in plan().units}
    for unit in units(kind=REFIT):
        assert by_id[unit.depends_on].planned_cost > unit.planned_cost


def test_order_is_learner_then_phase_then_target():
    keys = [rp.priority(unit, plan())[1:4] for unit in plan().units if unit.kind != REFIT]
    assert keys == sorted(keys)
    learners = [unit.learner for unit in plan().units if unit.kind != REFIT]
    assert learners.index("hist_gradient_boosting") > max(
        index for index, name in enumerate(learners) if name == "random_forest"
    )


def test_refit_units_outrank_every_other_unit():
    priorities = [rp.priority(unit, plan()) for unit in plan().units]
    refit_ranks = [
        key for key, unit in zip(priorities, plan().units, strict=True) if unit.kind == REFIT
    ]
    other_ranks = [
        key for key, unit in zip(priorities, plan().units, strict=True) if unit.kind != REFIT
    ]
    assert max(refit_ranks) < min(other_ranks)


def test_longest_first_inside_each_phase_and_target():
    frame = rp.plan_frame(plan().units)
    frame["refit"] = frame["kind"] == REFIT
    for _, part in frame.groupby(["learner", "phase", "target", "refit"], sort=False):
        costs = part.sort_values("priority")["planned_cost"].to_numpy()
        assert (costs[:-1] >= costs[1:]).all()


def test_refits_come_before_the_waiting_bo_units_of_their_target():
    frame = rp.plan_frame(units(learner="random_forest", phase=rp.BO_HEADLINE, target="fchl"))
    first_bo = frame.loc[frame["kind"] == BO, "priority"].min()
    last_refit = frame.loc[frame["kind"] == REFIT, "priority"].max()
    assert last_refit < first_bo


def test_assumed_sizes_are_labelled_and_listed():
    assumed_rules = {
        "without_cv_groups",
        "without_stations",
        "with_stations",
        "groupings",
        rp.LADDER_RULE,
        *rp.VARIANT_RULES,
    }
    for unit in plan().units:
        if unit.kind == FLOOR:
            continue
        assert (unit.size_origin == "assumed") == (unit.rule in assumed_rules)
    listed = {entry["rule"] for entry in plan().records["assumed_sizes"]}
    assert listed == assumed_rules
    outer = inputs()["runner"]["cost_proxy"]["sizes"]
    for unit in plan().units:
        if unit.size_origin == "assumed":
            assert unit.rows == outer[unit.target]["outer"]["rows"]


def test_bo_units_use_documented_sizes():
    origins = {unit.size_origin for unit in units(kind=BO)}
    assert origins <= {"report_08", "report_08_derived", "report_08_by_construction"}


def test_unit_ids_are_stable_and_built_from_their_fields():
    again = rp.build_plan(rp.load_inputs())
    assert [unit.unit_id for unit in again.units] == [unit.unit_id for unit in plan().units]
    assert rp.plan_hash(again.units) == rp.plan_hash(plan().units)
    for unit in plan().units:
        fields = [unit.kind, unit.target, unit.learner, unit.feature_set, unit.scenario, unit.fold]
        assert unit.unit_id == "__".join(fields)


def test_plan_reads_no_data(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the plan read a data file")

    monkeypatch.setattr(pd, "read_parquet", refuse)
    monkeypatch.setattr(pd, "read_csv", refuse)
    built = rp.build_plan(rp.load_inputs())
    assert len(built.units) == len(plan().units)


def test_plan_command_writes_three_files_and_prints_counts(tmp_path):
    result = support.cli("--plan", "--out-dir", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "4114 units" in result.stdout
    assert "assumed 6433.0 rows" in result.stdout
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "plan.csv",
        "plan_counts.csv",
        "plan_records.json",
    ]
    records = json.loads((tmp_path / "plan_records.json").read_text(encoding="utf-8"))
    assert records["plan_hash"] == rp.plan_hash(plan().units)
