import copy

import pytest

from rivwq.validation import runner_plan as rp
from rivwq.validation import sensitivity_scoring as ss
from rivwq.validation import sensitivity_scoring_guards as ssg
from tests import support_runner as support
from tests import support_sensitivity_scoring as sss

NEW_FILES = [
    "config/sensitivity_scoring.yaml",
    "src/rivwq/validation/sensitivity_scoring.py",
    "src/rivwq/validation/sensitivity_regimes.py",
    "src/rivwq/validation/sensitivity_fchl.py",
    "src/rivwq/validation/sensitivity_scoring_inputs.py",
    "src/rivwq/validation/sensitivity_scoring_guards.py",
    "src/rivwq/validation/sensitivity_scoring_run.py",
    "pipeline/sensitivity_scoring.py",
]
SPLIT_UNITS = 1920
VARIANT_UNITS = 480


def test_the_frozen_settings_check_passes_on_the_config():
    ss.check_settings(sss.config(), sss.inputs(), sss.gate_a())


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("regimes", "threshold_fnu"), 150, "regime threshold"),
        (("regimes", "min_rows_per_side"), 20, "regime rows per side"),
        (("bootstrap", "seed"), 1, "bootstrap seed"),
        (("bootstrap", "resamples"), 1000, "bootstrap resamples"),
        (("min_rows", "rows"), 25, "min rows"),
        (("quarter_blocks", "block_months"), [[1, 2], [3, 4]], "quarter blocks"),
        (("learner_seeds",), [0, 1, 2], "learner_seeds"),
        (("rule_outcome", "changes_headline_label"), True, "changes the headline label"),
        (("fchl", "label"), "within_river", "fchl label"),
    ],
)
def test_changed_frozen_settings_are_refused(path, value, match):
    config = copy.deepcopy(sss.config())
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ss.SensitivityConfigError, match=match):
        ss.check_settings(config, sss.inputs(), sss.gate_a())


def test_a_scenario_with_a_wrong_group_column_or_set_is_refused():
    config = copy.deepcopy(sss.config())
    config["scenarios"]["grouping_basin_only"]["group_column"] = "cv_group"
    config["scenarios"]["ablations"]["sets"].append("Full_without_everything")
    with pytest.raises(ss.SensitivityConfigError) as error:
        ss.check_settings(config, sss.inputs(), sss.gate_a())
    assert "split scenarios" in str(error.value)
    assert "Full_without_everything" in str(error.value)


def test_expected_unit_counts_equal_the_models_plan():
    groups = sss.groups()
    counts = ssg.assert_unit_counts(groups, sss.config())
    assert counts == {
        ssg.SENSITIVITY: 2400,
        ssg.HEADLINE_REFIT: 288,
        ssg.FROZEN_BO: 12,
        ssg.FCHL_REFIT: 132,
        ssg.FCHL_FLOOR: 22,
    }


def test_sensitivity_units_are_2400_split_1920_and_variants_480_not_2256():
    config = sss.config()
    totals = {
        kind: sum(
            count
            for item in config["scenarios"].values()
            if item["kind"] in kinds
            for learners in item["units"].values()
            for count in learners.values()
        )
        for kind, kinds in (("split", {ss.SPLIT}), ("variant", {ss.R0, ss.VARIANT}))
    }
    assert totals == {"split": SPLIT_UNITS, "variant": VARIANT_UNITS}
    assert config["expected_units"]["sensitivity"]["total"] == SPLIT_UNITS + VARIANT_UNITS == 2400
    plan = rp.build_plan(sss.inputs()).units
    scenarios = ss.plan_scenarios(config)
    assert sum(unit.scenario in scenarios and unit.kind == "refit_only" for unit in plan) == 2400


def test_every_scenario_names_a_plan_scenario_and_the_plan_hash_matches():
    plan = rp.build_plan(sss.inputs()).units
    names = {unit.scenario for unit in plan}
    for item in sss.config()["scenarios"].values():
        assert item["plan_scenario"] in names
    for item in sss.config()["fchl"]["schemes"].values():
        assert item["plan_scenario"] in names
    assert rp.plan_hash(plan) == sss.config()["inputs"]["models_run"]["plan_hash"]
    assert len(plan) == sss.config()["inputs"]["models_run"]["units_total"]


def test_colorado_is_the_only_frozen_hyperparameter_fold():
    units = sss.groups()[ssg.SENSITIVITY]
    frozen = {(unit.scenario, unit.fold) for unit in units if unit.hyperparameters_run == "frozen"}
    assert frozen == {("with_stations_09180500", "colorado")}
    assert {unit.target for unit in sss.groups()[ssg.FROZEN_BO]} == {"dissolved_oxygen"}


def test_release_tag_message_files_and_folders():
    config = sss.config()
    release = config["release"]
    assert release["tag"] == "prereg-sensitivity-v1"
    assert release["message_line"] == "config/sensitivity_scoring.yaml sha256 {sha256}"
    for name in NEW_FILES:
        assert name in release["files"]
    for name in release["files"]:
        assert (support.REPO_ROOT / name).is_file(), name
    assert config["out_dir"] == "data/interim/sensitivity_scoring/sensitivity_v1"
    inputs = config["inputs"]
    assert inputs["models_run"]["plan_hash"].startswith("616439e00039")
    out = support.REPO_ROOT / config["out_dir"]
    for folder in (inputs["models_run"]["dir"], inputs["headline_scoring"]["dir"]):
        assert not out.is_relative_to(support.REPO_ROOT / folder)
    assert not out.is_relative_to(support.REPO_ROOT / inputs["ladder_scoring"]["dir"])


def test_status_words_and_the_200_fnu_split_are_recorded():
    config = sss.config()
    assert config["status_label"] == (
        "sensitivity, scoring rule written after the headline and ladder results were read"
    )
    assert config["regimes"]["threshold_fnu"] == 200
    assert config["regimes"]["at_threshold"] == "above"
    assert config["regimes"]["bootstrap"]["empty_replicates"] == "dropped_and_counted"


def test_new_files_do_not_use_the_forbidden_word():
    word = "regis" + "tered"
    for name in NEW_FILES:
        text = (support.REPO_ROOT / name).read_text(encoding="utf-8").lower()
        assert word not in text, name
