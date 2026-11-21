from collections import Counter

from rivwq.validation import inference
from rivwq.validation import ladder_consistency as lcs
from rivwq.validation import ladder_conventional as lcv
from rivwq.validation import ladder_scoring as ls
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import runner_plan as rp
from tests import support_ladder_scoring as sls
from tests import support_runner as support


def test_config_passes_its_registration_checks():
    inputs = sls.inputs()
    ls.check_registration(sls.config(), inputs["settings"], inputs["amendments"])
    lcs.check_consistency_config(sls.config(), inputs["models"])
    lcv.check_conventional(sls.config(), inputs["settings"])


def test_expected_unit_counts_equal_the_plans_per_target():
    groups = sls.groups()
    assert lsg.count_problems(groups, sls.config()) == []
    for name, expected in sls.config()["expected_units"].items():
        assert len(groups[name]) == expected["total"]
        assert dict(Counter(unit.target for unit in groups[name])) == expected["per_target"]


def test_recorded_plan_hashes_equal_the_plans_built_from_the_configs():
    inputs_config = sls.config()["inputs"]
    assert rp.plan_hash(sls.models_units()) == inputs_config["models_run"]["plan_hash"]
    assert rp.plan_hash(sls.groups()[lsg.RUNG]) == inputs_config["rung_run"]["plan_hash"]


def test_every_scheme_maps_to_scenarios_of_the_plans():
    scenarios = ls.scenario_map(sls.config())
    found = {
        unit.scenario
        for name in (lsg.LADDER, lsg.RUNG, lsg.HEADLINE_REFIT)
        for unit in sls.groups()[name]
    }
    assert found == set(scenarios)
    assert len(scenarios) == 8


def test_release_records_the_tag_the_message_line_and_existing_files():
    release = sls.config()["release"]
    assert release["tag"] == "prereg-ladder-v1"
    assert release["config_path"] == ls.CONFIG_NAME
    assert release["message_line"] == "config/ladder_scoring.yaml sha256 {sha256}"
    for path in release["files"]:
        assert (support.REPO_ROOT / path).is_file(), path
    new_modules = sorted(
        str(path.relative_to(support.REPO_ROOT))
        for path in (support.REPO_ROOT / "src" / "rivwq" / "validation").glob("ladder_*.py")
        if not path.name.startswith("ladder_rung")
    )
    assert set(new_modules) <= set(release["files"])
    assert "pipeline/ladder_scoring.py" in release["files"]


def test_inputs_outputs_and_folders_are_separate():
    config = sls.config()
    folders = [
        config["inputs"]["models_run"]["dir"],
        config["inputs"]["rung_run"]["dir"],
        config["inputs"]["headline_scoring"]["dir"],
    ]
    assert config["out_dir"] == "data/interim/ladder_scoring/ladder_v1"
    assert all(not config["out_dir"].startswith(folder) for folder in folders)
    assert config["inputs"]["headline_scoring"]["dir"] == "data/interim/gate_b_scoring/models_v1"
    assert config["inputs"]["rung_run"]["release_tag"] == "prereg-rung-v1"


def test_interval_and_inflation_rules_are_recorded():
    config = sls.config()
    boot = inference.bootstrap_settings(sls.settings())
    assert config["interval"]["resamples"] == boot["resamples"] == 2000
    assert config["interval"]["seed"] == boot["seed"] == 20261109
    assert config["interval"]["label"] == "descriptive, not a test"
    assert config["inflation"]["sign"] == "positive_means_leakier_scheme_looks_better"
    pairs = config["inflation"]["pairs"]
    assert pairs["tuning"] == {"leaky": "rung", "less_leaky": "headline"}
    assert pairs["split_random_5_fold"] == {"leaky": "random_5_fold", "less_leaky": "rung"}
    assert pairs["total_leave_year_out"] == {"leaky": "leave_year_out", "less_leaky": "headline"}
    claimed = {
        name: entry["additivity_claimed"]
        for name, entry in config["inflation"]["statistics"].items()
    }
    assert claimed == {
        "skill_inflation": True,
        "gain_inflation": False,
        "mean_delta_inflation": True,
        "same_set_log_mse_ratio": True,
    }
    assert config["consistency"]["tolerance"] == {"kind": "relative", "value": 1.0e-9}
    assert config["conventional"]["variance_ddof"] == 0
