import pytest

from rivwq.validation import features
from tests.support_models import (
    amendment_settings,
    budget_settings,
    models_config,
    models_text,
    pointer_names,
    registry,
    resolved,
    sites_settings,
    validation_settings,
)

PRIMARY_SIX = ["S", "S_H", "R", "O", "O_S", "Full"]
LEARNERS = ["random_forest", "hist_gradient_boosting"]
HEADLINE_INNER_FOLDS = {"turbidity": 156, "dissolved_oxygen": 110}
FCHL_INNER_FOLDS = {"leave_one_station_out": 12, "leave_year_out": 42}
FROZEN_INNER_FOLDS = {"turbidity": 13, "dissolved_oxygen": 11, "fchl": 7}
SPLIT_SENSITIVITY_FLAGS = {"headline"}
MODEL_RUN_SENSITIVITIES = {
    "splits.sensitivities.training_weights": "training_weights",
    "splits.sensitivities.without_cv_groups": "without_cv_groups",
    "splits.sensitivities.with_stations": "with_stations",
    "splits.sensitivities.without_stations": "without_stations",
    "splits.sensitivities.groupings": "groupings",
    "splits.sensitivities.same_date_exclusion": "same_date_exclusion",
    "splits.leakage_ladder": "leakage_ladder",
    "features.optical.dn_flag_sensitivity_excludes_rows": "dn_flag_exclusion",
    "features.sensitivity_r0": "sensitivity_r0",
    "features.ablations": "ablations",
    "added_feature_sensitivities": "added_feature_sensitivities",
    "features.optical.sensitivity_statistic": "added_feature_sensitivities",
    "features.optical.sensitivity_added_bands": "added_feature_sensitivities",
}
NO_MODEL_RUN_SENSITIVITIES = {
    "bootstrap.blocks.sensitivity_block_months",
    "label.sensitivity_gain_threshold",
    "block_bootstrap.sensitivity_blocks",
    "block_bootstrap.sensitivity_block_month_lists",
}
PROPERTIES_OF_OTHER_SENSITIVITIES = {"dn_flag.same_rows_in_every_sensitivity"}
NAMED_WITHOUT_THE_WORD = ["splits.leakage_ladder", "features.ablations"]
REGISTRY_RULES = {
    "sensitivity_r0": features.r0_sets,
    "ablations": features.ablation_sets,
}
EXPECTED_HYPERPARAMETER_SETS = {
    "R_without_dlogq_24h": "R",
    "Full_without_dlogq_24h": "Full",
    "Full_without_visible": "Full",
    "Full_without_red_edge": "Full",
    "Full_without_nir": "Full",
    "Full_without_swir": "Full",
    "Full_without_indices": "Full",
    "Full_adjacency_check": "Full",
    "Full_band_means": "Full",
    "Full_with_B1_B9": "Full",
}
CONTAINING_FOLD = "headline_fold_holding_out_the_unit_cv_group"
SIX_SET_RULES = [
    "same_date_exclusion",
    "training_weights",
    "without_cv_groups",
    "without_stations",
    "with_stations",
    "groupings",
    "dn_flag_exclusion",
    "leakage_ladder",
]
VARIANT_RULES = ["sensitivity_r0", "ablations", "added_feature_sensitivities"]
VARIANT_FEATURE_SETS = "variants_of_the_source_base_sets"
BO_KEYS = {"trials", "startup_trials", "sampler", "search_spaces", "inner_folds"}


def rules() -> dict:
    return models_config()["refit_only"]["rules"]


def sensitivity_paths(mapping: dict, prefix: str = "") -> set[str]:
    result = set()
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if "sensitiv" in key:
            result.add(path)
        elif isinstance(value, dict):
            result |= sensitivity_paths(value, f"{path}.")
    return result


def named_sensitivities() -> set[str]:
    settings = validation_settings()
    split_rules = settings["splits"]["sensitivities"]
    paths = sensitivity_paths(settings) | sensitivity_paths(amendment_settings())
    paths.discard("splits.sensitivities")
    paths |= {
        f"splits.sensitivities.{name}"
        for name in split_rules
        if name not in SPLIT_SENSITIVITY_FLAGS
    }
    paths |= set(NAMED_WITHOUT_THE_WORD)
    return paths - PROPERTIES_OF_OTHER_SENSITIVITIES


def rule_of_variant(name: str) -> list[str]:
    settings = validation_settings()
    owners = [
        rule
        for rule, builder in REGISTRY_RULES.items()
        if name in {feature_set.name for feature_set in builder(settings)}
    ]
    added = features.added_feature_sets(settings, amendment_settings())
    if name in {feature_set.name for feature_set in added}:
        owners.append("added_feature_sensitivities")
    return owners


def hyperparameter_set(variant: str) -> str:
    settings = validation_settings()
    owner = rule_of_variant(variant)[0]
    how = rules()[owner]["hyperparameters_set"]
    if how == "set_before_dropped_feature":
        for name in settings["features"]["sensitivity_r0"]["sets"]:
            if features.r0_name(settings, name) == variant:
                return name
    if how == "base_set":
        return resolved(models_config())[rules()[owner]["source"]]["base_set"]
    return variant


def test_bo_sets_are_the_six_primary_sets():
    config = models_config()
    sets = resolved(config)[config["bo_runs"]["feature_sets_pointer"]]
    assert list(sets) == PRIMARY_SIX
    assert list(sets) == budget_settings()["price"]["feature_set_options"]["primary_six"]


def test_bo_sets_use_the_registry_names():
    base_names = [feature_set.name for feature_set in features.base_sets(validation_settings())]
    assert base_names == PRIMARY_SIX


def test_bo_learners_are_primary_then_second():
    config = models_config()
    values = resolved(config)
    assert [values[name] for name in config["bo_runs"]["learners"]] == LEARNERS


def test_bo_rows_and_budget_follow_e1():
    config = models_config()
    values = resolved(config)
    assert values[config["bo_runs"]["rows_pointer"]] is True
    assert values["same_budget_every_set"] is True


@pytest.mark.parametrize("target", HEADLINE_INNER_FOLDS)
def test_headline_inner_fold_count(target):
    config = models_config()
    assert target in config["bo_runs"]["headline"]["targets"]
    groups = resolved(config)["targets"][target]["cv_groups"]
    assert groups * (groups - 1) == HEADLINE_INNER_FOLDS[target]


def test_fchl_inner_fold_counts():
    config = models_config()
    values = resolved(config)
    stations = values["targets"]["fchl"]["station_count"]
    years = values["training_last_year"] - values["training_first_year"] + 1
    counts = {
        "leave_one_station_out": stations * (stations - 1),
        "leave_year_out": years * (years - 1),
    }
    assert counts == FCHL_INNER_FOLDS
    assert set(config["bo_runs"]["fchl"]["inner_folds"]) == set(values["fchl_schemes"])


def test_frozen_inner_fold_counts():
    config = models_config()
    values = resolved(config)
    years = values["training_last_year"] - values["training_first_year"] + 1
    counts = {
        "turbidity": values["targets"]["turbidity"]["cv_groups"],
        "dissolved_oxygen": values["targets"]["dissolved_oxygen"]["cv_groups"],
        "fchl": years,
    }
    assert counts == FROZEN_INNER_FOLDS
    assert set(config["bo_runs"]["frozen"]["inner_folds"]) == set(FROZEN_INNER_FOLDS)


def test_frozen_configuration_serves_out_of_time_and_ladder():
    config = models_config()
    serves = config["bo_runs"]["frozen"]["serves"]
    values = resolved(config)
    assert serves == ["out_of_time_scenarios", "leakage_ladder"]
    assert len(values["out_of_time_scenarios"]) == 3
    assert rules()["leakage_ladder"]["hyperparameters_run"] == "frozen"


def test_every_named_sensitivity_is_classified():
    named = named_sensitivities()
    assert named == set(MODEL_RUN_SENSITIVITIES) | NO_MODEL_RUN_SENSITIVITIES


@pytest.mark.parametrize("path", sorted(MODEL_RUN_SENSITIVITIES))
def test_model_run_sensitivity_has_one_rule(path):
    rule_name = MODEL_RUN_SENSITIVITIES[path]
    matching = [name for name in rules() if name == rule_name]
    assert len(matching) == 1


def test_every_rule_points_to_its_sensitivity():
    config = models_config()
    pointers = pointer_names(config)
    sources = [rule["source"] for rule in rules().values()]
    assert len(sources) == len(set(sources))
    for name, rule in rules().items():
        assert rule["source"] == name
        assert name in pointers


def test_every_rule_target_is_in_the_classification():
    assert set(rules()) == set(MODEL_RUN_SENSITIVITIES.values())


def test_every_registry_variant_has_exactly_one_rule():
    variants = [
        feature_set.name for feature_set in registry() if feature_set.name not in PRIMARY_SIX
    ]
    assert len(variants) == len(EXPECTED_HYPERPARAMETER_SETS)
    for name in variants:
        assert len(rule_of_variant(name)) == 1


@pytest.mark.parametrize("variant", sorted(EXPECTED_HYPERPARAMETER_SETS))
def test_variant_uses_the_registered_hyperparameter_set(variant):
    assert hyperparameter_set(variant) == EXPECTED_HYPERPARAMETER_SETS[variant]


def test_no_refit_rule_has_its_own_bo():
    config = models_config()
    assert config["refit_only"]["own_bo"] is False
    assert not set(rules()) & set(config["bo_runs"])
    for rule in rules().values():
        assert not BO_KEYS & set(rule)
        assert rule["hyperparameters_run"] in {"headline", "frozen"}


def test_same_unit_rules_use_the_identical_outer_fold():
    for name in ["same_date_exclusion", "training_weights", "dn_flag_exclusion"]:
        assert rules()[name]["outer_fold"] == "identical"
        assert rules()[name]["hyperparameters_run"] == "headline"


def test_unit_rules_use_the_fold_holding_out_the_unit():
    for name in ["without_cv_groups", "without_stations", "with_stations", "groupings"]:
        assert rules()[name]["outer_fold"] == CONTAINING_FOLD


@pytest.mark.parametrize("field", ["river_group", "basin_group"])
def test_grouping_units_nest_inside_one_core_cv_group(field):
    core = sites_settings()["layers"]["core"]
    owners = {}
    for site in core:
        owners.setdefault(str(site[field]), set()).add(site["cv_group"])
    assert all(len(groups) == 1 for groups in owners.values())


def test_with_station_rule_is_dissolved_oxygen_only_with_frozen_outside_unit():
    rule = rules()["with_stations"]
    assert rule["targets"] == ["dissolved_oxygen"]
    assert rule["unit_outside_headline_uses"] == "frozen"
    assert rule["unit_outside_headline_uses"] in models_config()["bo_runs"]


def test_added_station_cv_group_is_outside_the_headline():
    stations = resolved(models_config())["with_stations"]
    cv_groups = sites_settings()["cv_groups"]
    for station in stations:
        owner = [group for group in cv_groups.values() if station in group["members"]]
        assert len(owner) == 1
        assert owner[0]["sites_per_layer"]["core"] == 0


def test_dn_flag_rule_covers_the_bo_sets_and_may_equal_headline():
    rule = rules()["dn_flag_exclusion"]
    assert rule["feature_sets_pointer"] == models_config()["bo_runs"]["feature_sets_pointer"]
    assert rule["hyperparameters_set"] == "same"
    assert rule["may_equal_headline"] is True
    assert resolved(models_config())["dn_flag_exclusion"] is True


def test_floors_are_refit_without_tuning():
    config = models_config()
    floors = config["floors"]
    assert resolved(config)[floors["references_pointer"]] == budget_settings()["price"]["floors"]
    assert floors["tuning"] is False
    assert floors["refit"] == "per_outer_fold"


def test_every_rule_names_its_feature_sets_once():
    assert set(SIX_SET_RULES) | set(VARIANT_RULES) == set(rules())
    assert not set(SIX_SET_RULES) & set(VARIANT_RULES)
    for rule in rules().values():
        assert ("feature_sets_pointer" in rule) != ("feature_sets" in rule)


@pytest.mark.parametrize("name", SIX_SET_RULES)
def test_sensitivity_rule_runs_on_the_six_bo_sets_through_a_pointer(name):
    config = models_config()
    rule = rules()[name]
    assert rule["feature_sets_pointer"] == config["bo_runs"]["feature_sets_pointer"]
    assert list(resolved(config)[rule["feature_sets_pointer"]]) == PRIMARY_SIX


def test_refit_rules_run_both_learners():
    config = models_config()
    values = resolved(config)
    learners = config["refit_only"]["learners"]
    assert learners == config["bo_runs"]["learners"]
    assert [values[name] for name in learners] == LEARNERS
    for rule in rules().values():
        assert "learners" not in rule


@pytest.mark.parametrize("name", VARIANT_RULES)
def test_variant_rule_runs_the_variants_of_its_base_sets(name):
    rule = rules()[name]
    assert rule["feature_sets"] == VARIANT_FEATURE_SETS
    variants = [
        feature_set.name
        for feature_set in registry()
        if feature_set.name not in PRIMARY_SIX and rule_of_variant(feature_set.name) == [name]
    ]
    assert variants
    settings = validation_settings()
    if name == "sensitivity_r0":
        bases = set(settings["features"]["sensitivity_r0"]["sets"])
    else:
        bases = {resolved(models_config())[rule["source"]]["base_set"]}
    assert {hyperparameter_set(variant) for variant in variants} == bases


@pytest.mark.parametrize("name", VARIANT_RULES)
def test_variant_rule_uses_headline_hyperparameters_without_fchl(name):
    rule = rules()[name]
    assert rule["hyperparameters_run"] == "headline"
    assert rule["outer_fold"] == "identical"
    assert "targets" not in rule


@pytest.mark.parametrize("name", VARIANT_RULES)
def test_validation_config_lists_no_target_for_variant_rule(name):
    source = resolved(models_config())[rules()[name]["source"]]
    assert "targets" not in source
    assert "fchl" not in str(source)


def test_no_rule_leaves_the_hyperparameter_run_open():
    assert "same_scheme" not in models_text()
