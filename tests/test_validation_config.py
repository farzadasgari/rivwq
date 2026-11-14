import datetime
import itertools
import re
from pathlib import Path

import pytest
import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "validation.yaml"
PLACEHOLDERS = {
    "todo",
    "tbd",
    "placeholder",
    "null",
    "none",
    "nan",
    "~",
    "n/a",
    "fixme",
    "xxx",
    "?",
}
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
SET_NAMES = ["S", "S_H", "R", "O", "O_S", "Full"]
SEEDS = [0, 1, 2, 3, 4]

CROSSWALK = {
    "A1": [
        "scope.modelling_table",
        "scope.covariates_table",
        "scope.join",
        "scope.join_keys",
        "scope.layer",
        "scope.qc_level",
        "scope.unit",
        "scope.training_first_year",
        "scope.training_last_year",
        "scope.sealed_first_year",
        "scope.sealed_until",
    ],
    "A2": [
        "targets.turbidity.scale",
        "targets.turbidity.floor_rule_active",
        "targets.turbidity.stop_if_value_at_or_below",
        "targets.dissolved_oxygen.scale",
        "targets.dissolved_oxygen.unit",
        "targets.fchl.scale",
        "targets.fchl.unit",
        "targets.fchl.parameter_code",
        "targets.fchl.stations",
        "targets.fchl.station_count",
        "targets.fchl.excluded_stations",
        "future_work",
    ],
    "B1": [
        "features.seasonal.harmonics",
        "features.seasonal.period_days",
        "features.seasonal.day_source",
        "features.seasonal.year_or_trend_feature",
        "features.groups.S",
        "features.excluded",
    ],
    "B2": ["features.groups.T"],
    "B3": ["features.groups.H", "features.excluded"],
    "B4": [
        "features.optical.statistic",
        "features.optical.sensitivity_statistic",
        "features.optical.primary_bands",
        "features.optical.sensitivity_added_bands",
        "features.optical.indices",
        "features.optical.denominator_valid_above",
        "features.optical.invalid_denominator",
        "features.optical.count_invalid_denominators",
        "features.optical.dropped_duplicate_indices",
        "features.groups.O",
    ],
    "B5": ["features.optical.reflectance_divisor"],
    "B6": [
        "features.optical.dn_flag_threshold",
        "features.optical.dn_flag_bands",
        "features.optical.dn_flag_clipped",
        "features.optical.dn_flag_is_feature",
        "features.optical.dn_flag_sensitivity_excludes_rows",
    ],
    "B7": ["features.excluded_scene_metadata"],
    "B8": [
        "features.duplicate_guard.method",
        "features.duplicate_guard.absolute_correlation_limit",
        "features.duplicate_guard.uses_targets",
    ],
    "B9": [
        "features.sets.S",
        "features.sets.S_H",
        "features.sets.R",
        "features.sets.O",
        "features.sets.O_S",
        "features.sets.Full",
        "features.sensitivity_r0.sets",
        "features.sensitivity_r0.dropped_feature",
        "features.sensitivity_r0.common_complete_case",
    ],
    "B10": [
        "features.ablations.base_set",
        "features.ablations.drop_one_group.visible",
        "features.ablations.drop_one_group.red_edge",
        "features.ablations.drop_one_group.nir",
        "features.ablations.drop_one_group.swir",
        "features.ablations.drop_one_group.indices",
        "features.ablations.adjacency_check_drop",
    ],
    "C1": [
        "splits.headline.scheme",
        "splits.headline.evaluation_weighting",
        "splits.headline.tests",
        "splits.headline.is_forecasting",
        "targets.turbidity.cv_groups",
        "targets.dissolved_oxygen.cv_groups",
    ],
    "C2": [
        "splits.inner.scheme",
        "splits.inner.applies_to",
        "splits.inner.random_folds_allowed",
    ],
    "C3": [
        "splits.fchl.schemes",
        "splits.fchl.station_folds",
        "splits.fchl.label",
    ],
    "C4": [
        "splits.out_of_time.training_first_year",
        "splits.out_of_time.training_last_year",
        "splits.out_of_time.test_first_year",
        "splits.out_of_time.frozen",
        "splits.out_of_time.scored_once_per_frozen_configuration",
    ],
    "C5": [
        "splits.sensitivities.headline",
        "splits.sensitivities.training_weights",
        "splits.sensitivities.without_cv_groups",
        "splits.sensitivities.with_stations",
        "splits.sensitivities.without_stations",
        "splits.sensitivities.groupings",
        "splits.sensitivities.same_date_exclusion",
    ],
    "C6": [
        "splits.leakage_ladder.diagnostic_only",
        "splits.leakage_ladder.schemes",
        "splits.leakage_ladder.random_folds",
        "splits.leakage_ladder.seeds",
    ],
    "C7": [
        "splits.artifacts.indices_saved",
        "splits.artifacts.indices_hashed",
        "splits.artifacts.indices_hash_algorithm",
        "splits.artifacts.group_in_train_and_test_allowed",
        "splits.artifacts.decisions_use_test_folds",
        "splits.artifacts.decisions_use_sealed_data",
    ],
    "D1": [
        "metrics.skill.reference_set",
        "metrics.skill.reference_set_absolute",
        "metrics.skill.always_reported_with_R",
        "metrics.skill.formula",
        "metrics.skill.headline",
        "metrics.skill.shown_with_headline",
        "metrics.skill.worst_group_dropped",
        "metrics.skill.pooled_score",
    ],
    "D2": [
        "metrics.min_rows_for_macro_average",
        "metrics.below_min_rows_in_macro_average",
        "metrics.below_min_rows_shown_and_flagged",
        "metrics.n_eff_flag_below",
        "metrics.low_n_eff",
    ],
    "D3": [
        "metrics.turbidity_scale",
        "metrics.raw_scale.metrics",
        "metrics.raw_scale.back_transform",
        "metrics.raw_scale.correction_applied",
        "metrics.raw_scale.table_states_mean_biased_low",
    ],
    "D4": [
        "metrics.regimes.threshold_fnu",
        "metrics.regimes.sides",
        "metrics.regimes.predictions",
        "metrics.regimes.interval",
        "metrics.regimes.metrics",
        "metrics.regimes.r2_reported",
        "metrics.regimes.quantile_bins",
        "metrics.regimes.quantile_edges_from",
    ],
    "E1": [
        "learners.same_learner_budget_seeds_inner_folds_for_every_feature_set",
        "learners.common_complete_case_rows_per_target",
    ],
    "E2": ["learners.floor_references"],
    "E3": [
        "learners.primary",
        "learners.second",
        "learners.after_gate_b_core_result",
    ],
    "E4": [
        "learners.seeds",
        "learners.seed_spread_reported_separately",
        "learners.seed_spread_in_ci",
    ],
    "E5": [
        "learners.optimisation.objective",
        "learners.optimisation.turbidity_objective_scale",
        "learners.optimisation.inner_folds",
        "learners.optimisation.settings_file",
        "learners.optimisation.settings_committed_before_first_model_run",
    ],
    "F1": [
        "inference.delta",
        "inference.paired_same_rows",
        "inference.learner",
        "bootstrap.main.unit",
        "bootstrap.main.statistic",
        "bootstrap.resamples",
        "bootstrap.confidence_level",
        "bootstrap.interval",
        "bootstrap.seed",
        "bootstrap.resamples_scores_without_retraining",
    ],
    "F2": ["inference.gain", "inference.macro_skill_used_for_label"],
    "F3": [
        "inference.sign_flip_permutation.exact",
        "inference.sign_flip_permutation.part_of_rule",
    ],
    "F4": [
        "bootstrap.blocks.unit",
        "bootstrap.blocks.stations_of_group_together",
        "bootstrap.blocks.used_for",
        "bootstrap.blocks.sensitivity_block_months",
    ],
    "F5": [
        "inference.n_eff_versions",
        "inference.most_do_groups_expected_flagged",
        "inference.n_eff_aggregation",
        "inference.n_eff_is_upper_bound_if_stations_dependent",
    ],
    "F6": [
        "label.gain_threshold",
        "label.clear_gain.upper_bound_below",
        "label.clear_gain.gain_at_least_threshold",
        "label.clear_gain.wins_more_than_share_of_groups",
        "label.clear_gain.mean_delta_below_after_dropping_any_one_group",
        "label.no_gain.interval_includes",
        "label.no_gain.gain_below_threshold",
        "label.no_gain.or_full_worse",
        "label.unclear",
    ],
    "F7": [
        "label.robustness_learner",
        "label.robustness_rule",
        "label.label_if_robustness_differs",
    ],
    "F8": ["label.fchl_label_assigned", "label.fchl_reported_as"],
    "F9": [
        "label.out_of_time_confirmation.reported_beside_label",
        "label.out_of_time_confirmation.disagreements",
    ],
    "F10": ["label.sensitivity_gain_threshold"],
    "G": [
        "out_of_time_scenarios",
        "high_provisional.share_above",
        "high_provisional.stations",
    ],
    "H1": [
        "discipline.plots_of_sealed_reflectance_against_targets_before_freeze",
        "discipline.fits_on_sealed_reflectance_before_freeze",
        "discipline.outlier_deletion",
        "discipline.imputation",
        "discipline.smoothing",
        "discipline.covariate_matching",
        "discipline.frozen_number_changes_by",
    ],
    "I": ["not_yet_registered"],
    "V2.1": [
        "reporting.claim_wording",
        "inference.comparisons.primary",
        "inference.comparisons.secondary_no_label",
    ],
}


def load() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def lookup(config: dict, dotted: str):
    node = config
    for part in dotted.split("."):
        assert isinstance(node, dict), dotted
        assert part in node, dotted
        node = node[part]
    return node


def leaves(node, path=""):
    if isinstance(node, dict):
        assert node, path
        for key, value in node.items():
            yield from leaves(value, f"{path}.{key}" if path else str(key))
    elif isinstance(node, list):
        assert node, path
        for index, value in enumerate(node):
            yield from leaves(value, f"{path}[{index}]")
    else:
        yield path, node


@pytest.fixture(scope="module")
def config() -> dict:
    return load()


def test_yaml_loads_to_mapping(config):
    assert isinstance(config, dict)
    assert config


def test_file_contains_no_comment_characters():
    assert "#" not in CONFIG_PATH.read_text(encoding="utf-8")


@pytest.mark.parametrize("item", sorted(CROSSWALK))
def test_every_crosswalk_key_exists(config, item):
    for dotted in CROSSWALK[item]:
        lookup(config, dotted)


def test_crosswalk_covers_every_top_level_section(config):
    covered = {dotted.split(".")[0] for keys in CROSSWALK.values() for dotted in keys}
    assert covered == set(config)


def test_crosswalk_covers_every_leaf_key(config):
    listed = {dotted for keys in CROSSWALK.values() for dotted in keys}
    unlisted = []
    for path, _ in leaves(config):
        bare = re.sub(r"\[\d+\]", "", path)
        if not any(bare == key or bare.startswith(key + ".") for key in listed):
            unlisted.append(bare)
    assert not unlisted


def test_no_null_empty_or_placeholder_values(config):
    for path, value in leaves(config):
        assert value is not None, path
        if isinstance(value, str):
            assert value.strip(), path
            assert value.strip().lower() not in PLACEHOLDERS, path


def test_no_timestamps(config):
    assert not DATE_PATTERN.search(CONFIG_PATH.read_text(encoding="utf-8"))
    for path, value in leaves(config):
        assert not isinstance(value, datetime.date), path


def test_fixed_thresholds(config):
    assert config["metrics"]["min_rows_for_macro_average"] == 30
    assert config["metrics"]["n_eff_flag_below"] == 30
    assert config["label"]["gain_threshold"] == 0.05
    assert config["label"]["sensitivity_gain_threshold"] == 0.10
    assert config["bootstrap"]["resamples"] == 2000
    assert config["bootstrap"]["confidence_level"] == 0.95
    assert config["metrics"]["regimes"]["threshold_fnu"] == 200
    assert config["features"]["duplicate_guard"]["absolute_correlation_limit"] == 0.999
    assert config["features"]["optical"]["dn_flag_threshold"] == 10000
    assert config["features"]["optical"]["reflectance_divisor"] == 10000
    assert config["features"]["seasonal"]["period_days"] == 365.25
    assert config["high_provisional"]["share_above"] == 0.6


def test_seeds(config):
    assert config["learners"]["seeds"] == SEEDS
    assert config["splits"]["leakage_ladder"]["seeds"] == SEEDS
    assert config["bootstrap"]["seed"] == 20261109


def test_feature_counts(config):
    features = config["features"]
    assert features["seasonal"]["harmonics"] == 2
    assert len(features["optical"]["primary_bands"]) == 10
    assert len(features["optical"]["indices"]) == 5
    assert len(features["groups"]["S"]) == 4
    assert len(features["groups"]["H"]) == 2
    assert len(features["groups"]["T"]) == 1
    assert len(features["groups"]["O"]) == 15
    assert len(features["sets"]["Full"]) == 22


def test_group_counts(config):
    assert config["targets"]["turbidity"]["cv_groups"] == 13
    assert config["targets"]["dissolved_oxygen"]["cv_groups"] == 11
    assert config["targets"]["fchl"]["station_count"] == 4
    assert config["splits"]["fchl"]["station_folds"] == 4
    assert config["splits"]["leakage_ladder"]["random_folds"] == 5
    assert config["metrics"]["regimes"]["quantile_bins"] == 10


def test_feature_sets_follow_group_lists(config):
    groups = config["features"]["groups"]
    sets = config["features"]["sets"]
    assert list(sets) == SET_NAMES
    assert sets["S"] == groups["S"]
    assert sets["S_H"] == groups["S"] + groups["H"]
    assert sets["R"] == groups["S"] + groups["H"] + groups["T"]
    assert sets["O"] == groups["O"]
    assert sets["O_S"] == groups["O"] + groups["S"]
    assert sets["Full"] == sets["R"] + sets["O"]
    assert len(sets["Full"]) == len(groups["S"]) + len(groups["H"]) + len(groups["T"]) + len(
        groups["O"]
    )


def test_no_feature_repeated_within_a_set(config):
    for name, members in config["features"]["sets"].items():
        assert len(members) == len(set(members)), name


def test_optical_group_is_bands_then_indices(config):
    optical = config["features"]["optical"]
    expected = optical["primary_bands"] + list(optical["indices"])
    assert config["features"]["groups"]["O"] == expected


def test_indices_use_primary_bands_only(config):
    optical = config["features"]["optical"]
    for name, pair in optical["indices"].items():
        assert len(pair) == 2, name
        assert set(pair) <= set(optical["primary_bands"]), name


def test_sensitivity_bands_are_additional(config):
    optical = config["features"]["optical"]
    assert not set(optical["sensitivity_added_bands"]) & set(optical["primary_bands"])


def test_dropped_indices_are_not_features(config):
    optical = config["features"]["optical"]
    full = set(config["features"]["sets"]["Full"])
    assert not set(optical["dropped_duplicate_indices"]) & full


def test_excluded_features_are_not_in_any_set(config):
    excluded = set(config["features"]["excluded"])
    for name, members in config["features"]["sets"].items():
        assert not excluded & set(members), name


def test_r0_drops_a_feature_that_r_contains(config):
    r0 = config["features"]["sensitivity_r0"]
    sets = config["features"]["sets"]
    assert r0["sets"] == ["R", "Full"]
    for name in r0["sets"]:
        assert r0["dropped_feature"] in sets[name]


def test_ablation_groups_partition_optical_features(config):
    ablations = config["features"]["ablations"]
    optical = config["features"]["groups"]["O"]
    assert ablations["base_set"] == "Full"
    members = list(itertools.chain.from_iterable(ablations["drop_one_group"].values()))
    assert sorted(members) == sorted(optical)


def test_adjacency_check_drops_listed_bands(config):
    ablations = config["features"]["ablations"]
    assert ablations["adjacency_check_drop"] == ["B7", "B8", "B8A"]
    assert set(ablations["adjacency_check_drop"]) <= set(config["features"]["sets"]["Full"])


def test_ablation_group_contents(config):
    drops = config["features"]["ablations"]["drop_one_group"]
    assert drops["visible"] == ["B2", "B3", "B4"]
    assert drops["red_edge"] == ["B5", "B6", "B7"]
    assert drops["nir"] == ["B8", "B8A"]
    assert drops["swir"] == ["B11", "B12"]
    assert drops["indices"] == list(config["features"]["optical"]["indices"])


def test_index_definitions(config):
    assert config["features"]["optical"]["indices"] == {
        "NDCI": ["B5", "B4"],
        "NDTI": ["B4", "B3"],
        "NDWI": ["B3", "B8"],
        "MNDWI": ["B3", "B11"],
        "NDVI": ["B8", "B4"],
    }


def test_band_lists(config):
    optical = config["features"]["optical"]
    assert optical["primary_bands"] == [
        "B2",
        "B3",
        "B4",
        "B5",
        "B6",
        "B7",
        "B8",
        "B8A",
        "B11",
        "B12",
    ]
    assert optical["sensitivity_added_bands"] == ["B1", "B9"]
    assert optical["dropped_duplicate_indices"] == ["NDPI", "GNDVI", "2BDA", "RR"]


def test_headline_features_match_covariate_config(config):
    covariates = yaml.safe_load(
        (CONFIG_PATH.parent / "covariates_overpass.yaml").read_text(encoding="utf-8")
    )
    groups = config["features"]["groups"]
    assert covariates["headline_features"] == groups["T"] + groups["H"]


def test_fchl_excludes_trenton(config):
    assert config["targets"]["fchl"]["excluded_stations"] == ["01463500"]
    assert config["targets"]["fchl"]["parameter_code"] == "32320"


def test_headline_is_not_the_leakage_ladder(config):
    splits = config["splits"]
    assert splits["headline"]["scheme"] == "leave_one_cv_group_out"
    assert splits["leakage_ladder"]["diagnostic_only"] is True
    assert splits["inner"]["random_folds_allowed"] is False
    assert splits["artifacts"]["group_in_train_and_test_allowed"] is False


def test_out_of_time_years_follow_training_years(config):
    scope = config["scope"]
    out_of_time = config["splits"]["out_of_time"]
    assert out_of_time["training_first_year"] == scope["training_first_year"] == 2018
    assert out_of_time["training_last_year"] == scope["training_last_year"] == 2024
    assert out_of_time["test_first_year"] == scope["sealed_first_year"] == 2025


def test_provisional_stations(config):
    assert config["high_provisional"]["stations"] == [
        "01438500",
        "03378500",
        "01463500",
        "01184000",
    ]


def test_label_rule_thresholds_are_ordered(config):
    label = config["label"]
    assert 0 < label["gain_threshold"] < label["sensitivity_gain_threshold"]
    assert label["clear_gain"]["wins_more_than_share_of_groups"] == 0.5


def test_station_codes_are_strings(config):
    codes = (
        config["targets"]["fchl"]["excluded_stations"]
        + config["splits"]["sensitivities"]["with_stations"]
        + config["splits"]["sensitivities"]["without_stations"]
        + config["high_provisional"]["stations"]
    )
    assert all(isinstance(code, str) and len(code) >= 8 for code in codes)


def test_amendment_values(config):
    skill = config["metrics"]["skill"]
    assert skill["reference_set_absolute"] == "S"
    assert skill["always_reported_with_R"] == ["S_H"]
    assert config["reporting"]["claim_wording"] == (
        "beyond in-situ hydraulics, seasonality and water temperature"
    )
    comparisons = config["inference"]["comparisons"]
    assert comparisons["primary"] == "Full_vs_R"
    assert comparisons["secondary_no_label"] == ["R_vs_S_H", "S_H_vs_S"]
    assert config["label"]["clear_gain"]["gain_at_least_threshold"] is True
    assert config["metrics"]["below_min_rows_in_macro_average"] is False
    assert config["metrics"]["below_min_rows_shown_and_flagged"] is True
    assert "below_min_rows" not in config["metrics"]
    assert config["splits"]["headline"]["evaluation_weighting"] == "equal_per_group"
    assert config["splits"]["sensitivities"]["training_weights"] == "inverse_group_size"
    assert "weighting" not in config["splits"]["headline"]
    assert "weighting" not in config["splits"]["sensitivities"]
    assert config["inference"]["n_eff_aggregation"] == "sum_of_station_ar1_values"
    assert config["inference"]["n_eff_is_upper_bound_if_stations_dependent"] is True
    assert config["metrics"]["regimes"]["quantile_edges_from"] == "pooled_observed_held_out_rows"
    assert config["splits"]["artifacts"]["indices_hash_algorithm"] == "sha256"
