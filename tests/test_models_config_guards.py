import inspect
import warnings

import optuna
import pytest

from tests.support_models import (
    LOCK_PATH,
    POINTER_SECTIONS,
    models_config,
    models_text,
    pointer_names,
    resolved,
)

STUB_TOP_LEVEL_KEYS = ["families", "search_spaces", "optimization"]
STUB_FAMILIES_KEPT = ["linear", "harmonic_seasonal", "random_forest", "mlp", "stack"]
STUB_SPACES_KEPT = ["random_forest", "mlp", "stack"]
STUB_OPTIMIZATION_KEYS = ["trials", "seed"]
RENAMED_FROM = "gradient_boosting"
RENAMED_TO = "hist_gradient_boosting"
NOT_REGISTERED = ["mlp", "tabpfn", "stack"]
REGISTERED_SEEDS = [0, 1, 2, 3, 4]


def test_file_loads_as_a_mapping():
    assert isinstance(models_config(), dict)


def test_file_has_no_comment_marker():
    assert "#" not in models_text()


@pytest.mark.parametrize("key", STUB_TOP_LEVEL_KEYS)
def test_stub_top_level_keys_still_exist(key):
    assert key in models_config()


@pytest.mark.parametrize("family", STUB_FAMILIES_KEPT)
def test_stub_families_still_exist(family):
    assert family in models_config()["families"]


@pytest.mark.parametrize("name", STUB_SPACES_KEPT)
def test_stub_search_space_entries_still_exist(name):
    assert name in models_config()["search_spaces"]


@pytest.mark.parametrize("key", STUB_OPTIMIZATION_KEYS)
def test_stub_optimization_keys_still_exist(key):
    assert key in models_config()["optimization"]


def test_gradient_boosting_is_renamed_to_hist_gradient_boosting():
    config = models_config()
    assert RENAMED_FROM not in config["families"]
    assert RENAMED_FROM not in config["search_spaces"]
    assert RENAMED_TO in config["families"]
    assert RENAMED_TO in config["search_spaces"]


@pytest.mark.parametrize("name", NOT_REGISTERED)
def test_unregistered_learners_are_null(name):
    spaces = models_config()["search_spaces"]
    assert name in spaces
    assert spaces[name] is None


def test_trial_counts_and_seeds():
    optimization = models_config()["optimization"]
    assert optimization["trials"] == 50
    assert optimization["startup_trials"] == 10
    assert optimization["seed"] == 0
    assert optimization["tuning_learner_seed"] == 0
    assert optimization["direction"] == "minimize"
    assert optimization["scheme"] == "tune_once"


def test_startup_trials_fit_inside_the_trials():
    optimization = models_config()["optimization"]
    assert 0 < optimization["startup_trials"] < optimization["trials"]


def test_sampler_is_named_as_the_installed_library_names_it():
    optimization = models_config()["optimization"]
    assert optimization["library"] == optuna.__name__
    sampler = getattr(optuna.samplers, optimization["sampler"])
    parameters = inspect.signature(sampler.__init__).parameters
    assert "n_startup_trials" in parameters
    assert "seed" in parameters


def test_startup_trials_are_counted_inside_the_trials():
    assert models_config()["optimization"]["startup_trials_counted_in_trials"] is True


def test_no_pruner():
    assert models_config()["optimization"]["pruner"] == "none"


def test_named_sampler_settings_are_accepted_by_the_sampler():
    optimization = models_config()["optimization"]
    sampler = getattr(optuna.samplers, optimization["sampler"])
    parameters = inspect.signature(sampler.__init__).parameters
    assert set(optimization["sampler_settings"]) <= set(parameters)
    assert optimization["sampler_settings_not_listed"] == "library_defaults"


def test_multivariate_is_named_and_matches_the_installed_default():
    optimization = models_config()["optimization"]
    assert optimization["sampler_settings"] == {"multivariate": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler = getattr(optuna.samplers, optimization["sampler"])()
    default = sampler._parzen_estimator_parameters.multivariate
    assert optimization["sampler_settings"]["multivariate"] == default


def test_best_trial_ties_go_to_the_first_trial():
    refit = models_config()["optimization"]["refit"]
    assert refit["configuration"] == "best_trial"
    assert refit["ties"] == "first_trial"


def test_library_version_comes_from_the_lockfile():
    optimization = models_config()["optimization"]
    assert optimization["library_version_from"] == LOCK_PATH.name
    assert f'name = "{optimization["library"]}"' in LOCK_PATH.read_text(encoding="utf-8")


def test_every_pointer_resolves():
    config = models_config()
    values = resolved(config)
    assert set(values) == set(pointer_names(config))


def test_pointer_names_are_unique_across_sections():
    config = models_config()
    names = [name for section in POINTER_SECTIONS for name in config[section]["names"]]
    assert len(names) == len(set(names))


def test_seeds_pointer_resolves_to_five_seeds():
    config = models_config()
    seeds_name = config["optimization"]["refit"]["learner_seeds_pointer"]
    assert resolved(config)[seeds_name] == REGISTERED_SEEDS
    assert config["refit_only"]["learner_seeds_pointer"] == seeds_name


def test_tuning_seed_is_the_first_refit_seed():
    config = models_config()
    seeds = resolved(config)[config["optimization"]["refit"]["learner_seeds_pointer"]]
    assert config["optimization"]["tuning_learner_seed"] == seeds[0]
    assert config["optimization"]["refit"]["tuning_learner_seed_refit_repeats_tuning_randomness"]


def test_later_analyses_are_labelled_not_pre_registered():
    assert models_config()["analyses_added_later"] == "not pre-registered"


def test_decision_reference():
    assert models_config()["decision"] == "D17"
