import pytest
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from tests.support_models import budget_settings, models_config, resolved

LEARNERS = {
    "random_forest": RandomForestRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
}
REGISTERED_SPACES = {
    "random_forest": {
        "n_estimators": ("integer", "uniform", 100, 500),
        "max_features": ("float", "uniform", 0.33, 1.0),
        "min_samples_leaf": ("integer", "log_uniform", 1, 20),
    },
    "hist_gradient_boosting": {
        "max_iter": ("integer", "log_uniform", 100, 500),
        "learning_rate": ("float", "log_uniform", 0.02, 0.3),
        "max_leaf_nodes": ("integer", "uniform", 15, 63),
        "min_samples_leaf": ("integer", "log_uniform", 5, 50),
    },
}
REGISTERED_FIXED = {
    "random_forest": {
        "max_depth": None,
        "bootstrap": True,
        "criterion": "squared_error",
        "n_jobs": 1,
        "random_state": "learner_seed",
    },
    "hist_gradient_boosting": {
        "max_depth": None,
        "loss": "squared_error",
        "early_stopping": False,
        "l2_regularization": 0.0,
        "random_state": "learner_seed",
        "thread_limit": 1,
    },
}
SETTINGS_OUTSIDE_THE_ESTIMATOR = {"thread_limit"}
OBJECTIVE_SCALES = {"turbidity": "log10", "dissolved_oxygen": "raw", "fchl": "raw"}
RAW_UNITS = {"dissolved_oxygen": "mg/L", "fchl": "RFU"}
PYTHON_TYPES = {"integer": int, "float": float}
SPACE_CASES = [
    (learner, parameter) for learner, space in REGISTERED_SPACES.items() for parameter in space
]


def space(learner: str, parameter: str) -> dict:
    return models_config()["search_spaces"][learner][parameter]


@pytest.mark.parametrize("learner", REGISTERED_SPACES)
def test_registered_spaces(learner):
    registered = models_config()["search_spaces"][learner]
    as_tuples = {
        name: (entry["type"], entry["distribution"], entry["low"], entry["high"])
        for name, entry in registered.items()
    }
    assert as_tuples == REGISTERED_SPACES[learner]


@pytest.mark.parametrize(("learner", "parameter"), SPACE_CASES)
def test_bounds_lie_inside_the_benchmarked_levels(learner, parameter):
    levels = budget_settings()["learners"][learner]["levels"][parameter]
    measured = [level for level in levels if level is not None]
    entry = space(learner, parameter)
    assert min(measured) <= entry["low"] < entry["high"] <= max(measured)


@pytest.mark.parametrize(("learner", "parameter"), SPACE_CASES)
def test_bounds_have_the_declared_type(learner, parameter):
    entry = space(learner, parameter)
    expected = PYTHON_TYPES[entry["type"]]
    assert isinstance(entry["low"], expected)
    assert isinstance(entry["high"], expected)


@pytest.mark.parametrize(("learner", "parameter"), SPACE_CASES)
def test_log_uniform_bounds_are_positive(learner, parameter):
    entry = space(learner, parameter)
    if entry["distribution"] == "log_uniform":
        assert entry["low"] > 0


@pytest.mark.parametrize("learner", REGISTERED_FIXED)
def test_registered_fixed_parameters(learner):
    assert models_config()["fixed_parameters"][learner] == REGISTERED_FIXED[learner]


@pytest.mark.parametrize("learner", LEARNERS)
def test_parameters_are_estimator_parameters(learner):
    config = models_config()
    known = set(LEARNERS[learner]().get_params())
    searched = set(config["search_spaces"][learner])
    fixed = set(config["fixed_parameters"][learner]) - SETTINGS_OUTSIDE_THE_ESTIMATOR
    assert searched <= known
    assert fixed <= known


@pytest.mark.parametrize("learner", LEARNERS)
def test_no_parameter_is_both_searched_and_fixed(learner):
    config = models_config()
    assert not set(config["search_spaces"][learner]) & set(config["fixed_parameters"][learner])


@pytest.mark.parametrize("learner", LEARNERS)
def test_learner_benchmark_fixed_settings_agree(learner):
    benchmark_fixed = budget_settings()["learners"][learner]["fixed"]
    registered_fixed = models_config()["fixed_parameters"][learner]
    for name, value in benchmark_fixed.items():
        assert registered_fixed[name] == value


def test_objective_points_to_the_headline_mse():
    config = models_config()
    objective = config["optimization"]["objective"]
    values = resolved(config)
    assert values[objective["pointer"]] == "headline_mse"
    assert values["objective_inner_folds"] == "leave_group_out"
    assert objective["fold_score"] == "mse_on_held_out_rows"
    assert objective["aggregation"] == "mean_over_inner_folds"
    assert objective["fold_weight"] == "equal"


@pytest.mark.parametrize("target", OBJECTIVE_SCALES)
def test_objective_scale_per_target(target):
    config = models_config()
    objective = config["optimization"]["objective"]
    targets = resolved(config)[objective["scale_pointer"]]
    assert targets[target][objective["scale_field"]] == OBJECTIVE_SCALES[target]


def test_turbidity_scale_matches_the_registered_objective_scale():
    config = models_config()
    values = resolved(config)
    assert values["targets"]["turbidity"]["scale"] == values["turbidity_objective_scale"]


@pytest.mark.parametrize("target", RAW_UNITS)
def test_raw_scale_units(target):
    assert resolved(models_config())["targets"][target]["unit"] == RAW_UNITS[target]
