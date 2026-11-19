import math

import numpy as np
import optuna
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from rivwq.validation import features as ft
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_jobs as jobs
from rivwq.validation import runner_learners as rl
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import splits as sp
from tests import support_runner as support
from tests import support_runner_models as sm

S_FEATURES = ["doy_sin_1", "doy_cos_1", "doy_sin_2", "doy_cos_2"]


def models():
    return support.inputs()["models"]


def record(number, objective, state="COMPLETE"):
    return {"number": number, "objective": objective, "state": state, "params": {"n": number}}


def toy_unit(learner=sm.RF):
    return sm.find("bo", learner, "fchl", sm.FCHL_STATION, "S", sm.fchl_folds(1)[0])


def toy_data(folds):
    rng = np.random.default_rng(3)
    index = np.arange(12)
    features = pd.DataFrame(rng.normal(size=(12, 2)), index=index, columns=["a", "b"])
    values = pd.Series(rng.normal(size=12), index=index)
    ids = pd.DataFrame({sp.CV_GROUP: ["g"] * 12}, index=index)
    return md.UnitData(features, values, ids, folds, index, "raw", [])


def test_equal_weight_objective_differs_from_pooled_mse():
    observed_a, predicted_a = np.zeros(2), np.ones(2)
    observed_b, predicted_b = np.zeros(4), np.full(4, 3.0)
    scores = [rl.fold_mse(observed_a, predicted_a), rl.fold_mse(observed_b, predicted_b)]
    assert scores == [1.0, 9.0]
    assert rl.equal_weight_objective(scores) == 5.0
    pooled = rl.fold_mse(np.zeros(6), np.concatenate([predicted_a, predicted_b]))
    assert pooled == pytest.approx(38 / 6)
    with pytest.raises(rl.EmptyFoldError):
        rl.equal_weight_objective([])


def test_inner_scores_are_per_fold_mse_of_the_tuning_seed_fit():
    folds = [
        md.FoldRows("x", np.arange(0, 8), np.arange(8, 10)),
        md.FoldRows("y", np.arange(2, 12), np.arange(0, 2)),
    ]
    data = toy_data(folds)
    params = {"n_estimators": 100, "max_features": 0.5, "min_samples_leaf": 2}
    scores = rm.inner_scores(toy_unit(), data, support.inputs(), params)
    expected = []
    for fold in folds:
        model = RandomForestRegressor(
            n_estimators=100,
            max_features=0.5,
            min_samples_leaf=2,
            bootstrap=True,
            criterion="squared_error",
            max_depth=None,
            n_jobs=1,
            random_state=models()["optimization"]["tuning_learner_seed"],
        )
        model.fit(data.features.loc[fold.train].to_numpy(), data.values.loc[fold.train])
        predicted = model.predict(data.features.loc[fold.test].to_numpy())
        expected.append(float(np.mean((predicted - data.values.loc[fold.test].to_numpy()) ** 2)))
    assert scores == expected


def test_best_trial_takes_the_first_of_tied_trials_and_skips_failures():
    records = [
        record(0, 2.0),
        record(1, 1.0),
        record(2, None, "FAIL"),
        record(3, 1.0),
        record(4, float("nan"), "COMPLETE"),
    ]
    assert rl.best_trial(records)["number"] == 1
    assert rl.best_trial([record(0, None, "FAIL")]) is None


def test_search_space_sampling_matches_models_yaml():
    for learner in (sm.RF, sm.HGB):
        space = models()["search_spaces"][learner]
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        study.optimize(lambda trial, s=space: (rl.suggest_parameters(trial, s), 0.0)[1], 40)
        for trial in study.trials:
            assert set(trial.params) == set(space)
            for name, entry in space.items():
                distribution = trial.distributions[name]
                value = trial.params[name]
                assert distribution.log == (entry["distribution"] == rl.LOG_UNIFORM)
                assert distribution.low == entry["low"]
                assert distribution.high == entry["high"]
                expected_type = int if entry["type"] == rl.INTEGER else float
                assert isinstance(value, expected_type)
                assert entry["low"] <= value <= entry["high"]


def test_fixed_parameters_come_from_models_yaml():
    for learner in (sm.RF, sm.HGB):
        fixed = models()["fixed_parameters"][learner]
        estimator, thread_limit = rl.build_estimator(learner, fixed, {}, 3)
        settings = estimator.get_params()
        assert settings["random_state"] == 3
        for name, value in fixed.items():
            if name == rl.THREAD_LIMIT:
                assert thread_limit == value == 1
            elif value != rl.LEARNER_SEED:
                assert settings[name] == value
    rf, _ = rl.build_estimator(sm.RF, models()["fixed_parameters"][sm.RF], {}, 0)
    assert rf.get_params()["n_jobs"] == 1 and rf.get_params()["bootstrap"] is True
    hgb, _ = rl.build_estimator(sm.HGB, models()["fixed_parameters"][sm.HGB], {}, 0)
    assert hgb.get_params()["early_stopping"] is False
    assert hgb.get_params()["l2_regularization"] == 0.0
    with pytest.raises(rl.LearnerError, match="also fixed"):
        rl.estimator_settings({"n_jobs": 1}, {"n_jobs": 2}, 0)


def test_optuna_settings_follow_models_yaml():
    study = rm.make_study(support.inputs())
    optimization = models()["optimization"]
    assert isinstance(study.sampler, optuna.samplers.TPESampler)
    assert isinstance(study.pruner, optuna.pruners.NopPruner)
    assert study.direction.name.lower() == optimization["direction"]
    assert study.sampler._n_startup_trials == optimization["startup_trials"]
    assert study.sampler._multivariate is optimization["sampler_settings"]["multivariate"]


def test_training_mean_floor_on_a_toy():
    predicted = rl.floor_prediction(
        rl.TRAINING_MEAN,
        pd.DataFrame(index=range(3)),
        np.array([1.0, 2.0, 6.0]),
        pd.DataFrame(index=range(2)),
    )
    assert predicted.tolist() == [3.0, 3.0]


def test_harmonic_floor_recovers_an_exact_linear_signal():
    rng = np.random.default_rng(1)
    train = pd.DataFrame(rng.normal(size=(20, 4)), columns=S_FEATURES)
    test = pd.DataFrame(rng.normal(size=(5, 4)), columns=S_FEATURES)
    weights = np.array([2.0, -3.0, 0.5, 1.5])
    target = 1.0 + train.to_numpy() @ weights
    predicted = rl.floor_prediction(rl.HARMONIC, train, target, test)
    assert predicted == pytest.approx(1.0 + test.to_numpy() @ weights)
    coefficients = rl.harmonic_coefficients(train, target)
    assert coefficients == pytest.approx(np.concatenate([[1.0], weights]))


def test_training_weights_on_a_toy():
    groups = pd.Series(["a", "a", "a", "b"])
    weights = rl.inverse_group_weights(groups, 1.0)
    assert weights == pytest.approx([2 / 3, 2 / 3, 2 / 3, 2.0])
    assert weights.mean() == pytest.approx(1.0)


def test_training_weights_unit_passes_the_weights_to_the_fit(model_sources, monkeypatch):
    unit = sm.find("refit_only", sm.HGB, "dissolved_oxygen", "training_weights", "S", "broad")
    seen = []
    original = rl.fit_predict

    def capture(*args, sample_weight=None, **kwargs):
        seen.append(sample_weight)
        return original(*args, sample_weight=sample_weight, **kwargs)

    monkeypatch.setattr(rl, "fit_predict", capture)
    best = {
        "best_params": {
            "max_iter": 100,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 5,
        }
    }
    job = sm.make_job(model_sources)
    job.run(jobs.JobRequest(unit, best, (0, 1)))
    data = md.load_unit_data(unit, model_sources, support.inputs())
    (fold,) = data.folds
    groups = data.ids.loc[fold.train, sp.CV_GROUP]
    counts = groups.map(groups.value_counts()).to_numpy(dtype=float)
    expected = (1 / counts) / np.mean(1 / counts)
    assert len(seen) == 2
    for weights in seen:
        assert weights == pytest.approx(expected)
    assert len(np.unique(np.round(expected, 12))) > 1


def test_refit_uses_the_dependency_hyperparameters_and_every_seed(model_sources, monkeypatch):
    unit = sm.find("refit", sm.RF, "fchl", sm.FCHL_STATION, "S", sm.fchl_folds(1)[0])
    seen = []
    original = rl.fit_predict

    def capture(learner, fixed, params, seed, *args, **kwargs):
        seen.append((params, seed, kwargs.get("sample_weight")))
        return original(learner, fixed, params, seed, *args, **kwargs)

    monkeypatch.setattr(rl, "fit_predict", capture)
    params = {"n_estimators": 101, "max_features": 0.7, "min_samples_leaf": 3}
    result = sm.make_job(model_sources).run(
        jobs.JobRequest(unit, {"best_params": params}, tuple(support.plan().seeds))
    )
    assert [seed for _, seed, _ in seen] == support.plan().seeds == [0, 1, 2, 3, 4]
    assert all(used == params and weights is None for used, _, weights in seen)
    assert result.summary["hyperparameters"] == params
    assert result.summary["hyperparameters_from"] == unit.depends_on


def test_prediction_file_has_the_declared_columns_and_row_ids(model_sources):
    unit = sm.find("refit", sm.HGB, "turbidity", "headline", "Full", "broad")
    params = {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 5}
    job = sm.make_job(model_sources)
    result = job.run(jobs.JobRequest(unit, {"best_params": params}, (0, 1, 2, 3, 4)))
    assert sorted(result.files) == [sm.predictions_name()]
    frame = sm.predictions_from_bytes(result.files[sm.predictions_name()])
    assert list(frame.columns) == rm.PREDICTION_COLUMNS
    data = md.load_unit_data(unit, model_sources, support.inputs())
    (fold,) = data.folds
    split = ft.read_split(
        model_sources.splits_dir / "headline_leave_one_cv_group_out__turbidity.parquet",
        support.inputs()["settings"],
    )
    test_rows = split[(split["fold"] == "broad") & (split["role"] == "test")]
    expected = np.intersect1d(test_rows[sp.ROW_INDEX], data.rows)
    for seed in range(5):
        part = frame[frame["seed"] == seed]
        assert part[sp.ROW_INDEX].tolist() == expected.tolist()
    assert set(frame["fold"]) == {"broad"}
    assert set(frame[sp.CV_GROUP]) == {"broad"}
    assert set(frame["target"]) == {"turbidity"}
    assert set(frame["target_scale"]) == {"log10"}
    assert np.isfinite(frame["prediction"]).all()
    assert result.summary["target_scale"] == "log10"


def test_floor_files_have_the_same_columns_and_no_seed(model_sources):
    unit = sm.find(
        "floor",
        "linear_harmonic_regression_on_S",
        "fchl",
        sm.FCHL_STATION,
        "S",
        sm.fchl_folds(1)[0],
    )
    result = sm.make_job(model_sources).run(jobs.JobRequest(unit, None, (0, 1)))
    frame = sm.predictions_from_bytes(result.files[sm.predictions_name()])
    assert list(frame.columns) == rm.PREDICTION_COLUMNS
    assert frame["seed"].isna().all()
    assert set(frame["target_scale"]) == {"raw"}
    assert result.summary["features"] == S_FEATURES


def test_floors_use_the_full_rows_and_the_outer_fold(model_sources):
    mean_unit = sm.find("floor", "training_mean", "dissolved_oxygen", "headline", "none", "broad")
    refit_unit = sm.find("refit", sm.RF, "dissolved_oxygen", "headline", "Full", "broad")
    floor = md.load_unit_data(mean_unit, model_sources, support.inputs())
    refit = md.load_unit_data(refit_unit, model_sources, support.inputs())
    assert floor.rows.tolist() == refit.rows.tolist()
    assert floor.folds[0].train.tolist() == refit.folds[0].train.tolist()
    assert floor.folds[0].test.tolist() == refit.folds[0].test.tolist()
    assert list(floor.features.columns) == []


def test_parquet_bytes_are_reproducible_on_a_rewrite(model_sources):
    unit = sm.find("floor", "training_mean", "fchl", sm.FCHL_STATION, "none", sm.fchl_folds(1)[0])
    job = sm.make_job(model_sources)
    first = job.run(jobs.JobRequest(unit, None, ()))
    second = job.run(jobs.JobRequest(unit, None, ()))
    data = first.files[sm.predictions_name()]
    assert data == second.files[sm.predictions_name()]
    assert rm.parquet_bytes(sm.predictions_from_bytes(data)) == data


@pytest.mark.parametrize(
    ("scenario", "inner", "column"),
    [(sm.FCHL_STATION, 3, sp.SITE), ("fchl_leave_year_out", 6, sp.YEAR)],
)
def test_fchl_inner_folds_leave_one_station_or_year_out_of_the_outer_training_rows(
    model_sources, scenario, inner, column
):
    unit = next(
        candidate
        for candidate in support.plan().units
        if candidate.kind == "bo"
        and candidate.scenario == scenario
        and candidate.feature_set == "S"
    )
    data = md.load_unit_data(unit, model_sources, support.inputs())
    tables = rd.load_tables(model_sources, support.inputs())
    labels = tables["metadata"].set_index(sp.ROW_INDEX)[column]
    outer = md.fold_rows(
        ft.read_split(
            model_sources.splits_dir / f"{scenario}__fchl.parquet", support.inputs()["settings"]
        ),
        unit.fold,
    )
    assert len(data.folds) == unit.inner_folds == inner
    held_out = []
    for fold in data.folds:
        assert labels.loc[fold.test].nunique() == 1
        assert labels.loc[fold.test].iloc[0] not in set(labels.loc[fold.train])
        assert set(fold.train) | set(fold.test) <= set(outer.train)
        held_out.append(str(labels.loc[fold.test].iloc[0]))
    assert sorted(held_out) == sorted(
        {str(value) for value in labels.loc[np.intersect1d(outer.train, data.rows)]}
    )


@pytest.mark.parametrize(
    ("target", "folds"), [("turbidity", 13), ("dissolved_oxygen", 11), ("fchl", 7)]
)
def test_frozen_bo_uses_every_group_or_year_as_an_inner_fold(model_sources, target, folds):
    unit = sm.find("bo", sm.HGB, target, "frozen", "S")
    data = md.load_unit_data(unit, model_sources, support.inputs())
    assert len(data.folds) == unit.inner_folds == folds
    held_out = np.concatenate([fold.test for fold in data.folds])
    assert sorted(held_out.tolist()) == data.rows.tolist()


def test_headline_inner_folds_come_from_the_inner_split_file(model_sources):
    unit = sm.find("bo", sm.RF, "turbidity", "headline", "S", "broad")
    data = md.load_unit_data(unit, model_sources, support.inputs())
    assert data.split_files == ["inner_leave_group_out__turbidity.parquet"]
    assert len(data.folds) == 12
    assert "broad" not in {fold.name for fold in data.folds}
    groups = data.ids[sp.CV_GROUP]
    for fold in data.folds:
        assert set(groups.loc[fold.test]) == {fold.name}


def test_turbidity_values_are_on_the_log10_scale(model_sources):
    unit = sm.find("bo", sm.HGB, "turbidity", "frozen", "S")
    data = md.load_unit_data(unit, model_sources, support.inputs())
    metadata = rd.load_tables(model_sources, support.inputs())["metadata"]
    raw = md.read_target_values(model_sources, support.inputs(), metadata)
    assert data.values.to_numpy() == pytest.approx(np.log10(raw.loc[data.rows].to_numpy()))
    assert data.scale == "log10"
    assert not math.isnan(data.values.sum())
