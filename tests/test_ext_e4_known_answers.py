import math

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import ext_e4 as e4
from rivwq.validation import ext_refit as er
from rivwq.validation import metrics
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import splits as sp
from tests import support_extension as sx

CONFIG = sx.config()
LEVELS = [0.8, 0.9]


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return sx.shared(tmp_path_factory)


@pytest.fixture(scope="module")
def planned(synthetic):
    ctx = sx.package_context(synthetic)
    return ctx, e4.plan(ctx)


@pytest.fixture(scope="module")
def small_run(planned, tmp_path_factory):
    ctx, found = planned
    chosen = [
        unit
        for unit in found["units"]
        if unit.target == "turbidity"
        and unit.learner == "random_forest"
        and unit.feature_set == "R"
        and unit.fold in ("kansas", "broad")
    ]
    run_dir = tmp_path_factory.mktemp("e4_small") / "e4.partial"
    sx.run_refits(ctx, run_dir, chosen, e4.job(ctx, found), 2)
    return ctx, found, chosen, run_dir


def test_the_conformal_rank_uses_exact_rationals():
    assert math.ceil((99 + 1) * 0.55) == 56
    assert e4.conformal_rank(99, 0.55) == 55
    assert e4.conformal_rank(9, 0.9) == 9
    assert e4.conformal_rank(10, 0.9) == 10
    assert e4.conformal_rank(19, 0.8) == 16
    assert e4.conformal_rank(99, 0.9) == 90
    assert e4.conformal_rank(4, 0.8) == 4


def test_the_finite_sample_quantile_is_the_k_th_smallest_or_infinite():
    scores = np.arange(9, 0, -1, dtype=float)
    assert e4.conformal_quantile(scores, 0.9) == 9.0
    assert e4.conformal_quantile(scores, 0.8) == 8.0
    assert e4.conformal_quantile([0.1, 0.2, 0.3], 0.9) == math.inf
    assert e4.conformal_quantile([], 0.8) == math.inf


def test_an_edge_value_goes_to_the_upper_bin_and_outside_values_to_the_end_bins():
    edges = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    found = metrics.assign_bins([1.0, -5.0, 99.0, 4.999, 0.0], edges)
    assert found.tolist() == [1, 0, 4, 4, 0]


def test_bin_edges_come_from_the_pool_only():
    pool = np.arange(100, dtype=float)
    found = e4.calibration(pool, np.ones(100), LEVELS, 5)
    assert np.allclose(found["edges"], np.quantile(pool, np.linspace(0, 1, 6)))
    assert found["bin_rows"] == [20, 20, 20, 20, 20]
    test = np.array([-50.0, 500.0, 10.0])
    before = found["edges"].copy()
    e4.half_widths(test, found, e4.BINNED, 0.9)
    assert np.array_equal(found["edges"], before)


def test_binned_half_widths_follow_the_bin_and_unbinned_ones_are_constant():
    pool = np.repeat(np.arange(5, dtype=float), 100)
    scores = np.repeat([0.1, 0.2, 0.3, 0.4, 0.5], 100)
    found = e4.calibration(pool, scores, LEVELS, 5)
    binned = e4.half_widths(np.array([0.0, 4.0]), found, e4.BINNED, 0.9)
    assert binned.tolist() == pytest.approx([0.1, 0.5])
    unbinned = e4.half_widths(np.array([0.0, 4.0]), found, e4.UNBINNED, 0.9)
    assert unbinned[0] == unbinned[1] == pytest.approx(0.5)


def test_coverage_is_close_to_nominal_on_exchangeable_data():
    rng = np.random.default_rng(11)
    for method in e4.METHODS:
        for level in LEVELS:
            found = []
            for _ in range(20):
                pool_prediction = rng.normal(0.0, 1.0, 1000)
                pool_score = np.abs(rng.normal(0.0, 0.2 + 0.2 * np.abs(pool_prediction)))
                calibrated = e4.calibration(pool_prediction, pool_score, LEVELS, 5)
                test_prediction = rng.normal(0.0, 1.0, 1000)
                test_error = rng.normal(0.0, 0.2 + 0.2 * np.abs(test_prediction))
                half = e4.half_widths(test_prediction, calibrated, method, level)
                found.append(np.mean(np.abs(test_error) <= half))
            assert np.mean(found) == pytest.approx(level, abs=0.01), (method, level)


def test_the_width_ratio_is_computed_per_seed_and_then_averaged():
    records = pd.DataFrame(
        [
            {
                "target": "t",
                "learner": "l",
                "level": 0.9,
                "method": "binned",
                sp.CV_GROUP: "g",
                "feature_set": "R",
                e4.SEED_WIDTHS: [1.0, 2.0],
            },
            {
                "target": "t",
                "learner": "l",
                "level": 0.9,
                "method": "binned",
                sp.CV_GROUP: "g",
                "feature_set": "Full",
                e4.SEED_WIDTHS: [2.0, 2.0],
            },
        ]
    )
    rows = e4.ratio_rows(records, ["target", "learner", "level", "method", sp.CV_GROUP], CONFIG)
    assert rows[0]["width_ratio_Full_over_R"] == pytest.approx(1.5)
    assert rows[0]["mean_width_R"] == pytest.approx(1.5)


def test_the_plan_has_96_units_with_the_headline_hyperparameters_of_each_outer_fold(planned):
    ctx, found = planned
    assert len(found["units"]) == 96
    assert sum(unit.inner_folds for unit in found["units"]) == 1064
    for unit in found["units"]:
        bo = found["bo_units"][unit.unit_id]
        assert found["data_units"][unit.unit_id] is bo
        assert (bo.kind, bo.scenario) == ("bo", "headline")
        assert (bo.target, bo.learner, bo.feature_set, bo.fold) == (
            unit.target,
            unit.learner,
            unit.feature_set,
            unit.fold,
        )
        assert unit.inner_folds == bo.inner_folds
        assert unit.feature_set in ("R", "Full")


def test_the_pool_of_g_contains_no_row_and_no_model_of_g(small_run):
    ctx, found, chosen, run_dir = small_run
    for unit in chosen:
        frame, summary = e4.read_unit(ctx, run_dir, unit)
        e4.assert_pool(frame, unit, summary, ctx.seeds())
        assert not (frame[sp.CV_GROUP] == unit.fold).any()
        assert (frame[sp.CV_GROUP] == frame[er.INNER_FOLD]).all()
        data = md.load_unit_data(found["data_units"][unit.unit_id], ctx.sources, ctx.inputs)
        groups = data.ids[sp.CV_GROUP]
        assert len(data.folds) == unit.inner_folds
        for fold in data.folds:
            trained_on = set(groups.loc[fold.train])
            assert unit.fold not in trained_on and fold.name not in trained_on
            assert set(groups.loc[fold.test]) == {fold.name}


def test_a_pool_with_a_row_of_the_outer_fold_is_refused(small_run):
    ctx, _, chosen, run_dir = small_run
    unit = chosen[0]
    frame, summary = e4.read_unit(ctx, run_dir, unit)
    changed = frame.copy()
    changed.loc[changed.index[0], sp.CV_GROUP] = unit.fold
    with pytest.raises(e4.PoolError, match="rows of the outer fold"):
        e4.assert_pool(changed, unit, summary, ctx.seeds())
    with pytest.raises(e4.PoolError, match="seeds"):
        e4.assert_pool(frame[frame[rm.SEED] != 0], unit, summary, ctx.seeds())


def test_pool_scores_are_absolute_residuals_on_the_model_scale(small_run):
    ctx, _, chosen, run_dir = small_run
    unit = chosen[0]
    frame, _ = e4.read_unit(ctx, run_dir, unit)
    observed = pd.Series([1.0, 2.0], index=pd.Index([0, 1]))
    sample = frame.iloc[:2].copy()
    sample[sp.ROW_INDEX] = [0, 1]
    pool = e4.pool_rows(sample, unit, observed)
    expected = np.abs(np.array([1.0, 2.0]) - sample[rm.PREDICTION].to_numpy())
    assert pool[e4.SCORE].to_numpy() == pytest.approx(expected)
    assert list(pool.columns[:-1]) == e4.POOL_COLUMNS[:-1]
