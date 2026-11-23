import math

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import inference, metrics, scoring
from rivwq.validation import sensitivity_regimes as srg
from rivwq.validation import sensitivity_scoring as ss
from tests import support_sensitivity_scoring as sss

RF = "random_forest"
HGB = "hist_gradient_boosting"
TURBIDITY = "turbidity"


def regime_data(groups: dict, raw_values: np.ndarray, sizes=None) -> ss.ScenarioData:
    observed = np.log10(raw_values)
    rows = sss.tiny_rows(groups, TURBIDITY, observed)
    rows[ss.OBSERVED_RAW] = raw_values
    return sss.tiny_data("headline", rows, sizes or {"Full": 0.1, "R": 0.2})


def side_table(data: ss.ScenarioData) -> pd.DataFrame:
    return srg.regime_tables({TURBIDITY: data}, sss.context())["regimes"]


def test_a_row_at_exactly_200_fnu_is_above():
    raw = pd.Series([199.9, 200.0, 200.1, 5.0])
    assert list(srg.side_labels(raw, sss.config())) == ["below", "above", "above", "below"]
    assert sss.config()["regimes"]["at_threshold"] == "above"


def test_side_numbers_by_hand_with_rows_at_the_threshold():
    raw = np.concatenate([np.full(40, 10.0), np.full(35, 200.0), np.full(5, 500.0)])
    data = regime_data({"a": 40, "b": 40}, raw)
    table = side_table(data)
    above = table[(table["learner"] == RF) & (table["side"] == "above")].iloc[0]
    assert above["rows"] == 40
    assert above["rows_at_threshold"] == 35
    assert above["log_error_Full"] == pytest.approx(0.01)
    assert above["log_error_R"] == pytest.approx(0.04)
    assert above["delta"] == pytest.approx(math.log(0.25))
    assert above["included"]


def test_bias_is_the_signed_log10_error_averaged_over_seeds_and_rows():
    raw = np.full(60, 50.0)
    data = regime_data({"a": 30, "b": 30}, raw)
    observed = data.rows[ss.OBSERVED]
    seeds = scoring.seeds(sss.settings())
    for learner in (RF, HGB):
        data.models[(learner, "Full")] = pd.DataFrame(
            {seed: observed + 0.1 * seed for seed in seeds}, index=data.rows.index
        )
    table = side_table(data)
    below = table[(table["learner"] == RF) & (table["side"] == "below")].iloc[0]
    assert below["bias_Full"] == pytest.approx(0.2)
    assert below["bias_R"] == pytest.approx(0.0)
    assert below["log_error_Full"] == pytest.approx(np.mean([(0.1 * seed) ** 2 for seed in seeds]))


def test_a_side_with_fewer_than_30_rows_gets_no_numbers():
    raw = np.concatenate([np.full(50, 10.0), np.full(29, 300.0)])
    data = regime_data({"a": 50, "b": 29}, raw)
    above = side_table(data).query("side == 'above' and learner == @RF").iloc[0]
    assert above["rows"] == 29
    assert not above["included"]
    assert above["flag_below_min_rows"]
    for name in srg.REPLICATE_STATISTICS:
        assert math.isnan(above[name])


def independent_replicates(groups: list[str], part: pd.DataFrame, settings: dict):
    boot = inference.bootstrap_settings(settings)
    rng = np.random.default_rng(boot["seed"])
    draws = rng.integers(0, len(groups), size=(boot["resamples"], len(groups)))
    rows, deltas = [], []
    for draw in draws:
        chosen = pd.concat([part[part[ss.GROUP] == groups[index]] for index in draw])
        rows.append(len(chosen))
        if len(chosen):
            model = np.mean(chosen["e_model"])
            reference = np.mean(chosen["e_reference"])
            deltas.append(math.log(model) - math.log(reference))
    return np.array(rows), np.array(deltas)


def test_group_bootstrap_resamples_every_cv_group_pools_rows_and_drops_empty_replicates():
    raw = np.concatenate([np.full(40, 10.0), np.full(40, 10.0), np.full(30, 400.0), [10.0] * 10])
    rng = np.random.default_rng(3)
    data = regime_data({"a": 40, "b": 40, "c": 40}, raw)
    for learner in (RF, HGB):
        for name, scale in (("Full", 0.1), ("R", 0.2)):
            noise = rng.normal(0, scale, (len(raw), 5))
            data.models[(learner, name)] = pd.DataFrame(
                data.rows[ss.OBSERVED].to_numpy()[:, None] + noise,
                index=data.rows.index,
                columns=scoring.seeds(sss.settings()),
            )
    table = side_table(data)
    above = table.query("side == 'above' and learner == @RF").iloc[0]
    observed = data.rows[ss.OBSERVED]
    errors = pd.DataFrame(
        {
            ss.GROUP: data.rows[ss.GROUP],
            "e_model": scoring.squared_errors(observed, data.models[(RF, "Full")]),
            "e_reference": scoring.squared_errors(observed, data.models[(RF, "R")]),
        }
    )
    part = errors[data.rows[ss.OBSERVED_RAW] >= 200]
    rows, deltas = independent_replicates(["a", "b", "c"], part, sss.settings())
    assert above["groups_resampled"] == 3
    assert above["groups_with_rows"] == 1
    assert above["dropped_replicates"] == int((rows == 0).sum()) > 0
    assert above["replicate_rows_minimum"] == 0
    assert above["replicate_rows_5th_percentile"] == pytest.approx(np.quantile(rows, 0.05))
    lower, upper = inference.percentile_interval(deltas, 0.95)
    assert above["delta_interval_lower"] == pytest.approx(lower)
    assert above["delta_interval_upper"] == pytest.approx(upper)
    assert above["replicates"] == 2000


def test_both_learners_and_both_sides_are_reported():
    raw = np.concatenate([np.full(40, 10.0), np.full(40, 300.0)])
    table = side_table(regime_data({"a": 40, "b": 40}, raw))
    assert sorted(zip(table["learner"], table["side"], strict=True)) == sorted(
        [(learner, side) for learner in (RF, HGB) for side in ("below", "above")]
    )
    assert "r2" not in " ".join(table.columns).lower()


def test_deciles_use_the_frozen_edges_point_values_and_the_30_row_rule():
    raw = np.geomspace(1.0, 1000.0, 400)
    data = regime_data({"a": 200, "b": 200}, raw)
    deciles = srg.regime_tables({TURBIDITY: data}, sss.context())["regime_deciles"]
    found = deciles[deciles["learner"] == RF]
    edges = metrics.decile_edges(raw, sss.settings())
    assert list(found["edge_lower_fnu"]) == pytest.approx(list(edges[:-1]))
    assert list(found["rows"]) == [40] * 10
    assert found["included"].all()
    assert np.allclose(found["delta"], math.log(0.25))
    assert set(found["interval"]) == {"none"}
    small = regime_data({"a": 100, "b": 100}, np.geomspace(1.0, 1000.0, 200))
    table = srg.regime_tables({TURBIDITY: small}, sss.context())["regime_deciles"]
    assert (~table["included"]).all()
    assert table["delta"].isna().all()
