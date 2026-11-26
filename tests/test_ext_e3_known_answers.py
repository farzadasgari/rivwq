import inspect
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from rivwq.validation import ext_e3 as e3
from rivwq.validation import splits as sp
from tests import support_extension as sx

CONFIG = sx.config()
SETTINGS = sx.inputs()["settings"]
STUB = SimpleNamespace(config=CONFIG, settings=lambda: SETTINGS)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return sx.shared(tmp_path_factory)


@pytest.fixture(scope="module")
def tables(synthetic):
    return e3.e3_tables(sx.package_context(synthetic))


def test_thresholds_equal_the_config_and_d37():
    assert e3.thresholds(CONFIG, "turbidity") == [50.0, 200.0]
    assert e3.thresholds(CONFIG, "dissolved_oxygen") == [5.0]
    assert CONFIG["e3"]["thresholds_from_data"] is False


def test_thresholds_are_never_estimated_from_data():
    assert list(inspect.signature(e3.thresholds).parameters) == ["config", "target"]
    source = inspect.getsource(e3)
    for word in ("quantile", "percentile", "median", "argmax", "argmin", "minimize"):
        assert word not in source


def test_turbidity_events_are_at_or_above_and_oxygen_events_are_below():
    events = e3.observed_events([49.9, 50.0, 50.1], "turbidity", 50.0, CONFIG)
    assert events.tolist() == [False, True, True]
    events = e3.observed_events([4.9, 5.0, 5.1], "dissolved_oxygen", 5.0, CONFIG)
    assert events.tolist() == [True, False, False]


def test_predicted_turbidity_events_compare_with_log10_of_the_threshold():
    found = e3.predicted_events(np.log10([49.0, 50.0, 51.0]), "turbidity", 50.0, CONFIG, SETTINGS)
    assert found.tolist() == [False, True, True]
    rng = np.random.default_rng(7)
    prediction = rng.uniform(0.0, 3.0, 500)
    raw = 10.0**prediction >= 200.0
    assert (e3.predicted_events(prediction, "turbidity", 200.0, CONFIG, SETTINGS) == raw).all()


def test_predicted_oxygen_events_are_below_the_threshold_in_mg_per_litre():
    found = e3.predicted_events([4.9, 5.0, 7.0], "dissolved_oxygen", 5.0, CONFIG, SETTINGS)
    assert found.tolist() == [True, False, False]


def test_hand_computed_confusion_table_hit_rate_and_false_alarm_ratio():
    observed = np.array([True, True, True, False, False, False, False])
    predicted = np.array([True, False, True, True, False, False, False])
    counts = e3.confusion(observed, predicted)
    assert counts == {"tp": 2, "fp": 1, "fn": 1, "tn": 3}
    assert e3.hit_rate(counts) == pytest.approx(2 / 3)
    assert e3.false_alarm_ratio(counts) == pytest.approx(1 / 3)


def test_the_false_alarm_ratio_is_not_defined_without_a_predicted_event_and_is_counted():
    assert math.isnan(e3.false_alarm_ratio({"tp": 0, "fp": 0, "fn": 4, "tn": 9}))
    per_seed = [
        {"hit_rate": 0.0, "false_alarm_ratio": float("nan"), "auc": 0.6},
        {"hit_rate": 0.5, "false_alarm_ratio": 0.5, "auc": 0.8},
    ]
    found = e3.averaged(per_seed)
    assert found["false_alarm_ratio"] == 0.5
    assert found["false_alarm_ratio_seeds_averaged"] == 1
    assert found["false_alarm_ratio_not_defined_seeds"] == 1
    assert found["hit_rate"] == 0.25 and found["auc"] == pytest.approx(0.7)
    assert found["auc_seeds_averaged"] == 2


def test_auc_by_ranks_equals_scikit_learn_with_ties():
    rng = np.random.default_rng(8)
    for _ in range(25):
        observed = rng.random(60) < 0.3
        score = np.round(rng.normal(size=60), 1)
        assert e3.auc_by_ranks(score, observed) == pytest.approx(roc_auc_score(observed, score))
    assert math.isnan(e3.auc_by_ranks([1.0, 2.0], [True, True]))


def test_oxygen_auc_uses_minus_the_prediction():
    observed = np.array([True, True, False, False])
    prediction = np.array([3.0, 4.0, 8.0, 9.0])
    score = e3.event_score(prediction, "dissolved_oxygen", CONFIG)
    assert score.tolist() == [-3.0, -4.0, -8.0, -9.0]
    assert e3.auc_by_ranks(score, observed) == 1.0
    found = e3.seed_metrics(observed, prediction, "dissolved_oxygen", 5.0, STUB)
    assert found["auc"] == 1.0 and found["hit_rate"] == 1.0


def test_the_evaluable_rule_uses_counts_only():
    assert e3.evaluable(30, 10, CONFIG, 30)
    assert not e3.evaluable(29, 10, CONFIG, 30)
    assert not e3.evaluable(30, 9, CONFIG, 30)
    assert not e3.evaluable(30, 21, CONFIG, 30)


def test_events_table_lists_every_group_and_threshold(tables, synthetic):
    events = tables["events"]
    groups = {"turbidity": 13, "dissolved_oxygen": 11}
    for target, count in groups.items():
        part = events[events["target"] == target]
        assert len(part) == count * len(e3.thresholds(CONFIG, target))
    assert (events["events"] + events["non_events"] == events["test_rows"]).all()
    assert events["evaluable"].any()


def test_scores_exist_only_for_evaluable_groups_and_both_models(tables):
    events, scores = tables["events"], tables["scores"]
    usable = events[events["evaluable"]]
    keys = set(zip(usable["target"], usable["threshold"], usable[sp.CV_GROUP], strict=True))
    found = set(zip(scores["target"], scores["threshold"], scores[sp.CV_GROUP], strict=True))
    assert found == keys
    assert set(scores["model"]) == {"Full", "R"}
    assert (scores["hit_rate_seeds_averaged"] == 5).all()


def test_summary_macro_values_follow_the_scores(tables):
    scores, summary = tables["scores"], tables["summary"]
    assert not [column for column in summary.columns if "interval" in column]
    for _, row in summary.iterrows():
        part = scores[
            (scores["target"] == row["target"]) & (scores["threshold"] == row["threshold"])
        ]
        part = part[part["learner"] == row["learner"]]
        first = part[part["model"] == row["first"]].set_index(sp.CV_GROUP)[row["metric"]]
        second = part[part["model"] == row["second"]].set_index(sp.CV_GROUP)[row["metric"]]
        both = pd.concat([first, second], axis=1).dropna()
        assert row["groups_used"] == len(both)
        if len(both):
            assert row["macro_first"] == pytest.approx(both.iloc[:, 0].mean())
            assert row["difference"] == pytest.approx((both.iloc[:, 0] - both.iloc[:, 1]).mean())
    for frame in tables.values():
        assert (frame["status_line"] == CONFIG["extension"]["status_line"]).all()
