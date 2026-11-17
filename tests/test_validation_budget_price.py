import math

import pandas as pd
import pytest

from rivwq.validation import budget

SIZES = [1000, 2000, 4000]
FEATURES = [4, 22]
SPREAD = 0.1
COSTLY_RATIO = 3.0
SPEEDUPS = {1: 1.0, 2: 1.8, 4: 3.0}


def power_law(rows: float, features: float) -> float:
    return rows / 1000 * features / 22


def constant(rows: float, features: float) -> float:
    return 1.0


def single_row(section, learner, config_name, rows, features, seconds, peak=200.0) -> dict:
    return {
        "section": section,
        "learner": learner,
        "config_name": config_name,
        "n_train": rows,
        "n_features": features,
        "workers": 1,
        "fit_seconds": seconds,
        "predict_seconds": 0.0,
        "peak_rss_mb": peak,
        "fits_per_hour": float("nan"),
    }


def measurements(time_of, spread: float = 0.0, learners=(budget.RANDOM_FOREST,)) -> pd.DataFrame:
    rows = []
    for learner in learners:
        for size in SIZES:
            for features in FEATURES:
                for sign in (-1, 1):
                    seconds = time_of(size, features) * (1 + sign * spread)
                    rows.append(
                        single_row(
                            budget.SIZE_FEATURES, learner, budget.MIDDLE, size, features, seconds
                        )
                    )
        for size in (SIZES[0], SIZES[-1]):
            for sign in (-1, 1):
                seconds = COSTLY_RATIO * time_of(size, 22) * (1 + sign * spread)
                rows.append(
                    single_row(budget.PARAMETERS, learner, "costliest", size, 22, seconds, 900.0)
                )
        rows.append(
            single_row(budget.CHECK, learner, "costliest", 2000, 4, COSTLY_RATIO * time_of(2000, 4))
        )
        for workers, speedup in SPEEDUPS.items():
            rows.append(
                {
                    "section": budget.THROUGHPUT,
                    "learner": learner,
                    "config_name": budget.MIDDLE,
                    "workers": workers,
                    "fits_per_hour": 100.0 * speedup,
                }
            )
    return pd.DataFrame(rows)


def shape_frame(target: str = "t") -> pd.DataFrame:
    rows = []
    for outer in ("a", "b"):
        rows.append((target, "outer", outer, outer, 2000))
        for inner in ("c", "d"):
            rows.append((target, "inner", outer, inner, 1000))
    frame = pd.DataFrame(rows, columns=["target", "design", "outer_fold", "fold", "train_rows"])
    frame["train_rows_all"] = frame["train_rows"]
    return frame


def test_fit_counts_small_example():
    counts = budget.fit_counts(3, 2, trials=2, seeds=1, feature_sets=2, learners=1)
    assert counts == {"inner": 12, "outer": 4, "total": 16}


def test_fit_counts_scale_with_seeds_and_learners():
    counts = budget.fit_counts(156, 13, trials=20, seeds=3, feature_sets=6, learners=2)
    assert counts["inner"] == 156 * 20 * 3 * 6 * 2
    assert counts["outer"] == 13 * 3 * 6 * 2
    assert counts["total"] == counts["inner"] + counts["outer"]


def test_log_interpolation_is_exact_for_a_power_law():
    assert budget.interpolate_log([1000, 4000], [1.0, 4.0], 2000) == pytest.approx(2.0)
    assert budget.interpolate_log([1000, 4000], [1.0, 16.0], 2000) == pytest.approx(4.0)
    assert budget.interpolate_log([1000, 4000], [1.0, 4.0], 8000) == pytest.approx(8.0)
    assert budget.interpolate_log([1000], [3.0], 8000) == 3.0


def test_linear_interpolation_and_extrapolation():
    assert budget.interpolate_linear([4.0, 22.0], [1.0, 10.0], 13.0) == pytest.approx(5.5)
    assert budget.interpolate_linear([4.0, 22.0], [1.0, 10.0], 24.0) == pytest.approx(11.0)


def test_fit_time_model_known_answers():
    table = budget.single_fit_table(measurements(power_law))
    model = budget.FitTimeModel(table, 22)
    assert model.seconds(budget.RANDOM_FOREST, budget.MIDDLE, 2000, 13, "median") == (
        pytest.approx(2 * 13 / 22)
    )
    assert model.seconds(budget.RANDOM_FOREST, "costliest", 3000, 22, "median") == (
        pytest.approx(COSTLY_RATIO * 3)
    )


def test_low_and_high_use_the_measured_spread():
    table = budget.single_fit_table(measurements(power_law, SPREAD))
    model = budget.FitTimeModel(table, 22)
    low = model.seconds(budget.RANDOM_FOREST, budget.MIDDLE, 2000, 22, "low")
    high = model.seconds(budget.RANDOM_FOREST, budget.MIDDLE, 2000, 22, "high")
    assert low == pytest.approx(2 * (1 - SPREAD))
    assert high == pytest.approx(2 * (1 + SPREAD))


def test_interpolation_error_is_zero_for_exact_data():
    table = budget.single_fit_table(measurements(power_law))
    errors = budget.interpolation_errors(table, 22)
    assert set(errors["kind"]) == {"leave_one_size_out", "separable_ratio_check"}
    assert errors["relative_error"].abs().max() == pytest.approx(0.0, abs=1e-12)


def test_interpolation_error_reports_a_wrong_middle_point():
    frame = measurements(power_law)
    middle = (frame["config_name"] == budget.MIDDLE) & (frame["n_train"] == 2000)
    frame.loc[middle & (frame["n_features"] == 22), "fit_seconds"] = 4.0
    errors = budget.interpolation_errors(budget.single_fit_table(frame), 22)
    loo = errors[(errors["kind"] == "leave_one_size_out") & (errors["n_features"] == 22)]
    assert loo["relative_error"].iloc[0] == pytest.approx((2.0 - 4.0) / 4.0)


def test_speedups_relative_to_one_worker():
    speedups = budget.throughput_speedups(measurements(constant), budget.RANDOM_FOREST)
    assert speedups == pytest.approx(SPEEDUPS)


def test_choose_workers_by_threads_and_memory():
    by_threads = budget.choose_workers({1: 1.0, 2: 1.9, 4: 3.5, 8: 5.0}, 4, 11, 200.0)
    assert by_threads["workers"] == 4
    assert not by_threads["memory_limited"]
    by_memory = budget.choose_workers({1: 1.0, 2: 1.9, 4: 3.5, 8: 5.0}, 8, 1, 400.0)
    assert by_memory["memory_workers"] == 2
    assert by_memory["workers"] == 2
    assert by_memory["speedup"] == 1.9
    assert by_memory["memory_limited"]


def test_choose_workers_prefers_fewer_workers_on_ties():
    result = budget.choose_workers({1: 1.0, 2: 2.0, 4: 2.0}, 4, 11, 100.0)
    assert result["workers"] == 2


def test_inner_designs_fold_counts():
    rows = [("t", "inner", "a", name, 100 + 10 * i) for i, name in enumerate("cdefg")]
    shape = pd.DataFrame(rows, columns=["target", "design", "outer_fold", "fold", "train_rows"])
    every = budget.inner_fit_sizes(shape, "t", {"kind": "all_inner_folds"})
    assert every == [(100.0, 1), (110.0, 1), (120.0, 1), (130.0, 1), (140.0, 1)]
    pairs = budget.inner_fit_sizes(shape, "t", {"kind": "groups_per_fold", "groups_per_fold": 2})
    assert pairs == [(120.0, math.ceil(5 / 2))]
    half = {"kind": "random_subset", "fraction_of_inner_folds": 0.5}
    assert budget.inner_fit_sizes(shape, "t", half) == [(120.0, math.ceil(5 * 0.5))]


@pytest.mark.parametrize(("inner_per_outer", "expected"), [(12, 6), (10, 5)])
def test_random_half_matches_the_answer_for_turbidity_and_do(inner_per_outer, expected):
    rows = [("t", "inner", "a", f"g{i}", 100) for i in range(inner_per_outer)]
    shape = pd.DataFrame(rows, columns=["target", "design", "outer_fold", "fold", "train_rows"])
    half = {"kind": "random_subset", "fraction_of_inner_folds": 0.5}
    assert budget.inner_fit_sizes(shape, "t", half) == [(100.0, expected)]


def test_leave_one_out_inner_sizes_known_answer():
    labels = pd.Series(["a"] * 2 + ["b"] * 3 + ["c"] * 5)
    sizes = budget.leave_one_out_inner_sizes(labels, "s")
    assert len(sizes) == 3 * 2
    keys = zip(sizes["outer_fold"], sizes["fold"], strict=True)
    found = dict(zip(keys, sizes["train_rows"], strict=True))
    assert found[("s:a", "b")] == 10 - 2 - 3
    assert found[("s:c", "a")] == 10 - 5 - 2
    assert found[("s:b", "c")] == 10 - 3 - 5


def test_outer_folds_must_match_the_groups():
    labels = pd.Series(["a"] * 2 + ["b"] * 3)
    good = pd.DataFrame({"fold": ["a", "b"], "train_rows": [3, 2]})
    budget.assert_outer_matches_groups(good, labels, "s")
    bad = pd.DataFrame({"fold": ["a", "b"], "train_rows": [3, 3]})
    with pytest.raises(budget.FoldShapeError):
        budget.assert_outer_matches_groups(bad, labels, "s")


def test_seed_labels_mark_only_the_registered_count():
    price = budget.load_config()["price"]
    labels = {seeds: budget.seeds_label(seeds, 5, price) for seeds in price["seeds"]}
    assert labels[5] == "registered plan"
    assert {labels[1], labels[3]} == {"not the registered plan"}


def test_registered_seed_count_comes_from_the_validation_config():
    assert budget.registered_seed_count(budget.sp.load_config()) == 5
    assert 5 in budget.load_config()["price"]["seeds"]


def test_alternative_designs_apply_only_to_headline_targets():
    price = budget.load_config()["price"]
    designs = price["inner_designs"]
    assert budget.design_applies(designs["d11_leave_one_group_out"], ["fchl"], price)
    assert not budget.design_applies(designs["alternative_disjoint_pairs"], ["fchl"], price)
    assert budget.design_applies(designs["alternative_disjoint_pairs"], ["turbidity"], price)
    for design in designs.values():
        if design["needs_preregistration_decision"]:
            assert "D11 fixes the current design" in design["label"]
            assert "not adopted" in design["label"]


def test_price_row_known_answer_with_one_second_fits():
    table = budget.single_fit_table(measurements(constant))
    designs = {"d11": {"kind": "all_inner_folds"}}
    seconds = budget.DesignSeconds(budget.FitTimeModel(table, 22), shape_frame(), designs)
    workers = {budget.RANDOM_FOREST: {"workers": 4, "speedup": 2.0, "memory_limited": False}}
    row = budget.price_row(
        seconds, ["t"], [budget.RANDOM_FOREST], budget.MIDDLE, [4, 22], 3, 2, "d11", workers, {}
    )
    assert (row["inner_folds"], row["outer_folds"]) == (4, 2)
    assert row["fits_total"] == 2 * (3 * 4 + 2) * 2
    assert row["cpu_hours_low"] * 3600 == pytest.approx(row["fits_total"])
    assert row["cpu_hours_high"] * 3600 == pytest.approx(row["fits_total"])
    assert row["wall_hours_low"] == pytest.approx(row["cpu_hours_low"] / 2.0)


def test_price_grid_has_one_labelled_row_per_option():
    price = budget.load_config()["price"]
    price = {
        **price,
        "feature_set_options": {"pair": ["R", "Full"], "single": ["Full"]},
        "target_options": {"t_only": ["t"]},
        "learner_options": {"rf_only": [budget.RANDOM_FOREST]},
        "parameter_levels": [budget.MIDDLE, "costliest"],
        "target_labels": {"t": "headline"},
        "alternative_design_targets": ["t"],
    }
    grid = budget.price_grid(measurements(power_law, SPREAD), shape_frame(), price, 22, 5)
    expected = (
        2
        * len(price["inner_designs"])
        * len(price["machines"])
        * len(price["trials"])
        * len(price["seeds"])
    )
    assert len(grid) == expected * len(price["parameter_levels"])
    assert set(grid["option"]) == {"option, not a recommendation"}
    assert (grid["wall_hours_low"] <= grid["wall_hours_high"]).all()
    flagged = grid.groupby("inner_design")["needs_preregistration_decision"].first().to_dict()
    assert flagged == {
        name: design["needs_preregistration_decision"]
        for name, design in price["inner_designs"].items()
    }
    assert set(grid[grid["seeds"] == 5]["seeds_label"]) == {"registered plan"}
    assert set(grid[grid["seeds"] != 5]["seeds_label"]) == {"not the registered plan"}
    pair = grid[grid["feature_option"] == "pair"]
    assert set(pair["feature_counts"]) == {"7 22"}
    assert set(pair["interpolation_flags"]) == {"features_interpolated"}


def test_same_date_refits_known_answer_with_one_second_fits():
    shape = pd.DataFrame(
        {
            "target": ["t", "t", "t"],
            "design": ["outer_same_date", "outer_same_date", "outer"],
            "train_rows": [1500, 1800, 2000],
        }
    )
    price = {
        **budget.load_config()["price"],
        "feature_set_options": {"pair": ["R", "Full"]},
        "learner_options": {"rf_only": [budget.RANDOM_FOREST]},
        "parameter_levels": [budget.MIDDLE],
        "target_options": {"t_only": ["t"]},
        "same_date_refits": {
            "label": "proposal for models.yaml",
            "reuses_headline_hyperparameters": True,
            "target_option": "t_only",
        },
    }
    refits = budget.price_same_date(measurements(constant), shape, price, 22, 5)
    assert set(refits["label"]) == {"proposal for models.yaml"}
    assert not refits["bayesian_optimization"].any()
    row = refits[(refits["seeds"] == 5) & (refits["machine"] == "laptop")].iloc[0]
    assert row["outer_folds"] == 2
    assert row["fits_total"] == 2 * 5 * 2 * 1
    assert row["cpu_hours_low"] * 3600 == pytest.approx(row["fits_total"])
    assert row["seeds_label"] == "registered plan"


def test_floors_are_listed_without_a_time():
    floors = budget.floors_table(shape_frame(), {"floors": ["training_mean", "harmonic"]})
    assert list(floors["fits_per_seed"]) == [2, 2]
    assert set(floors["seconds"]) == {"not measured"}
