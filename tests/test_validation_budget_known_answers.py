import json
import math

import numpy as np
import pytest

from rivwq.validation import budget
from tests.support_budget import FIT_SECONDS, FakeExecutor, quick_config, quick_plan

SYNTHETIC = {"seed": 7, "model_seed": 0, "signal_features": 3, "noise_sd": 0.5, "predict_rows": 5}


def test_synthetic_data_is_deterministic_for_a_fixed_seed():
    first = budget.synthetic_data(40, 6, 5, SYNTHETIC)
    second = budget.synthetic_data(40, 6, 5, SYNTHETIC)
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left, right)


def test_synthetic_data_changes_with_the_seed():
    first = budget.synthetic_data(40, 6, 5, SYNTHETIC)
    second = budget.synthetic_data(40, 6, 5, {**SYNTHETIC, "seed": 8})
    assert not np.array_equal(first[0], second[0])


def test_synthetic_data_shapes():
    x_train, y_train, x_predict = budget.synthetic_data(40, 6, 5, SYNTHETIC)
    assert x_train.shape == (40, 6)
    assert y_train.shape == (40,)
    assert x_predict.shape == (5, 6)


def test_synthetic_target_is_the_sine_sum_without_noise():
    x_train, y_train, _ = budget.synthetic_data(30, 5, 0, {**SYNTHETIC, "noise_sd": 0.0})
    np.testing.assert_allclose(y_train, np.sin(x_train[:, :3]).sum(axis=1))


def test_parameter_configs_are_one_at_a_time_plus_corners():
    config = quick_config()
    levels = budget.learner_levels(config, budget.RANDOM_FOREST, "full")
    configs = budget.parameter_configs(config, budget.RANDOM_FOREST, "full")
    corners = config["learners"][budget.RANDOM_FOREST]["corners"]
    assert len(configs) == 2 * len(levels) + len(corners)
    middle = budget.middle_params(levels)
    for name in levels:
        low = configs[f"{name}_low"]
        assert low[name] == levels[name][0]
        assert {k: v for k, v in low.items() if k != name} == {
            k: v for k, v in middle.items() if k != name
        }
        assert configs[f"{name}_high"][name] == levels[name][2]
    assert configs["costliest"]["n_estimators"] == levels["n_estimators"][2]
    assert configs["cheapest"]["min_samples_leaf"] == levels["min_samples_leaf"][2]


def test_quick_overrides_replace_only_the_named_levels():
    config = quick_config()
    full = budget.learner_levels(config, budget.RANDOM_FOREST, "full")
    quick = budget.learner_levels(config, budget.RANDOM_FOREST, "quick")
    assert quick["n_estimators"] != full["n_estimators"]
    assert quick["max_features"] == full["max_features"]


def test_plan_counts_match_the_config():
    config = quick_config()
    run = config["runs"]["full"]
    plan = budget.build_plan(config, "full")
    sections = {}
    for item in plan:
        sections[item.section] = sections.get(item.section, 0) + 1
    repeats = sum(budget.repeats_for(size, run) for size in run["sizes"])
    assert sections[budget.SIZE_FEATURES] == 2 * repeats * len(run["feature_counts"])
    configs = sum(
        len(budget.parameter_configs(config, learner, "full")) for learner in config["learners"]
    )
    parameter_repeats = sum(budget.repeats_for(size, run) for size in run["parameter_sizes"])
    assert sections[budget.PARAMETERS] == configs * parameter_repeats
    assert sections[budget.THROUGHPUT] == 2 * len(run["throughput_workers"])
    assert sections[budget.RF_N_JOBS] == len(run["rf_n_jobs"])
    assert len({item.measurement_id for item in plan}) == len(plan)


def test_full_plan_covers_the_required_levels():
    config = quick_config()
    run = config["runs"]["full"]
    assert len(run["sizes"]) >= 4
    assert run["repeats_small"] >= 3
    assert run["feature_counts"] == [4, 6, 7, 15, 19, 22]
    assert run["throughput_workers"] == [1, 2, 4, 8, 12, 16, 24]
    assert run["rf_n_jobs"] == [4, 8, 24]


def test_estimate_is_hand_checkable():
    estimate = {
        "random_forest_seconds_per_tree": 1.0,
        "random_forest_seconds_per_tree_unit": 2.0,
        "hist_gradient_boosting_seconds_per_iteration": 3.0,
        "hist_gradient_boosting_seconds_per_iteration_unit": 4.0,
    }
    forest = {"n_estimators": 10, "max_features": 0.5}
    rows = 1024
    work = rows * math.log2(rows) * 2 * 1.0e-6
    assert budget.single_fit_estimate(
        budget.RANDOM_FOREST, forest, rows, 4, estimate
    ) == pytest.approx(10 * (1.0 + 2.0 * work))
    boosting = {"max_iter": 5}
    assert budget.single_fit_estimate(
        budget.HIST_GRADIENT_BOOSTING, boosting, 1000, 10, estimate
    ) == pytest.approx(5 * (3.0 + 4.0 * 0.01))


def test_resume_skips_finished_rows(tmp_path):
    config = quick_config()
    plan = quick_plan(config)
    out_dir = tmp_path / "out"
    first = budget.run_benchmark(
        plan, config, "quick", out_dir, FakeExecutor(interrupt_at=5), show_progress=False
    )
    assert first["status"] == "interrupted"
    assert first["measured"] == [item.measurement_id for item in plan[:5]]
    progress = json.loads((out_dir / budget.PROGRESS_FILE).read_text())
    assert progress["status"] == "interrupted"
    assert progress["done"] == 5
    executor = FakeExecutor()
    second = budget.run_benchmark(plan, config, "quick", out_dir, executor, show_progress=False)
    assert second["status"] == "finished"
    assert second["skipped"] == sorted(item.measurement_id for item in plan[:5])
    assert second["measured"] == [item.measurement_id for item in plan[5:]]
    assert len(executor.tasks) == len(plan) - 5
    rows = budget.read_measurements(out_dir / budget.MEASUREMENTS_FILE)
    assert list(rows["measurement_id"]) == [item.measurement_id for item in plan]
    provenance = json.loads((out_dir / budget.PROVENANCE_FILE).read_text())
    assert [session["status"] for session in provenance["sessions"]] == [
        "interrupted",
        "finished",
    ]


def test_finished_run_measures_nothing_again(tmp_path):
    config = quick_config()
    plan = quick_plan(config)
    out_dir = tmp_path / "out"
    budget.run_benchmark(plan, config, "quick", out_dir, FakeExecutor(), show_progress=False)
    executor = FakeExecutor()
    again = budget.run_benchmark(plan, config, "quick", out_dir, executor, show_progress=False)
    assert again["measured"] == []
    assert executor.tasks == []


def test_partial_last_row_is_dropped_before_resume(tmp_path):
    config = quick_config()
    plan = quick_plan(config)
    out_dir = tmp_path / "out"
    budget.run_benchmark(
        plan, config, "quick", out_dir, FakeExecutor(interrupt_at=3), show_progress=False
    )
    csv_path = out_dir / budget.MEASUREMENTS_FILE
    with open(csv_path, "a", encoding="utf-8") as handle:
        handle.write(plan[3].measurement_id + ",size_feat")
    budget.run_benchmark(plan, config, "quick", out_dir, FakeExecutor(), show_progress=False)
    rows = budget.read_measurements(csv_path)
    assert list(rows["measurement_id"]) == [item.measurement_id for item in plan]


def test_measurement_row_counts_all_fits():
    item = budget.Measurement(
        budget.THROUGHPUT, budget.RANDOM_FOREST, budget.MIDDLE, {}, 10, 4, workers=3, fits=2
    )
    row = budget.measurement_row(item, {"fit_seconds_median": FIT_SECONDS, "unknown": 1})
    assert row["fits"] == 6
    assert row["fit_seconds_median"] == FIT_SECONDS
    assert "unknown" not in row
    assert list(row) == budget.MEASUREMENT_COLUMNS


def test_throughput_summary_known_answer():
    results = [
        {
            "started": 0.0,
            "ended": 10.0,
            "fit_times": [4.0, 6.0],
            "baseline_rss_mb": 100.0,
            "peak_rss_mb": 300.0,
            "peak_reset": True,
        },
        {
            "started": 1.0,
            "ended": 11.0,
            "fit_times": [5.0, 5.0],
            "baseline_rss_mb": 90.0,
            "peak_rss_mb": 200.0,
            "peak_reset": True,
        },
    ]
    monitor = {"memory_limit_gib": 1, "memory_flag_fraction": 0.5, "swap_increase_flag_mb": 0}
    memory = {"available_min": 800.0, "swap_increase": 0.0}
    summary = budget.summarize_throughput(results, memory, monitor)
    assert summary["wall_seconds"] == 11.0
    assert summary["fits_per_hour"] == pytest.approx(4 / 11 * 3600)
    assert summary["fit_seconds_median"] == 5.0
    assert summary["peak_rss_mb_max_worker"] == 300.0
    assert summary["peak_rss_mb_sum_workers"] == 500.0
    assert summary["memory_flag"] == ""


@pytest.mark.parametrize(
    ("total_peak", "swap", "expected"),
    [
        (100.0, 0.0, ""),
        (600.0, 0.0, "near_limit"),
        (100.0, 5.0, "swap"),
        (600.0, 5.0, "near_limit+swap"),
    ],
)
def test_memory_flag_known_answers(total_peak, swap, expected):
    monitor = {"memory_limit_gib": 1, "memory_flag_fraction": 0.5, "swap_increase_flag_mb": 0}
    summary = {"peak_rss_mb_sum_workers": total_peak, "swap_used_increase_mb": swap}
    assert budget.memory_flag(summary, monitor) == expected


def test_single_measurement_fits_a_tiny_synthetic_model():
    config = quick_config()
    item = next(i for i in quick_plan(config) if i.learner == budget.HIST_GRADIENT_BOOSTING)
    result = budget.measure_single(budget.task_for(item, config))
    assert result["fit_seconds"] > 0
    assert result["n_predict"] == config["synthetic"]["predict_rows"]
