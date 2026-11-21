import numpy as np
import pandas as pd
import pytest

from rivwq.validation import inference, label, metrics, scoring
from tests import support_scoring as support

SIX_GROUPS = {f"g{number}": 40 for number in range(6)}


def group_value(table: pd.DataFrame, column: str) -> np.ndarray:
    return table.sort_values(scoring.GROUP)[column].to_numpy()


def test_row_error_averages_squared_errors_not_predictions():
    rows = support.synthetic_rows({"g0": 2})
    observed = rows[scoring.OBSERVED]
    by_seed = support.by_seed(
        rows, [[1.0, -2.0], [-1.0, 2.0], [1.0, -2.0], [-1.0, 2.0], [1.0, -2.0]]
    )
    errors = scoring.squared_errors(observed, by_seed)
    assert errors.tolist() == [1.0, 4.0]
    averaged_prediction = by_seed.mean(axis=1)
    assert ((averaged_prediction - observed) ** 2).tolist() != errors.tolist()


def test_equivalent_column_reproduces_the_squared_error_exactly():
    rows = support.synthetic_rows({"g0": 3}, observed=[1.0, 2.0, 3.0])
    squared = pd.Series([0.25, 4.0, 0.0])
    equivalent = scoring.equiv_pred_for_squared_error(rows[scoring.OBSERVED], squared)
    assert np.allclose((equivalent - rows[scoring.OBSERVED]) ** 2, squared)


def per_seed_frames(data, learner, names):
    return [
        scoring.seed_frame(data, learner, names, seed) for seed in scoring.seeds(support.settings())
    ]


def test_group_mse_equals_the_mean_of_per_seed_group_mses():
    data = support.random_data(support.DO, {"a": 35, "b": 31, "c": 12})
    settings, amendments = support.settings(), support.amendments()
    frame = scoring.squared_error_frame(data, support.RF, settings)
    scores = metrics.group_scores(frame, "Full", "R", settings, amendments)
    per_seed = [
        metrics.group_scores(seed_frame, "Full", "R", settings, amendments)
        for seed_frame in per_seed_frames(data, support.RF, ["Full", "R"])
    ]
    for column in ["mse_model", "mse_reference"]:
        expected = np.mean([group_value(table, column) for table in per_seed], axis=0)
        assert np.allclose(group_value(scores, column), expected)


def test_block_sse_equals_the_mean_of_per_seed_block_sses():
    data = support.random_data(support.TURBIDITY, {"a": 70, "b": 64})
    settings, amendments = support.settings(), support.amendments()
    months = inference.block_month_lists(settings, amendments, sensitivity=False)
    frame = scoring.squared_error_frame(data, support.HGB, settings)
    blocks = inference.block_table(frame, "Full", "R", months)
    per_seed = [
        inference.block_table(seed_frame, "Full", "R", months)
        for seed_frame in per_seed_frames(data, support.HGB, ["Full", "R"])
    ]
    for column in ["sse_model", "sse_reference"]:
        expected = np.mean([table[column].to_numpy() for table in per_seed], axis=0)
        assert np.allclose(blocks[column].to_numpy(), expected)
    assert (blocks["rows"].to_numpy() == per_seed[0]["rows"].to_numpy()).all()


def test_opposite_sign_seeds_separate_the_rule_from_averaged_predictions():
    rows = support.synthetic_rows({"g0": 40})
    size = len(rows)
    plus, minus = support.alternating(size, 1.0), -support.alternating(size, 1.0)
    errors = support.same_for_both_learners("Full", [plus, minus, plus, minus, plus])
    data = support.target_data(rows, errors)
    settings, amendments = support.settings(), support.amendments()
    frame = scoring.squared_error_frame(data, support.RF, settings)
    scores = metrics.group_scores(frame, "Full", "R", settings, amendments)
    assert scores["mse_model"].iloc[0] == pytest.approx(1.0)
    averaged = data.models[(support.RF, "Full")].mean(axis=1)
    assert metrics.mse(rows[scoring.OBSERVED], averaged) == pytest.approx(0.04)


def constant_errors(size: int, full: float, r: float = 1.0) -> dict:
    seeds = len(scoring.seeds(support.settings()))
    errors = support.same_for_both_learners("Full", [support.alternating(size, full)] * seeds)
    errors.update(support.same_for_both_learners("R", [support.alternating(size, r)] * seeds))
    return errors


def labelled(full: float, groups: dict = SIX_GROUPS) -> dict:
    rows = support.synthetic_rows(groups)
    data = support.target_data(rows, constant_errors(len(rows), full))
    return scoring.score_target(
        data, support.settings(), support.amendments(), support.gate_settings()
    )


def test_full_clearly_better_than_r_gives_clear_gain():
    tables = labelled(full=0.5)
    labels = tables[scoring.LABELS].iloc[0]
    assert labels["label"] == label.CLEAR_GAIN
    assert labels["robustness_label"] == label.CLEAR_GAIN
    assert pd.isna(labels["learner_dependent_flag"])
    primary = tables[scoring.COMPARISONS]
    row = primary[(primary["learner"] == support.RF) & (primary["comparison"] == "Full_vs_R")]
    assert row["mean_delta"].iloc[0] == pytest.approx(np.log(0.25))
    assert row["gain"].iloc[0] == pytest.approx(0.75)
    assert row["wins"].iloc[0] == 6
    assert row["sign_flip_p_value"].iloc[0] == pytest.approx(2 / 64)


def test_full_worse_than_r_gives_no_gain():
    tables = labelled(full=1.1)
    labels = tables[scoring.LABELS].iloc[0]
    assert labels["label"] == label.NO_GAIN
    assert labels["evidence_full_worse"]
    assert labels["evidence_mean_delta"] == pytest.approx(np.log(1.21))


def test_learner_dependent_flag_when_the_second_learner_differs():
    rows = support.synthetic_rows(SIX_GROUPS)
    size, seeds = len(rows), len(scoring.seeds(support.settings()))
    errors = {
        (support.RF, "Full"): [support.alternating(size, 0.5)] * seeds,
        (support.HGB, "Full"): [support.alternating(size, 1.1)] * seeds,
    }
    data = support.target_data(rows, errors)
    labels = scoring.score_target(
        data, support.settings(), support.amendments(), support.gate_settings()
    )[scoring.LABELS].iloc[0]
    assert labels["label"] == label.CLEAR_GAIN
    assert labels["robustness_label"] == label.NO_GAIN
    assert (
        labels["learner_dependent_flag"]
        == support.settings()["label"]["label_if_robustness_differs"]
    )


def test_floors_are_scored_against_r_and_s_of_each_learner():
    rows = support.synthetic_rows({"g0": 30, "g1": 30})
    size, seeds = len(rows), len(scoring.seeds(support.settings()))
    errors = support.same_for_both_learners("S", [support.alternating(size, 1.5)] * seeds)
    floors = {"training_mean": support.alternating(size, 2.0)}
    data = support.target_data(rows, errors, floors)
    tables = scoring.score_target(
        data, support.settings(), support.amendments(), support.gate_settings()
    )
    folds = tables[scoring.FOLD_SCORES]
    mean_floor = folds[folds["model"] == "training_mean"]
    versus_r = mean_floor[mean_floor["reference"] == "R"]
    versus_s = mean_floor[mean_floor["reference"] == "S"]
    assert set(mean_floor["learner"]) == {support.RF, support.HGB}
    assert np.allclose(versus_r["mse_model"], 4.0)
    assert np.allclose(versus_r["skill"], -3.0)
    assert np.allclose(versus_s["skill"], 1.0 - 4.0 / 2.25)
    summary = tables[scoring.SKILL_SUMMARY]
    macro = summary[(summary["model"] == "training_mean") & (summary["reference"] == "R")]
    assert np.allclose(macro["macro_skill"], -3.0)


def turbidity_example() -> scoring.TargetPredictions:
    rows = support.synthetic_rows({"g0": 2}, support.TURBIDITY, observed=[1.0, 2.0])
    hit = np.log10([10.0, 100.0]) - rows[scoring.OBSERVED].to_numpy()
    miss = np.log10([20.0, 50.0]) - rows[scoring.OBSERVED].to_numpy()
    errors = support.same_for_both_learners("Full", [hit, miss, hit, miss, hit])
    floors = {name: np.zeros(2) for name in scoring.floor_names(support.settings())}
    return support.target_data(rows, errors, floors)


def test_turbidity_raw_scale_back_transforms_each_seed_then_averages_per_row():
    data = turbidity_example()
    table = scoring.raw_scale_table(data, support.settings(), support.amendments())
    row = table[(table["learner"] == support.RF) & (table["model"] == "Full")].iloc[0]
    assert row["rmse"] == pytest.approx(np.sqrt(520.0))
    assert row["mae"] == pytest.approx(12.0)
    assert row["bias"] == pytest.approx(-8.0)
    assert row["nse"] == pytest.approx(1.0 - 1040.0 / 4050.0)
    assert row["seeds_combined"] == 5
    assert row["back_transform"] == "ten_to_the_power_of_prediction"
    assert not row["correction_applied"]
    averaged_log = data.models[(support.RF, "Full")].mean(axis=1)
    error = 10.0**averaged_log - np.array([10.0, 100.0])
    assert np.sqrt(np.mean(error**2)) != pytest.approx(row["rmse"])


def test_turbidity_raw_scale_floor_is_one_fit():
    table = scoring.raw_scale_table(turbidity_example(), support.settings(), support.amendments())
    floor = table[table["model"] == "training_mean"].iloc[0]
    assert floor["learner"] == scoring.NO_LEARNER
    assert floor["seeds_combined"] == 1
    assert floor["rmse"] == pytest.approx(0.0)
    assert floor["nse"] == pytest.approx(1.0)


def test_combined_rmse_is_the_root_of_the_mean_squared_rmse():
    labels = {"back_transform": "ten_to_the_power_of_prediction"}
    per_seed = [
        {"rmse": 3.0, "mae": 1.0, "bias": -1.0, "nse": 0.5, **labels},
        {"rmse": 4.0, "mae": 3.0, "bias": 2.0, "nse": 0.1, **labels},
    ]
    combined = scoring.combine_seed_raw_metrics(per_seed)
    assert combined["rmse"] == pytest.approx(np.sqrt(12.5))
    assert combined["mae"] == pytest.approx(2.0)
    assert combined["bias"] == pytest.approx(0.5)
    assert combined["nse"] == pytest.approx(0.3)


def test_seed_spread_has_each_seed_and_the_extremes():
    rows = support.synthetic_rows(SIX_GROUPS)
    size = len(rows)
    magnitudes = [0.5, 0.6, 0.7, 0.8, 0.9]
    errors = support.same_for_both_learners(
        "Full", [support.alternating(size, value) for value in magnitudes]
    )
    data = support.target_data(rows, errors)
    spread = scoring.seed_spread_table(data, support.settings(), support.amendments())
    forest = spread[spread["learner"] == support.RF].set_index("seed")
    squares = np.square(magnitudes)
    assert np.allclose(forest.loc[[0, 1, 2, 3, 4], "macro_skill"], 1.0 - squares)
    assert np.allclose(forest.loc[[0, 1, 2, 3, 4], "mean_delta"], np.log(squares))
    assert forest.loc[scoring.MIN_OVER_SEEDS, "macro_skill"] == pytest.approx(0.19)
    assert forest.loc[scoring.MAX_OVER_SEEDS, "macro_skill"] == pytest.approx(0.75)
    assert forest.loc[scoring.MIN_OVER_SEEDS, "mean_delta"] == pytest.approx(np.log(0.25))
    assert forest.loc[scoring.MAX_OVER_SEEDS, "mean_delta"] == pytest.approx(np.log(0.81))
    assert "interval_lower" not in spread.columns


def test_n_eff_residual_version_is_the_mean_of_per_seed_group_values():
    data = support.random_data(support.DO, {"a": 40, "b": 36}, seed=3)
    settings, gate = support.settings(), support.gate_settings()
    table = scoring.n_eff_table(data, settings, gate)
    raw_version, residual_version = inference.N_EFF_VERSIONS
    for learner in scoring.learners(settings):
        values = [
            inference.n_eff_versions(frame, scoring.OBSERVED_RAW, settings, gate)[residual_version]
            for frame in per_seed_frames(data, learner, ["R"])
        ]
        expected = np.mean([group_value(entry["groups"], "n_eff") for entry in values], axis=0)
        rows = table[(table["learner"] == learner) & (table["version"] == residual_version)]
        assert np.allclose(group_value(rows, "n_eff"), expected)
        assert (rows["seeds_averaged"] == 5).all()
    raw = table[table["version"] == raw_version]
    assert set(raw["learner"]) == {scoring.NO_LEARNER}
    expected_raw = inference.n_eff_versions(
        per_seed_frames(data, support.RF, ["R"])[0], scoring.OBSERVED_RAW, settings, gate
    )[raw_version]["groups"]
    assert np.allclose(group_value(raw, "n_eff"), group_value(expected_raw, "n_eff"))


def test_small_groups_are_shown_flagged_and_left_out_of_the_macro_average():
    tables = labelled(full=0.5, groups={**SIX_GROUPS, "small": 12})
    folds = tables[scoring.FOLD_SCORES]
    small = folds[folds[scoring.GROUP] == "small"]
    assert not small["included"].any()
    assert small["flag_below_min_rows"].all()
    labels = tables[scoring.LABELS].iloc[0]
    assert labels["groups_excluded_from_inference"] == "small"


def test_raw_scale_table_only_for_turbidity():
    settings = support.settings()
    do_tables = scoring.score_target(
        support.random_data(support.DO, {"a": 40, "b": 40}),
        settings,
        support.amendments(),
        support.gate_settings(),
    )
    assert scoring.RAW_SCALE_TURBIDITY not in do_tables
    assert set(do_tables) == set(scoring.TABLES) - {scoring.RAW_SCALE_TURBIDITY}
