import math

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import inference
from rivwq.validation import ladder_consistency as lcs
from rivwq.validation import ladder_conventional as lcv
from rivwq.validation import ladder_scoring as ls
from tests import support_ladder_scoring as sls
from tests import support_scoring

RF, HGB = "random_forest", "hist_gradient_boosting"
DO, TURBIDITY = "dissolved_oxygen", "turbidity"
GROUPS = {"a": 30, "b": 30, "small": 20}
RANDOM_FULL = [0.3, 0.4, 0.5, 0.4, 0.4]
FULL = {"headline": 0.8, "rung": 0.6, "leave_year_out": 0.5}
RUNG_FULL_BY_GROUP = {"a": 0.6, "b": 0.8, "small": 1.0}


def magnitude(scheme, split_seed, learner, name, group):
    if group == "small":
        return 5.0
    if name == "S":
        return 2.0
    if name != "Full":
        return 1.0
    if scheme == "random_5_fold":
        return RANDOM_FULL[split_seed]
    return FULL[scheme]


def tables(target=DO, size=magnitude):
    data = sls.tiny_target(sls.tiny_rows(GROUPS, target), size)
    found, counts = ls.score_targets(
        [data],
        sls.config(),
        support_scoring.settings(),
        support_scoring.amendments(),
        support_scoring.gate_settings(),
    )
    return found, counts


@pytest.fixture(scope="module")
def scored():
    return tables()


def summary_value(found, scheme, split_seed, model, reference, column, learner=RF):
    table = found[ls.SKILL_SUMMARY]
    seeds = table["split_seed"]
    chosen = seeds.isna() if split_seed is None else seeds == split_seed
    row = table[
        chosen
        & (table["scheme"] == scheme)
        & (table["learner"] == learner)
        & (table["model"] == model)
        & (table["reference"] == reference)
    ]
    assert len(row) == 1
    return float(row[column].iloc[0])


def inflation_value(found, decomposition, component, statistic, model, summary):
    table = found[ls.INFLATION]
    row = table[
        (table["learner"] == RF)
        & (table["decomposition"] == decomposition)
        & (table["component"] == component)
        & (table["statistic"] == statistic)
        & (table["model"] == model)
        & (table[ls.SPLIT_SEED_SUMMARY] == summary)
    ]
    assert len(row) == 1
    return row.iloc[0]


def test_skill_is_per_cv_group_macro_over_included_groups_without_the_small_group(scored):
    found, _ = scored
    assert summary_value(found, "headline", None, "Full", "R", "macro_skill") == pytest.approx(
        1 - 0.8**2
    )
    assert summary_value(found, "rung", None, "Full", "R", "macro_skill") == pytest.approx(
        1 - 0.6**2
    )
    assert summary_value(found, "headline", None, "R", "S", "macro_skill") == pytest.approx(
        1 - 1 / 4
    )
    groups = found[ls.GROUP_SCORES]
    small = groups[groups[ls.GROUP] == "small"]
    assert not small["included"].any() and small["flag_below_min_rows"].all()


def test_each_split_seed_is_scored_alone_with_mean_min_and_max(scored):
    found, _ = scored
    skills = [1 - value**2 for value in RANDOM_FULL]
    for seed, skill in enumerate(skills):
        assert summary_value(found, "random_5_fold", seed, "Full", "R", "macro_skill") == (
            pytest.approx(skill)
        )
    spread = found[ls.SPLIT_SEED_SPREAD]
    chosen = spread[
        (spread["learner"] == RF)
        & (spread["model"] == "Full")
        & (spread["reference"] == "R")
        & (spread["statistic"] == "macro_skill")
    ].set_index(ls.SPLIT_SEED_SUMMARY)["value"]
    assert chosen["mean"] == pytest.approx(np.mean(skills))
    assert chosen["min"] == pytest.approx(min(skills))
    assert chosen["max"] == pytest.approx(max(skills))


def test_gain_is_one_minus_exp_of_the_mean_delta(scored):
    found, _ = scored
    delta = summary_value(found, "headline", None, "Full", "R", "mean_delta")
    assert delta == pytest.approx(math.log(0.64))
    assert summary_value(found, "headline", None, "Full", "R", "gain") == pytest.approx(0.36)


def test_tuning_inflation_is_rung_minus_headline_positive_when_the_rung_looks_better(scored):
    found, _ = scored
    skill = inflation_value(
        found, "leave_year_out", "tuning", "skill_inflation", "Full", "single_split"
    )
    assert skill["value"] == pytest.approx(0.64 - 0.36)
    gain = inflation_value(
        found, "leave_year_out", "tuning", "gain_inflation", "Full", "single_split"
    )
    assert gain["value"] == pytest.approx(0.64 - 0.36)
    delta = inflation_value(
        found, "leave_year_out", "tuning", "mean_delta_inflation", "Full", "single_split"
    )
    assert delta["value"] == pytest.approx(math.log(0.64) - math.log(0.36))
    ratio = inflation_value(
        found, "leave_year_out", "tuning", "same_set_log_mse_ratio", "Full", "single_split"
    )
    assert ratio["value"] == pytest.approx(math.log(0.64) - math.log(0.36))
    assert ratio["role"] == "supplement"
    unchanged = inflation_value(
        found, "leave_year_out", "tuning", "same_set_log_mse_ratio", "R", "single_split"
    )
    assert unchanged["value"] == pytest.approx(0.0)


def test_split_and_total_inflation_over_split_seeds_with_mean_min_and_max(scored):
    found, _ = scored
    skills = np.array([1 - value**2 for value in RANDOM_FULL])
    for name, function in (("mean", np.mean), ("min", np.min), ("max", np.max)):
        split = inflation_value(found, "random_5_fold", "split", "skill_inflation", "Full", name)
        total = inflation_value(found, "random_5_fold", "total", "skill_inflation", "Full", name)
        assert split["value"] == pytest.approx(function(skills - 0.64))
        assert total["value"] == pytest.approx(function(skills - 0.36))
    seed_two = inflation_value(
        found, "random_5_fold", "split", "skill_inflation", "Full", "split_seed_2"
    )
    assert seed_two["value"] == pytest.approx(0.75 - 0.64)


def test_tuning_plus_split_equals_total_on_skill_and_mean_delta_scales(scored):
    found, _ = scored
    table = found[ls.INFLATION]
    totals = table[table["component"] == "total"]
    assert totals["additivity_residual"].abs().max() < 1e-12
    claimed = totals.groupby("statistic")["additivity_claimed"].first()
    assert claimed["skill_inflation"] and claimed["mean_delta_inflation"]
    assert not claimed["gain_inflation"]


def test_decomposition_uses_the_intersection_of_included_groups_and_reports_counts(scored):
    found, counts = scored
    table = found[ls.INFLATION]
    assert set(table["groups_intersection"]) == {2}
    assert set(table["included_groups"]) == {"a;b"}
    entry = next(item for item in counts if item["decomposition"] == "random_5_fold")
    assert entry["groups_intersection"] == 2
    assert entry["groups_included_headline"] == 2
    lines = ls.count_lines(counts)
    assert any("intersection 2" in line for line in lines)


def test_intersection_drops_a_group_excluded_in_one_scheme_only():
    groups = pd.Index(["a", "b", "c"])
    skill = pd.DataFrame({None: [0.1, 0.2, 0.9]}, index=groups)

    def values(included):
        frame = pd.DataFrame({None: [0.0, 0.0, 0.0]}, index=groups)
        return ls.GroupValues(
            {"Full": skill}, {name: frame for name in ls.all_sets(sls.config())}, frame, included
        )

    config = sls.fresh_config()
    config["inflation"]["decompositions"] = {
        "leave_year_out": config["inflation"]["decompositions"]["leave_year_out"]
    }
    found = {
        "headline": values({"a", "b", "c"}),
        "rung": values({"a", "b"}),
        "leave_year_out": values({"a", "b", "c"}),
    }
    data = ls.LadderTarget(DO, pd.DataFrame(), {})
    rows, counts = ls.decomposition_rows(
        data, RF, "leave_year_out", found, config, support_scoring.settings()
    )
    assert counts["groups_intersection"] == 2
    assert counts["groups_included_rung"] == 2
    assert counts["groups_included_headline"] == 3
    assert {row["included_groups"] for row in rows} == {"a;b"}


def test_linear_bootstrap_uses_the_registered_group_bootstrap_draws():
    values = np.array([0.1, 0.5, -0.2, 0.3])
    settings = support_scoring.settings()
    draws = ls.bootstrap_draws(len(values), settings)
    assert np.array_equal(
        values[draws].mean(axis=1), inference.group_bootstrap_replicates(values, settings)
    )
    assert draws.shape == (settings["bootstrap"]["resamples"], len(values))


def test_constant_group_values_give_a_degenerate_interval_labelled_descriptive(scored):
    found, _ = scored
    row = inflation_value(
        found, "random_5_fold", "tuning", "skill_inflation", "Full", "single_split"
    )
    assert row["interval_lower"] == pytest.approx(0.28)
    assert row["interval_upper"] == pytest.approx(0.28)
    assert set(found[ls.INFLATION]["status"]) == {"descriptive, not a test"}
    assert "label" not in " ".join(found[ls.INFLATION].columns)


def test_gain_inflation_bootstrap_averages_the_gain_difference_over_split_seeds():
    groups = ["a", "b"]
    leaky = pd.DataFrame({0: [-1.0, -0.5], 1: [-0.6, -0.2]}, index=groups)
    less = pd.DataFrame({None: [-0.3, -0.1]}, index=groups)
    result = ls.gain_result(leaky, less, groups, support_scoring.settings())
    expected = [
        (1 - math.exp(-0.75)) - (1 - math.exp(-0.2)),
        (1 - math.exp(-0.4)) - (1 - math.exp(-0.2)),
    ]
    assert result.per_seed == pytest.approx(expected)
    assert len(result.replicates) == support_scoring.settings()["bootstrap"]["resamples"]


def test_year_supplement_is_macro_over_held_out_years_for_leave_year_out_only(scored):
    found, _ = scored
    table = found[ls.YEAR_SUPPLEMENT]
    assert set(table["scheme"]) == {"leave_year_out"}
    years = table[
        (table["learner"] == RF) & (table["model"] == "Full") & (table["reference"] == "R")
    ]
    per_year = years[years["level"] == "year"]
    assert set(per_year[ls.YEAR]) == {"2019", "2020"}
    macro = years[years["level"] == ls.MACRO_LEVEL]
    assert float(macro["skill"].iloc[0]) == pytest.approx(per_year["skill"].mean())


def test_per_row_rule_averages_squared_errors_not_predictions():
    rows = sls.tiny_rows({"a": 30, "b": 30}, DO)
    data = sls.tiny_target(rows, lambda *args: 1.0)
    scheme = data.schemes[("headline", None)]
    opposite = pd.DataFrame(
        {seed: rows[ls.OBSERVED] + (1.0 if seed % 2 == 0 else -1.0) for seed in range(5)}
    )
    scheme.models[(RF, "Full")] = opposite
    frame = ls.error_frame(data, ("headline", None), RF, sls.config())
    assert ((frame["Full"] - frame[ls.OBSERVED]) ** 2).to_numpy() == pytest.approx(np.ones(60))


def test_n_eff_is_version_one_from_raw_values_only(scored):
    found, _ = scored
    assert set(found[ls.N_EFF]["version"]) == {inference.N_EFF_VERSIONS[0]}
    assert "n_eff" in found[ls.GROUP_SCORES].columns


def test_conventional_metrics_by_hand_with_population_variance():
    observed = pd.Series([1.0, 2.0, 3.0, 4.0])
    predicted = pd.DataFrame(
        {seed: observed + np.array([1.0, -1.0, 2.0, 0.0]) for seed in range(5)}
    )
    errors = lcv.per_row_errors(observed, predicted)
    result = lcv.summary_metrics(errors, ddof=0)
    assert result["rmse"] == pytest.approx(math.sqrt(1.5))
    assert result["mae"] == pytest.approx(1.0)
    assert result["variance_observed"] == pytest.approx(1.25)
    assert result["r_squared"] == pytest.approx(1 - 1.5 / 1.25)


def test_conventional_mae_and_rmse_use_per_row_seed_means_not_averaged_predictions():
    observed = pd.Series([0.0, 0.0])
    predicted = pd.DataFrame(
        {seed: observed + (1.0 if seed % 2 == 0 else -1.0) for seed in range(5)}
    )
    result = lcv.summary_metrics(lcv.per_row_errors(observed, predicted), ddof=0)
    assert result["rmse"] == pytest.approx(1.0)
    assert result["mae"] == pytest.approx(1.0)


def test_conventional_turbidity_raw_scale_back_transforms_each_seed():
    rows = sls.tiny_rows({"a": 2}, TURBIDITY, observed=[0.0, 1.0])
    data = ls.LadderTarget(TURBIDITY, rows, {})
    by_seed = pd.DataFrame({seed: [math.log10(2.0), 1.0] for seed in range(5)})
    observed, predicted = lcv.observed_and_predicted(
        data, by_seed, "raw", support_scoring.settings()
    )
    result = lcv.summary_metrics(lcv.per_row_errors(observed, predicted), ddof=0)
    assert result["rmse"] == pytest.approx(math.sqrt(0.5))
    assert result["mae"] == pytest.approx(0.5)
    assert result["r_squared"] == pytest.approx(1 - 0.5 / 20.25)


def test_conventional_table_pooled_and_per_group_with_split_seed_summaries():
    data = sls.tiny_target(sls.tiny_rows(GROUPS, TURBIDITY), magnitude)
    table = lcv.conventional_table(
        [data], sls.config(), support_scoring.settings(), support_scoring.amendments()
    )
    chosen = table[
        (table["scheme"] == "random_5_fold")
        & (table["learner"] == RF)
        & (table["model"] == "Full")
        & (table["scale"] == "log10")
        & (table["level"] == "cv_group")
        & (table[ls.GROUP] == "a")
    ].set_index(ls.SPLIT_SEED_SUMMARY)["rmse"]
    assert chosen["split_seed_2"] == pytest.approx(0.5)
    assert chosen["mean"] == pytest.approx(np.mean(RANDOM_FULL))
    assert chosen["min"] == pytest.approx(0.3)
    assert chosen["max"] == pytest.approx(0.5)
    assert set(table["scale"]) == {"log10", "raw"}
    assert set(table["model"]) == {"Full", "R", "S_H", "S"}
    raw = table[table["scale"] == "raw"]
    assert raw["note"].str.contains("biased low").all()
    assert set(table["status"]) == {"descriptive, not a test"}
    small = table[table[ls.GROUP] == "small"]
    assert small["flag_below_min_rows"].all()


def test_conventional_dissolved_oxygen_has_only_the_mg_per_l_scale():
    data = sls.tiny_target(sls.tiny_rows(GROUPS, DO), magnitude)
    table = lcv.conventional_table(
        [data], sls.config(), support_scoring.settings(), support_scoring.amendments()
    )
    assert set(table["scale"]) == {"raw"}
    assert set(table["scale_name"]) == {"mg_per_l"}


def consistency_inputs(shift: float = 0.0):
    rows = sls.tiny_rows(GROUPS, DO)

    def size(scheme, split_seed, learner, name, group):
        return RUNG_FULL_BY_GROUP[group]

    data = sls.tiny_target(rows, size)
    expected = (0.36 + 0.64 + 1.0) / 3
    best = {
        (DO, learner, name): {
            "unit_id": f"bo__{learner}__{name}",
            "best_objective": expected * (1 + shift),
        }
        for learner in (RF, HGB)
        for name in ls.all_sets(sls.config())
    }
    return data, best, expected


def test_consistency_objective_is_equal_weight_over_folds_with_no_row_rule():
    data, _, expected = consistency_inputs()
    found = lcs.seed_objective(data, RF, "Full", sls.config())
    assert found["folds"] == 3
    assert found["objective"] == pytest.approx(expected)


def test_consistency_check_passes_when_the_objective_is_reproduced():
    data, best, _ = consistency_inputs()
    table, summary = lcs.consistency_table([data], best, sls.config())
    assert summary["all_within_tolerance"] is True
    assert summary["largest_relative_difference"] == pytest.approx(0.0, abs=1e-15)
    assert table["all_rows_within_tolerance"].all()
    assert len(table) == 12
    assert "pass" in lcs.summary_line(summary)


def test_consistency_check_fails_and_reports_the_largest_relative_difference():
    data, best, _ = consistency_inputs(shift=1e-6)
    table, summary = lcs.consistency_table([data], best, sls.config())
    assert summary["all_within_tolerance"] is False
    assert summary["largest_relative_difference"] == pytest.approx(1e-6 / (1 + 1e-6), rel=1e-6)
    assert not table["within_tolerance"].any()
    line = lcs.summary_line(summary)
    assert "fail" in line and "largest relative difference" in line
    assert set(table["status"]) == {"diagnostic, not a gate"}


def test_consistency_uses_learner_seed_zero_only():
    data, best, _ = consistency_inputs()
    scheme = data.schemes[("rung", None)]
    for frame in scheme.models.values():
        frame[1] = frame[1] + 10.0
    _, summary = lcs.consistency_table([data], best, sls.config())
    assert summary["all_within_tolerance"] is True


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("schemes", "random_5_fold", "split_seeds"), [0, 1, 2], "random split seeds"),
        (("learner_seeds",), [0, 1], "learner_seeds"),
        (("interval", "seed"), 1, "bootstrap seed"),
        (("interval", "resamples"), 100, "bootstrap resamples"),
        (("references", "relative"), "S_H", "references"),
        (("ladder_schemes",), ["random_5_fold"], "ladder_schemes"),
        (("interval", "clear_gain_label"), True, "clear_gain_label"),
    ],
)
def test_config_that_leaves_the_registration_is_refused(path, value, message):
    config = sls.fresh_config()
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ls.LadderConfigError, match=message):
        ls.check_registration(config, support_scoring.settings(), support_scoring.amendments())


def test_consistency_config_must_match_the_registered_tuning_seed():
    config = sls.fresh_config()
    config["consistency"]["learner_seed"] = 1
    with pytest.raises(lcs.ConsistencyConfigError, match="learner_seed"):
        lcs.check_consistency_config(config, sls.inputs()["models"])
