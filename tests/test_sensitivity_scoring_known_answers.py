import math

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import inference, label, scoring
from rivwq.validation import sensitivity_scoring as ss
from tests import support_sensitivity_scoring as sss

RF = "random_forest"
HGB = "hist_gradient_boosting"
DO = "dissolved_oxygen"
TURBIDITY = "turbidity"
GROUPS = {"a": 40, "b": 40, "c": 40, "d": 40, "e": 10}
SENSITIVITY_SIZES = {"S": 2.0, "S_H": 1.5, "R": 1.0, "O": 0.9, "O_S": 0.8, "Full": 0.5}
HEADLINE_SIZES = {**SENSITIVITY_SIZES, "Full": 0.6}


def headline(target: str, groups=None, sites=None) -> ss.ScenarioData:
    rows = sss.tiny_rows(groups or GROUPS, target, sites=sites)
    return sss.tiny_data("headline", rows, HEADLINE_SIZES)


def headlines(groups=None, sites=None) -> dict:
    return {target: headline(target, groups, sites) for target in (TURBIDITY, DO)}


def scored(datas, heads=None) -> dict:
    return ss.score_scenarios(datas, heads or headlines(), sss.context())


def row(table: pd.DataFrame, **values) -> pd.Series:
    mask = np.ones(len(table), dtype=bool)
    for key, value in values.items():
        mask &= (table[key] == value).to_numpy()
    (index,) = np.flatnonzero(mask)
    return table.iloc[index]


def split_data(scenario="same_date_exclusion", target=DO, sizes=None) -> ss.ScenarioData:
    rows = sss.tiny_rows(GROUPS, target)
    return sss.tiny_data(scenario, rows, sizes or SENSITIVITY_SIZES)


def test_split_scenario_skill_delta_gain_and_small_group_by_hand():
    tables = scored([split_data()])
    primary = row(
        tables[ss.COMPARISONS], scenario="same_date_exclusion", learner=RF, role="primary"
    )
    assert primary["mean_delta"] == pytest.approx(math.log(0.25))
    assert primary["gain"] == pytest.approx(0.75)
    assert primary["wins"] == 4
    assert primary["included_groups"] == "a;b;c;d"
    assert primary["excluded_groups"] == "e"
    scores = tables[ss.GROUP_SCORES]
    full = scores[(scores["model"] == "Full") & (scores["reference"] == "R")]
    assert np.allclose(full["skill"], 0.75)
    assert full.loc[full["group"] == "e", "flag_below_min_rows"].all()
    summary = row(tables[ss.SKILL_SUMMARY], learner=HGB, model="S_H", reference="S")
    assert summary["macro_skill"] == pytest.approx(1 - 2.25 / 4)


def test_split_scenario_has_both_learners_skill_against_r_and_s_and_secondary_comparisons():
    tables = scored([split_data()])
    summary = tables[ss.SKILL_SUMMARY]
    assert set(summary["learner"]) == {RF, HGB}
    assert len(summary) == 2 * (6 * 2 - 2)
    roles = tables[ss.COMPARISONS].groupby("role")["comparison"].apply(sorted).to_dict()
    assert roles["primary"] == ["Full_vs_R", "Full_vs_R"]
    assert roles["secondary"] == ["R_vs_S_H", "R_vs_S_H", "S_H_vs_S", "S_H_vs_S"]


def test_seed_rule_averages_squared_errors_per_row_not_predictions():
    data = split_data()
    observed = data.rows[ss.OBSERVED]
    seeds = scoring.seeds(sss.settings())
    data.models[(RF, "Full")] = pd.DataFrame(
        {seed: observed + (1.0 if seed % 2 == 0 else -1.0) for seed in seeds},
        index=data.rows.index,
    )
    frame = ss.error_frame(data, RF, ["Full"])
    assert np.allclose(frame["Full"] - frame[ss.OBSERVED], 1.0)


def test_rule_outcome_is_the_unchanged_label_function_on_the_scenario_frames():
    data = split_data()
    tables = scored([data])
    found = row(tables[ss.RULE_OUTCOMES], scenario="same_date_exclusion")
    frames = {learner: ss.error_frame(data, learner, ["Full", "R"]) for learner in (RF, HGB)}
    expected = label.gate_b_label(DO, frames[RF], frames[HGB], sss.settings(), sss.amendments())
    assert found["rule_outcome"] == expected["label"] == label.CLEAR_GAIN
    assert found["robustness_rule_outcome"] == expected["robustness"]["label"]
    assert found["threshold_sensitivity_rule_outcome"] == expected["sensitivity"]["label"]
    assert found["rule_outcome_name"] == "rule outcome under this sensitivity"
    assert not found["changes_headline_label"]
    assert "label" not in tables[ss.RULE_OUTCOMES].columns


def test_r0_rule_outcome_renames_the_r0_sets_and_shows_the_headline_flagged():
    rows = sss.tiny_rows(GROUPS, TURBIDITY)
    sizes = {"Full_without_dlogq_24h": 0.5, "R_without_dlogq_24h": 1.0}
    data = sss.tiny_data("sensitivity_r0", rows, sizes)
    tables = scored([data])
    found = row(tables[ss.RULE_OUTCOMES], scenario="sensitivity_r0")
    assert found["compared_sets"] == "Full_without_dlogq_24h_vs_R_without_dlogq_24h"
    renamed = {
        learner: ss.error_frame(data, learner, list(sizes)).rename(
            columns={"Full_without_dlogq_24h": "Full", "R_without_dlogq_24h": "R"}
        )
        for learner in (RF, HGB)
    }
    expected = label.gate_b_label(
        TURBIDITY, renamed[RF], renamed[HGB], sss.settings(), sss.amendments()
    )
    assert found["rule_outcome"] == expected["label"]
    assert found["evidence_mean_delta"] == pytest.approx(math.log(0.25))
    comparisons = tables[ss.COMPARISONS]
    flagged = comparisons[comparisons["role"] == ss.HEADLINE_DIFFERENT_ROWS]
    assert set(flagged["headline_flag"]) == {"different rows"}
    assert flagged["mean_delta"].to_numpy() == pytest.approx([math.log(0.36)] * 2)
    own = row(comparisons, scenario="sensitivity_r0", learner=RF, role="primary")
    assert own["comparison"] == "Full_without_dlogq_24h_vs_R_without_dlogq_24h"
    assert len(tables[ss.SKILL_SUMMARY]) == 2


def ablation_data(target=DO) -> ss.ScenarioData:
    rows = sss.tiny_rows(GROUPS, target)
    sizes = {name: 0.5 for name in ss.scenario_settings(sss.config(), "ablations")["sets"]}
    sizes.update({"Full_without_visible": 0.7, "Full_without_red_edge": 0.4, "Full": 0.5, "R": 1.0})
    return sss.tiny_data("ablations", rows, sizes)


def test_ablation_delta_is_positive_when_the_removed_group_helped():
    data = ablation_data()
    tables = scored([data])
    comparisons = tables[ss.COMPARISONS]
    worse = row(comparisons, learner=RF, role=ss.VERSUS_FULL, model="Full_without_visible")
    better = row(comparisons, learner=RF, role=ss.VERSUS_FULL, model="Full_without_red_edge")
    assert worse["mean_delta"] == pytest.approx(math.log(0.49 / 0.25))
    assert worse["mean_delta"] > 0
    assert better["mean_delta"] == pytest.approx(math.log(0.16 / 0.25))
    assert better["mean_delta"] < 0
    assert "positive means the model is worse than the reference" in worse["delta_definition"]
    frame = ss.error_frame(data, RF, ["Full_without_visible", "Full"])
    direct = inference.compare(
        frame, "Full_without_visible", "Full", sss.settings(), sss.amendments()
    )
    assert worse["mean_delta"] == pytest.approx(direct["mean_delta"])
    assert worse["interval_lower"] == pytest.approx(direct["interval_lower"])
    assert direct["mean_delta"] > 0


def test_ablation_also_compared_with_r_and_has_no_rule_outcome():
    tables = scored([ablation_data()])
    versus_r = row(
        tables[ss.COMPARISONS], learner=HGB, role=ss.VERSUS_R, model="Full_without_visible"
    )
    assert versus_r["mean_delta"] == pytest.approx(math.log(0.49))
    assert versus_r["reference"] == "R"
    assert tables[ss.RULE_OUTCOMES].empty
    assert tables[ss.HEADLINE_COMPARISON].empty
    assert len(tables[ss.SKILL_SUMMARY]) == 2 * 6


def test_headline_comparison_by_cv_group_name_on_common_included_groups():
    rows = sss.tiny_rows({"a": 40, "b": 40, "c": 40, "e": 10}, DO)
    data = sss.tiny_data("without_cv_groups_kansas", rows, SENSITIVITY_SIZES)
    tables = scored([data])
    table = tables[ss.HEADLINE_COMPARISON]
    delta = row(table, learner=RF, model="Full", reference="R", statistic="mean_delta")
    assert delta["common_groups"] == 3
    assert delta["common_group_names"] == "a;b;c"
    assert delta["sensitivity"] == pytest.approx(math.log(0.25))
    assert delta["headline"] == pytest.approx(math.log(0.36))
    assert delta["difference"] == pytest.approx(math.log(0.25) - math.log(0.36))
    gain = row(table, learner=RF, model="Full", reference="R", statistic="gain")
    assert gain["difference"] == pytest.approx(0.75 - 0.64)
    skill = row(table, learner=RF, model="O", reference="S", statistic="macro_skill")
    assert skill["difference"] == pytest.approx(0.0)
    assert set(table["headline_rows"]) == {ss.SAME_ROWS}


def two_station_sites():
    return {"A": lambda _: "site_A", "B": lambda number: "site_B1" if number < 40 else "site_B2"}


def test_headline_comparison_for_a_grouping_matches_identical_station_sets():
    heads = headlines({"A": 40, "B": 80}, two_station_sites())
    rows = heads[DO].rows.copy()
    rows["river_group"] = rows[ss.sp.SITE].map({"site_A": "a", "site_B1": "b1", "site_B2": "b2"})
    data = sss.tiny_data("grouping_river_only", rows, SENSITIVITY_SIZES, group="river_group")
    tables = scored([data], heads)
    delta = row(tables[ss.HEADLINE_COMPARISON], learner=RF, statistic="mean_delta")
    assert delta["common_groups"] == 1
    assert delta["common_group_names"] == "a"
    assert delta["headline_group_names"] == "A"
    assert delta["match_rule"] == ss.STATION_SET
    groups = set(tables[ss.GROUP_SCORES]["group"])
    assert groups == {"a", "b1", "b2"}
    assert set(tables[ss.GROUP_SCORES]["group_column"]) == {"river_group"}


def test_frozen_hyperparameter_group_is_flagged():
    rows = sss.tiny_rows(GROUPS, DO)
    data = sss.tiny_data("with_stations_09180500", rows, SENSITIVITY_SIZES, frozen=("c",))
    tables = scored([data])
    scores = tables[ss.GROUP_SCORES]
    flags = scores.groupby("group")["hyperparameters"].unique().to_dict()
    assert list(flags["c"]) == [ss.FROZEN_HYPERPARAMETERS]
    assert list(flags["a"]) == [ss.HEADLINE_HYPERPARAMETERS]
    outcome = row(tables[ss.RULE_OUTCOMES], scenario="with_stations_09180500")
    assert outcome["groups_with_frozen_hyperparameters"] == "c"


def test_n_eff_uses_the_scenario_group_column():
    heads = headlines({"A": 40, "B": 80}, two_station_sites())
    rows = heads[DO].rows.copy()
    rows["river_group"] = rows[ss.sp.SITE].map({"site_A": "a", "site_B1": "b", "site_B2": "b"})
    data = sss.tiny_data("grouping_river_only", rows, SENSITIVITY_SIZES, group="river_group")
    tables = scored([data], heads)
    n_eff = tables[ss.N_EFF]
    stations = inference.station_n_eff(
        rows[[ss.sp.SITE, ss.sp.DATE, "river_group"]],
        rows[ss.OBSERVED_RAW],
        sss.context()["gate_settings"],
        "river_group",
    )
    expected = inference.group_n_eff(stations, sss.settings(), "river_group")
    assert list(n_eff["group"]) == list(expected["river_group"])
    assert list(n_eff["stations"]) == [1, 2]
    assert set(n_eff["version"]) == {inference.N_EFF_VERSIONS[0]}


def test_quarter_blocks_are_the_unchanged_month_block_intervals_with_quarters():
    heads = headlines({"a": 40, "b": 60})
    table = ss.quarter_block_table(heads, sss.context())
    frame = ss.error_frame(heads[DO], RF, ["Full", "R"])
    expected = inference.month_block_intervals(
        frame, "Full", "R", sss.settings(), sss.amendments(), sensitivity=True
    )
    found = table[(table["target"] == DO) & (table["learner"] == RF)].reset_index(drop=True)
    assert list(found["blocks"]) == list(expected["blocks"])
    assert np.allclose(found["interval_lower"], expected["interval_lower"])
    months = inference.month_block_intervals(frame, "Full", "R", sss.settings(), sss.amendments())
    assert list(months["blocks"]) == [2, 3]
    assert list(found["blocks"]) == [1, 1]
    assert set(table["block_rule"]) == {"calendar_quarters"}
    assert set(table["learner"]) == {RF, HGB}
    assert set(table["target"]) == {DO, TURBIDITY}


def test_every_scenario_table_is_labelled_with_the_status():
    tables = scored([split_data()])
    for table in tables.values():
        labelled = ss.labelled(table, sss.config())
        assert set(labelled["status"]) == {
            "sensitivity, scoring rule written after the headline and ladder results were read"
        }
