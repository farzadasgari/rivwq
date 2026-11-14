import pandas as pd
import pytest

from rivwq.matching import gate_rule

RULE = gate_rule.load_rule()


def groups(counts):
    return pd.Series(counts, index=[f"g{i}" for i in range(len(counts))], dtype=int)


def test_rule_file_matches_the_pre_registered_numbers():
    settings = RULE["turbidity_do"]
    assert RULE["evaluable_group_min_rows"] == 30
    assert settings["go_pooled_min_rows"] == 500
    assert settings["go_groups_floor"] == 8
    assert settings["go_groups_share_of_core_groups"] == 0.75
    assert settings["max_group_share"] == 0.25
    assert settings["no_go_pooled_below_rows"] == 200
    assert settings["no_go_groups_below"] == 8
    assert RULE["fchl"]["go_pooled_min_rows"] == 150
    assert RULE["fchl"]["go_min_stations"] == 3
    assert RULE["fchl"]["station_min_rows"] == 30
    assert RULE["regime"]["turbidity_threshold_fnu"] == 200.0
    assert RULE["regime"]["min_pooled_rows"] == 30
    assert RULE["out_of_time"]["approved_only_co_primary_below_rows"] == 100
    assert RULE["periods"]["gate_end"] == "2024-12-31"
    assert RULE["periods"]["sealed_start"] == "2025-01-01"
    assert RULE["primary"]["valid_fraction"] == {"kind": "at_least", "value": 0.5}


@pytest.mark.parametrize(("core_groups", "expected"), [(10, 8), (11, 9), (13, 10), (8, 8), (12, 9)])
def test_required_groups_is_the_larger_of_the_floor_and_three_quarters_rounded_up(
    core_groups, expected
):
    assert gate_rule.required_groups(core_groups, RULE["turbidity_do"]) == expected


def test_group_with_exactly_thirty_rows_is_evaluable():
    counts = pd.Series({"a": 30, "b": 29, "c": 31})
    assert gate_rule.evaluable_groups(counts, 30) == ["a", "c"]


def test_go_needs_all_three_conditions():
    counts = groups([60] * 10)
    result = gate_rule.turbidity_do_verdict(counts, 10, RULE)
    assert result["verdict"] == gate_rule.GO
    assert result["consequences"] == ""


def test_pooled_just_below_five_hundred_is_caveat_not_go():
    counts = groups([49] * 10 + [9])
    result = gate_rule.turbidity_do_verdict(counts, 11, RULE)
    assert result["pooled_rows"] == 499
    assert result["verdict"] == gate_rule.CAVEAT
    assert result["non_evaluable_groups"] == "g10"
    assert "non_evaluable_groups_excluded_from_macro_average" in result["consequences"]


def test_group_above_a_quarter_blocks_go_and_triggers_weights():
    counts = groups([300] + [40] * 9)
    result = gate_rule.turbidity_do_verdict(counts, 10, RULE)
    assert result["largest_group"] == "g0"
    assert result["largest_group_share"] > 0.25
    assert result["verdict"] == gate_rule.CAVEAT
    assert "inverse_group_size_weights_as_headline_sensitivity" in result["consequences"]


def test_group_at_exactly_a_quarter_is_not_above():
    counts = pd.Series([100, 100, 100, 100], index=list("abcd"))
    result = gate_rule.turbidity_do_verdict(counts, 4, RULE)
    assert result["largest_group_share"] == 0.25
    assert result["go_max_group_share"]


def test_pooled_below_two_hundred_is_no_go_even_with_many_groups():
    counts = groups([15] * 12)
    result = gate_rule.turbidity_do_verdict(counts, 12, RULE)
    assert result["pooled_rows"] == 180
    assert result["verdict"] == gate_rule.NO_GO


def test_fewer_than_eight_evaluable_groups_is_no_go_even_with_many_rows():
    counts = groups([200] * 7 + [10] * 6)
    result = gate_rule.turbidity_do_verdict(counts, 13, RULE)
    assert result["evaluable_groups"] == 7
    assert result["verdict"] == gate_rule.NO_GO


def test_eight_evaluable_groups_are_not_no_go():
    counts = groups([70] * 8)
    result = gate_rule.turbidity_do_verdict(counts, 8, RULE)
    assert not result["no_go_evaluable_groups"]
    assert result["verdict"] == gate_rule.GO


def test_too_few_evaluable_for_three_quarters_of_groups_is_caveat():
    counts = groups([70] * 9 + [5] * 4)
    result = gate_rule.turbidity_do_verdict(counts, 13, RULE)
    assert result["required_evaluable_groups"] == 10
    assert result["verdict"] == gate_rule.CAVEAT


def test_empty_counts_are_no_go():
    result = gate_rule.turbidity_do_verdict(pd.Series(dtype=int), 5, RULE)
    assert result["verdict"] == gate_rule.NO_GO
    assert result["largest_group"] is None


def test_fchl_go_needs_rows_and_three_stations():
    sites = RULE["fchl"]["pooled_stations"]
    good = pd.Series({sites[0]: 60, sites[1]: 50, sites[2]: 40, sites[3]: 10, "01463500": 500})
    result = gate_rule.fchl_verdict(good, RULE)
    assert result["pooled_rows"] == 160
    assert result["verdict"] == gate_rule.GO
    assert result["separate_station_rows"] == "01463500:500"


def test_fchl_trenton_rows_are_never_pooled():
    sites = RULE["fchl"]["pooled_stations"]
    rows = pd.Series({sites[0]: 100, sites[1]: 40, "01463500": 1000})
    result = gate_rule.fchl_verdict(rows, RULE)
    assert result["pooled_rows"] == 140
    assert result["verdict"] == gate_rule.EXPLORATORY


def test_fchl_with_one_dominant_station_is_exploratory():
    sites = RULE["fchl"]["pooled_stations"]
    rows = pd.Series({sites[0]: 300, sites[1]: 29, sites[2]: 30})
    result = gate_rule.fchl_verdict(rows, RULE)
    assert result["stations_with_enough_rows"] == 2
    assert result["verdict"] == gate_rule.EXPLORATORY


def test_regime_claim_is_dropped_below_thirty_rows():
    assert gate_rule.regime_check(29, RULE)["above_threshold_claim"] == "dropped_as_untestable"
    assert gate_rule.regime_check(30, RULE)["above_threshold_claim"] == "testable"


def test_approved_only_becomes_co_primary_below_one_hundred():
    assert gate_rule.out_of_time_adequacy(99, RULE)["approved_only_reported_as_co_primary"]
    assert not gate_rule.out_of_time_adequacy(100, RULE)["approved_only_reported_as_co_primary"]
