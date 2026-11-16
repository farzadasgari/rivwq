import datetime
import itertools
import math

import numpy as np
import pandas as pd
import pytest

from rivwq.matching import gate_a
from rivwq.validation import inference, metrics
from tests import support_validation as sv

SETTINGS = sv.settings()
AMENDMENTS = sv.amendment_settings()
GATE = inference.gate_a_settings()
GROUP_NAME = "g"
RAW_VERSION, RESIDUAL_VERSION = inference.N_EFF_VERSIONS


def mean_delta_interval(frame: pd.DataFrame, settings: dict) -> tuple[float, float]:
    table = metrics.group_scores(frame, sv.FULL, sv.REFERENCE, settings, AMENDMENTS)
    return inference.group_bootstrap_interval(table, settings)


def row_level_interval(frame: pd.DataFrame, settings: dict) -> tuple[float, float]:
    boot = inference.bootstrap_settings(settings)
    rng = np.random.default_rng(boot["seed"])
    groups, codes = np.unique(frame[sv.GROUP].to_numpy(), return_inverse=True)
    model = (frame[sv.FULL] - frame[sv.OBSERVED]).to_numpy() ** 2
    reference = (frame[sv.REFERENCE] - frame[sv.OBSERVED]).to_numpy() ** 2
    minimum = metrics.min_rows(settings, AMENDMENTS)
    means = []
    for _ in range(boot["resamples"]):
        draw = rng.integers(0, len(frame), len(frame))
        rows = np.bincount(codes[draw], minlength=len(groups))
        sse_model = np.bincount(codes[draw], weights=model[draw], minlength=len(groups))
        sse_reference = np.bincount(codes[draw], weights=reference[draw], minlength=len(groups))
        keep = rows >= minimum
        means.append(np.mean(np.log(sse_model[keep]) - np.log(sse_reference[keep])))
    return inference.percentile_interval(np.array(means), boot["confidence_level"])


def check_bootstrap_resamples_groups(implementation) -> None:
    frame = sv.frame_with_deltas({"a": -1.0, "b": 1.0, "small": -5.0}, rows={"small": 10})
    lower, upper = implementation(frame, SETTINGS)
    assert lower == pytest.approx(-1.0)
    assert upper == pytest.approx(1.0)


def block_frame(months: list[tuple[int, int]], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for station in ["s1", "s2"]:
        for year, month in months:
            dates = pd.date_range(f"{year}-{month:02d}-01", periods=6, freq="D")
            parts.append(
                pd.DataFrame(
                    {
                        sv.GROUP: GROUP_NAME,
                        sv.SITE: station,
                        sv.DATE: dates,
                        sv.OBSERVED: 0.0,
                        sv.FULL: rng.uniform(0.2, 2.0, len(dates)),
                        sv.REFERENCE: rng.uniform(0.2, 2.0, len(dates)),
                    }
                )
            )
    return pd.concat(parts, ignore_index=True)


def achievable_block_deltas(frame: pd.DataFrame, keys: list) -> np.ndarray:
    work = frame.assign(
        year=frame[sv.DATE].dt.year,
        model=frame[sv.FULL] ** 2,
        reference=frame[sv.REFERENCE] ** 2,
    )
    blocks = work.groupby(keys)[["model", "reference"]].sum().to_numpy()
    values = []
    for draw in itertools.combinations_with_replacement(range(len(blocks)), len(blocks)):
        total = blocks[list(draw)].sum(axis=0)
        values.append(math.log(total[0]) - math.log(total[1]))
    return np.array(values)


def check_blocks_kept_together(implementation, frame: pd.DataFrame, keys: list) -> None:
    replicates = implementation(frame)
    allowed = achievable_block_deltas(frame, keys)
    distances = np.abs(replicates[:, None] - allowed[None, :]).min(axis=1)
    assert len(np.unique(np.round(replicates, 12))) > 1
    assert distances.max() < 1e-9


def month_blocks(frame: pd.DataFrame) -> np.ndarray:
    return inference.month_block_replicates(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)[
        GROUP_NAME
    ]


def quarter_blocks(frame: pd.DataFrame) -> np.ndarray:
    return inference.month_block_replicates(
        frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS, sensitivity=True
    )[GROUP_NAME]


def blocks_by_keys(frame: pd.DataFrame, keys: list) -> np.ndarray:
    work = frame.assign(
        year=frame[sv.DATE].dt.year,
        month=frame[sv.DATE].dt.month,
        model=frame[sv.FULL] ** 2,
        reference=frame[sv.REFERENCE] ** 2,
    )
    table = work.groupby(keys).agg(
        rows=("model", "size"), sse_model=("model", "sum"), sse_reference=("reference", "sum")
    )
    return inference.block_bootstrap_replicates(table.reset_index(), SETTINGS)


def station_blocks(frame: pd.DataFrame) -> np.ndarray:
    return blocks_by_keys(frame, [sv.GROUP, sv.SITE, "year", "month"])


def blocks_without_year(frame: pd.DataFrame) -> np.ndarray:
    return blocks_by_keys(frame, [sv.GROUP, "month"])


def row_blocks(frame: pd.DataFrame) -> np.ndarray:
    return blocks_by_keys(frame.reset_index(), ["index"])


MONTHS = [(2020, 1), (2020, 2), (2021, 1)]
QUARTER_MONTHS = [(2020, 1), (2020, 2), (2020, 3), (2020, 4)]


def keys_for(frame: pd.DataFrame, quarters: bool) -> tuple[pd.DataFrame, list]:
    month = frame[sv.DATE].dt.month
    block = (month - 1) // 3 if quarters else month
    return frame.assign(block=block), [sv.GROUP, "year", "block"]


def sign_flip(deltas: list[float]) -> float:
    return inference.sign_flip_p_value(np.array(deltas), SETTINGS, AMENDMENTS)


def one_sided_sign_flip(deltas: list[float]) -> float:
    values = np.array(deltas)
    patterns = np.array(list(itertools.product([1.0, -1.0], repeat=len(values))))
    return float((patterns @ values / len(values) <= values.mean()).mean())


def strict_sign_flip(deltas: list[float]) -> float:
    values = np.array(deltas)
    patterns = np.array(list(itertools.product([1.0, -1.0], repeat=len(values))))
    return float((np.abs(patterns @ values / len(values)) > abs(values.mean())).mean())


def check_sign_flip(implementation) -> None:
    assert implementation([-1.0, -2.0, -3.0]) == pytest.approx(2.0 / 8.0)
    assert implementation([1.0, 1.0]) == pytest.approx(2.0 / 4.0)


def station_series(site: str, values: list[float], start: str = "2020-01-01") -> pd.DataFrame:
    return pd.DataFrame(
        {
            sv.GROUP: GROUP_NAME,
            sv.SITE: site,
            sv.DATE: pd.date_range(start, periods=len(values), freq="D"),
            "value": values,
        }
    )


def n_eff_frame() -> pd.DataFrame:
    alternating = [1.0, 5.0] * 5
    linear = [float(day) for day in range(1, 11)]
    first = station_series("s1", alternating).assign(observed=alternating, R=3.0)
    second = station_series("s2", linear).assign(
        observed=linear,
        R=[value - offset for value, offset in zip(linear, [0.5, -0.5] * 5, strict=True)],
    )
    return pd.concat([first, second], ignore_index=True)


def test_inference_registration_matches_the_config():
    inference.check_inference_registration(SETTINGS)


def test_bootstrap_settings_come_from_the_config():
    assert inference.bootstrap_settings(SETTINGS) == {
        "resamples": 2000,
        "confidence_level": 0.95,
        "seed": 20261109,
    }
    assert inference.regime_bootstrap_settings(SETTINGS) == inference.bootstrap_settings(SETTINGS)
    assert inference.ladder_seeds(SETTINGS) == [0, 1, 2, 3, 4]


def test_gain_is_one_minus_exp_of_mean_delta():
    assert inference.gain(math.log(0.9)) == pytest.approx(0.1)
    assert inference.gain(0.0) == 0.0


def test_comparison_names_split_into_model_and_reference():
    assert inference.comparison_sets("Full_vs_R") == ("Full", "R")
    assert inference.comparison_sets("R_vs_S_H") == ("R", "S_H")
    assert inference.comparison_sets("S_H_vs_S") == ("S_H", "S")


def test_group_bootstrap_is_deterministic_with_the_seed():
    deltas = np.array([-0.3, 0.1, -0.2, 0.05, -0.4])
    first = inference.group_bootstrap_replicates(deltas, SETTINGS)
    second = inference.group_bootstrap_replicates(deltas, SETTINGS)
    other = inference.group_bootstrap_replicates(deltas, sv.with_seed(SETTINGS, 1))
    assert len(first) == 2000
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_group_bootstrap_resamples_groups():
    check_bootstrap_resamples_groups(mean_delta_interval)


def test_row_level_bootstrap_is_caught():
    frame = sv.frame_with_deltas({"a": -1.0, "b": 1.0})
    assert row_level_interval(frame, SETTINGS) == pytest.approx((0.0, 0.0))
    with pytest.raises(AssertionError):
        check_bootstrap_resamples_groups(row_level_interval)


def test_month_blocks_keep_group_year_month_together():
    frame = block_frame(MONTHS, seed=0)
    marked, keys = keys_for(frame, quarters=False)
    check_blocks_kept_together(month_blocks, marked, keys)


@pytest.mark.parametrize("wrong", [station_blocks, blocks_without_year, row_blocks])
def test_wrong_month_blocks_are_caught(wrong):
    frame = block_frame(MONTHS, seed=0)
    marked, keys = keys_for(frame, quarters=False)
    with pytest.raises(AssertionError):
        check_blocks_kept_together(wrong, marked, keys)


def test_quarter_blocks_keep_group_year_quarter_together():
    frame = block_frame(QUARTER_MONTHS, seed=1)
    marked, keys = keys_for(frame, quarters=True)
    check_blocks_kept_together(quarter_blocks, marked, keys)
    table = inference.block_table(
        frame,
        sv.FULL,
        sv.REFERENCE,
        inference.block_month_lists(SETTINGS, AMENDMENTS, sensitivity=True),
    )
    assert table["rows"].tolist() == [36, 12]


def test_monthly_blocks_in_place_of_quarters_are_caught():
    frame = block_frame(QUARTER_MONTHS, seed=1)
    marked, keys = keys_for(frame, quarters=True)
    with pytest.raises(AssertionError):
        check_blocks_kept_together(month_blocks, marked, keys)


def test_month_block_bootstrap_is_deterministic_with_the_seed():
    frame = block_frame(MONTHS, seed=2)
    first = inference.month_block_replicates(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    second = inference.month_block_replicates(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    other = inference.month_block_replicates(
        frame, sv.FULL, sv.REFERENCE, sv.with_seed(SETTINGS, 1), AMENDMENTS
    )
    assert np.array_equal(first[GROUP_NAME], second[GROUP_NAME])
    assert not np.array_equal(first[GROUP_NAME], other[GROUP_NAME])


def test_month_block_intervals_skip_small_groups_but_show_them():
    frame = pd.concat(
        [block_frame(MONTHS, seed=3), sv.frame_with_deltas({"small": -1.0}, rows={"small": 12})],
        ignore_index=True,
    )
    table = inference.month_block_intervals(
        frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS
    ).set_index(sv.GROUP)
    assert table.loc[GROUP_NAME, "blocks"] == 3
    assert table.loc[GROUP_NAME, "interval_lower"] <= table.loc[GROUP_NAME, "delta"]
    assert table.loc[GROUP_NAME, "delta"] <= table.loc[GROUP_NAME, "interval_upper"]
    assert table.loc["small", "flag_below_min_rows"]
    assert np.isnan(table.loc["small", "interval_lower"])


def test_sign_flip_exact_p_value_hand_computed():
    check_sign_flip(sign_flip)
    assert sign_flip([1.0, 2.0, 3.0]) == pytest.approx(0.25)
    assert sign_flip([0.1, 0.2, 0.3]) == pytest.approx(0.25)


@pytest.mark.parametrize("wrong", [one_sided_sign_flip, strict_sign_flip])
def test_wrong_sign_flip_tests_are_caught(wrong):
    with pytest.raises(AssertionError):
        check_sign_flip(wrong)


def test_jackknife_hand_computed_over_included_groups():
    frame = sv.frame_with_deltas(
        {"a": -0.1, "b": -0.2, "c": -0.3, "small": 5.0}, rows={"small": 20}
    )
    table = metrics.group_scores(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    means = inference.jackknife_means(table, AMENDMENTS)
    assert means.to_dict() == pytest.approx({"a": -0.25, "b": -0.2, "c": -0.15})


def test_compare_hand_computed_with_included_groups_only():
    frame = sv.frame_with_deltas(
        {"a": -0.1, "b": 0.2, "c": -0.4, "small": -3.0}, rows={"small": 20}
    )
    result = inference.compare(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)
    assert result["comparison"] == "Full_vs_R"
    assert result["mean_delta"] == pytest.approx(-0.1)
    assert result["gain"] == pytest.approx(1.0 - math.exp(-0.1))
    assert result["wins"] == 2
    assert result["wins_denominator"] == 3
    assert result["wins_denominator_basis"] == "included_groups"
    assert result["jackknife_max"] == pytest.approx(0.05)
    assert result["sign_flip_p_value"] == pytest.approx(sign_flip([-0.1, 0.2, -0.4]))
    assert result["excluded_groups"] == ["small"]
    assert result["worst_group"]["group"] == "b"
    assert not result["full_worse"]


def test_compare_with_no_included_group_stops():
    frame = sv.frame_with_deltas({"a": -0.1}, rows={"a": 10})
    with pytest.raises(inference.NoIncludedGroupsError):
        inference.compare(frame, sv.FULL, sv.REFERENCE, SETTINGS, AMENDMENTS)


def test_full_is_worse_means_positive_mean_delta():
    assert inference.full_is_worse(0.01, AMENDMENTS)
    assert not inference.full_is_worse(0.0, AMENDMENTS)
    assert not inference.full_is_worse(-0.01, AMENDMENTS)


def test_primary_and_secondary_comparisons_from_the_config():
    frame = sv.frame_with_deltas({"a": -0.2, "b": -0.1})
    primary = inference.primary_comparison(frame, SETTINGS, AMENDMENTS)
    secondary = inference.secondary_comparisons(frame, SETTINGS, AMENDMENTS)
    assert primary["comparison"] == "Full_vs_R"
    assert list(secondary) == ["R_vs_S_H", "S_H_vs_S"]
    assert secondary["R_vs_S_H"]["mean_delta"] == pytest.approx(math.log(1.0 / 2.25))
    assert secondary["S_H_vs_S"]["mean_delta"] == pytest.approx(math.log(2.25 / 4.0))
    assert all("label" not in result for result in secondary.values())


def test_gate_a_settings_are_the_frozen_matching_values():
    assert GATE["autocorrelation_max_gap_days"] == 6.0
    assert GATE["autocorrelation_clip"] == 0.99


def test_gate_a_settings_come_through_the_amendments_pointer():
    assert inference.gate_a_settings(AMENDMENTS) == {
        "autocorrelation_max_gap_days": 6.0,
        "autocorrelation_clip": 0.99,
    }


def test_n_eff_known_answer_for_both_versions():
    frame = n_eff_frame()
    versions = inference.n_eff_versions(frame, "value", SETTINGS, GATE)
    assert list(versions) == inference.N_EFF_VERSIONS
    raw = versions[RAW_VERSION]["stations"].set_index(sv.SITE)["n_eff"]
    assert raw["s1"] == pytest.approx(10.0)
    assert raw["s2"] == pytest.approx(10.0 * 0.01 / 1.99)
    raw_group = versions[RAW_VERSION]["groups"].iloc[0]
    assert raw_group["n_eff"] == pytest.approx(10.0 + 10.0 * 0.01 / 1.99)
    assert raw_group["flag_low_n_eff"]
    residual = versions[RESIDUAL_VERSION]["groups"].iloc[0]
    assert residual["n_eff"] == pytest.approx(20.0)
    assert residual["stations_with_n_eff"] == 2
    assert versions[RESIDUAL_VERSION]["upper_bound_if_stations_dependent"] is True


def test_n_eff_group_at_threshold_is_not_flagged():
    frame = pd.concat(
        [station_series(f"s{index}", [1.0, 5.0] * 5) for index in range(3)], ignore_index=True
    )
    stations = inference.station_n_eff(frame, frame["value"], GATE)
    groups = inference.group_n_eff(stations, SETTINGS)
    assert groups.iloc[0]["n_eff"] == pytest.approx(30.0)
    assert not groups.iloc[0]["flag_low_n_eff"]


def test_n_eff_short_station_is_undefined_and_left_out_of_the_sum():
    frame = pd.concat(
        [station_series("s1", [1.0, 5.0] * 5), station_series("s2", [1.0, 2.0])],
        ignore_index=True,
    )
    stations = inference.station_n_eff(frame, frame["value"], GATE)
    groups = inference.group_n_eff(stations, SETTINGS)
    assert np.isnan(stations.set_index(sv.SITE).loc["s2", "n_eff"])
    assert groups.iloc[0]["n_eff"] == pytest.approx(10.0)
    assert groups.iloc[0]["stations_with_n_eff"] == 1


def test_station_in_two_groups_stops():
    frame = station_series("s1", [1.0, 5.0] * 5)
    frame.loc[0, sv.GROUP] = "other"
    with pytest.raises(inference.StationGroupError):
        inference.station_n_eff(frame, frame["value"], GATE)


def test_gate_a_function_collapses_repeated_station_dates_to_daily_means():
    unique = station_series("s1", [1.0, 5.0] * 5)
    repeated = pd.concat([unique, unique], ignore_index=True)
    spread = pd.concat(
        [unique.assign(value=unique["value"] - 1.0), unique.assign(value=unique["value"] + 1.0)],
        ignore_index=True,
    )
    reference = gate_a.effective_n(unique[sv.DATE], unique["value"], GATE)
    assert reference == {"dates": 10, "pairs": 9, "autocorrelation": -1.0, "n_eff": 10.0}
    assert gate_a.effective_n(repeated[sv.DATE], repeated["value"], GATE) == reference
    assert gate_a.effective_n(spread[sv.DATE], spread["value"], GATE) == reference


def test_gate_a_function_counts_dates_not_rows():
    unique = station_series("s1", [float(day) for day in range(1, 11)])
    repeated = pd.concat([unique, unique, unique], ignore_index=True)
    assert gate_a.effective_n(repeated[sv.DATE], repeated["value"], GATE)["dates"] == 10


def test_gate_a_function_accepts_date_objects_and_utc_timestamps():
    unique = station_series("s1", [1.0, 5.0, 2.0, 6.0, 3.0, 4.0, 8.0, 1.0])
    reference = gate_a.effective_n(unique[sv.DATE], unique["value"], GATE)
    as_dates = pd.Series([datetime.date.fromisoformat(str(day.date())) for day in unique[sv.DATE]])
    as_utc = unique[sv.DATE].dt.tz_localize("UTC")
    assert gate_a.effective_n(as_dates, unique["value"], GATE) == reference
    assert gate_a.effective_n(as_utc, unique["value"], GATE) == reference
