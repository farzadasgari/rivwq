import numpy as np
import pandas as pd
import pytest

from rivwq.matching import table
from rivwq.usgs import qc_rules
from rivwq.validation import covariates_overpass as covariates
from rivwq.validation import gate_table_audit as audit
from tests.support_matching import regular, tidy_series

SETTINGS = covariates.load_config()
AUDIT = audit.load_config()
MATCHING = table.read_yaml(audit.MATCHING_PATH)
QC = qc_rules.load_config()
CODES = SETTINGS["series"]
START = pd.Timestamp("2024-03-01 00:00", tz="UTC")
STEP_MINUTES = 15
PERIODS = 480
AREA = 100.0
NO_REASON = [None, np.nan]
VALUE_COLUMNS = ["temp_c", "q_cfs", "q_24h_cfs", "stage_ft"]


def timestamp(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def tolerance() -> pd.Timedelta:
    return pd.Timedelta(minutes=STEP_MINUTES * MATCHING["nearest_max_fraction_of_native"])


def reading_index(text: str) -> int:
    return int((timestamp(text) - START) / pd.Timedelta(minutes=STEP_MINUTES))


def make_tidy(
    temperature_offset=10.0,
    discharge_offset=100.0,
    stage_offset=5.0,
    drop_between=None,
    with_stage=True,
    start=START,
    periods=PERIODS,
    discharge_values=None,
) -> pd.DataFrame:
    count = np.arange(periods, dtype=float)
    series = {
        "temperature": regular(
            start, periods, "15min", code=CODES["temperature"], values=temperature_offset + count
        ),
        "discharge": regular(
            start,
            periods,
            "15min",
            code=CODES["discharge"],
            values=discharge_offset + count if discharge_values is None else discharge_values,
        ),
    }
    if with_stage:
        series["stage"] = regular(
            start, periods, "15min", code=CODES["stage"], values=stage_offset + count
        )
    tidy = pd.concat(series.values(), ignore_index=True)
    if drop_between is not None:
        low, high = (timestamp(text) for text in drop_between)
        gap = (tidy["datetime_utc"] > low) & (tidy["datetime_utc"] < high)
        tidy = tidy[~gap].reset_index(drop=True)
    return tidy


def scenes_at(*stamps: str, site: str = "0001") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "site_no": site,
            "system_index": [f"{site}_{position}" for position in range(len(stamps))],
            "time_utc": pd.to_datetime(list(stamps), utc=True),
        }
    )


def features_for(tidy: pd.DataFrame, scenes: pd.DataFrame, area: float = AREA) -> pd.DataFrame:
    return covariates.site_features(tidy, scenes, area, MATCHING, QC, "standard", SETTINGS)


def one_row(tidy: pd.DataFrame, stamp: str, area: float = AREA) -> pd.Series:
    return features_for(tidy, scenes_at(stamp), area).iloc[0]


def test_nearest_reading_before_the_scene_is_used():
    row = one_row(make_tidy(), "2024-03-02 10:04")
    assert row["temp_c"] == 10.0 + reading_index("2024-03-02 10:00")
    assert row["temp_dt_min"] == pytest.approx(-4.0)
    assert row["temp_c_reason"] in NO_REASON


def test_nearest_reading_after_the_scene_is_used_within_half_the_interval():
    row = one_row(make_tidy(), "2024-03-02 10:08")
    assert row["q_cfs"] == 100.0 + reading_index("2024-03-02 10:15")
    assert row["q_dt_min"] == pytest.approx(7.0)


def test_no_reading_beyond_half_the_interval_is_used():
    tidy = make_tidy(drop_between=("2024-03-02 10:00", "2024-03-02 10:45"))
    row = one_row(tidy, "2024-03-02 10:20")
    assert np.isnan(row["temp_c"])
    assert np.isnan(row["temp_dt_min"])
    assert row["temp_c_reason"] == SETTINGS["reasons"]["no_valid_reading"]


def test_a_reading_just_beyond_the_tolerance_is_rejected():
    tidy = make_tidy(drop_between=("2024-03-02 10:00", "2024-03-02 10:30"))
    row = one_row(tidy, "2024-03-02 10:08")
    assert np.isnan(row["temp_c"])
    row = one_row(tidy, "2024-03-02 10:07")
    assert row["temp_c"] == 10.0 + reading_index("2024-03-02 10:00")


def test_values_are_never_interpolated():
    tidy = make_tidy(drop_between=("2024-03-02 10:00", "2024-03-02 10:45"))
    row = one_row(tidy, "2024-03-02 10:05")
    assert row["temp_c"] == 10.0 + reading_index("2024-03-02 10:00")


def test_scene_before_the_series_start_is_coded():
    tidy = make_tidy(start=timestamp("2024-03-02 00:00"), periods=200)
    row = one_row(tidy, "2024-03-01 12:00")
    assert row["temp_c_reason"] == SETTINGS["reasons"]["before_series_start"]
    assert row["q_cfs_reason"] == SETTINGS["reasons"]["before_series_start"]
    assert row["log_q_spec_reason"] == SETTINGS["reasons"]["before_series_start"]


def test_the_24_hour_endpoint_before_the_series_start_is_coded_separately():
    row = one_row(make_tidy(), "2024-03-01 12:00")
    assert row["q_cfs"] == 100.0 + reading_index("2024-03-01 12:00")
    assert np.isnan(row["q_24h_cfs"])
    assert row["q_24h_cfs_reason"] == SETTINGS["reasons"]["before_series_start"]
    assert np.isnan(row["dlogq_24h"])
    assert row["dlogq_24h_reason"] == SETTINGS["reasons"]["before_series_start"]
    assert row["log_q_spec_reason"] in NO_REASON


def test_a_missing_series_gives_the_no_valid_reading_code():
    row = one_row(make_tidy(with_stage=False), "2024-03-02 10:04")
    assert np.isnan(row["stage_ft"])
    assert row["stage_ft_reason"] == SETTINGS["reasons"]["no_valid_reading"]


def test_an_empty_tidy_frame_gives_missing_values_with_codes():
    row = one_row(pd.DataFrame(), "2024-03-02 10:04")
    assert row[VALUE_COLUMNS].isna().all()
    assert row["temp_c_reason"] == SETTINGS["reasons"]["no_valid_reading"]


@pytest.mark.parametrize("discharge", [0.0, -3.0])
def test_a_discharge_not_above_zero_blocks_the_logs(discharge):
    values = np.full(PERIODS, 50.0)
    values[reading_index("2024-03-02 10:00")] = discharge
    row = one_row(make_tidy(discharge_values=values), "2024-03-02 10:03")
    assert row["q_cfs"] == discharge
    assert np.isnan(row["log_q_spec"])
    assert row["log_q_spec_reason"] == SETTINGS["reasons"]["q_not_positive"]
    assert np.isnan(row["dlogq_24h"])
    assert row["dlogq_24h_reason"] == SETTINGS["reasons"]["q_not_positive"]


def test_a_lagged_discharge_not_above_zero_blocks_only_the_change_term():
    values = np.full(PERIODS, 50.0)
    values[reading_index("2024-03-01 10:00")] = 0.0
    row = one_row(make_tidy(discharge_values=values), "2024-03-02 10:03")
    assert row["log_q_spec"] == pytest.approx(np.log10(50.0 / AREA))
    assert row["log_q_spec_reason"] in NO_REASON
    assert np.isnan(row["dlogq_24h"])
    assert row["dlogq_24h_reason"] == SETTINGS["reasons"]["q_not_positive"]
    assert row["q_24h_cfs"] == 0.0
    assert row["q_24h_cfs_reason"] in NO_REASON


def test_specific_discharge_and_change_follow_the_definitions():
    row = one_row(make_tidy(), "2024-03-03 10:03")
    q = 100.0 + reading_index("2024-03-03 10:00")
    q_before = 100.0 + reading_index("2024-03-02 10:00")
    assert row["drainage_area_sqmi"] == AREA
    assert row["log_q_spec"] == pytest.approx(np.log10(q / AREA))
    assert row["dlogq_24h"] == pytest.approx(np.log10(q) - np.log10(q_before))
    assert row["q_24h_dt_min"] == pytest.approx(-3.0)


def test_a_missing_drainage_area_is_coded_and_keeps_the_change_term():
    row = one_row(make_tidy(), "2024-03-03 10:03", area=float("nan"))
    assert np.isnan(row["drainage_area_sqmi"])
    assert np.isnan(row["log_q_spec"])
    assert row["log_q_spec_reason"] == SETTINGS["reasons"]["no_drainage_area"]
    assert not np.isnan(row["dlogq_24h"])


def modified_after(tidy: pd.DataFrame, codes: list[str], cutoff: pd.Timestamp) -> pd.DataFrame:
    changed = tidy.copy()
    mask = changed["parameter_code"].isin(codes) & (changed["datetime_utc"] > cutoff)
    changed.loc[mask, "value"] = changed.loc[mask, "value"] * 3.0 + 7.5
    assert mask.any()
    return changed


SCENE_STAMPS = ["2024-03-03 10:03", "2024-03-03 10:08", "2024-03-03 10:14", "2024-03-04 00:00"]


@pytest.mark.parametrize("stamp", SCENE_STAMPS)
def test_readings_after_the_tolerance_never_change_any_column(stamp):
    tidy = make_tidy()
    changed = modified_after(tidy, list(CODES.values()), timestamp(stamp) + tolerance())
    pd.testing.assert_frame_equal(
        features_for(tidy, scenes_at(stamp)), features_for(changed, scenes_at(stamp))
    )


@pytest.mark.parametrize("stamp", SCENE_STAMPS)
def test_readings_after_the_lagged_tolerance_never_change_the_24_hour_columns(stamp):
    lagged = timestamp(stamp) - pd.Timedelta(hours=24)
    tidy = make_tidy()
    changed = modified_after(tidy, [CODES["discharge"]], lagged + tolerance())
    columns = ["q_24h_cfs", "q_24h_dt_min", "q_24h_cfs_reason"]
    before = features_for(tidy, scenes_at(stamp))[columns]
    after = features_for(changed, scenes_at(stamp))[columns]
    pd.testing.assert_frame_equal(before, after)


def test_the_tolerance_test_can_fail_when_a_reading_inside_it_changes():
    stamp = "2024-03-03 10:08"
    tidy = make_tidy()
    inside = timestamp(stamp) + tolerance() - pd.Timedelta(minutes=1)
    changed = modified_after(tidy, [CODES["discharge"]], inside - pd.Timedelta(minutes=1))
    before = features_for(tidy, scenes_at(stamp))
    after = features_for(changed, scenes_at(stamp))
    assert before["q_cfs"].iloc[0] != after["q_cfs"].iloc[0]
    assert before["q_24h_cfs"].iloc[0] == after["q_24h_cfs"].iloc[0]


def test_the_lagged_endpoint_responds_to_a_reading_inside_its_tolerance():
    stamp = "2024-03-03 10:08"
    lagged = timestamp(stamp) - pd.Timedelta(hours=24)
    tidy = make_tidy()
    changed = modified_after(tidy, [CODES["discharge"]], lagged - pd.Timedelta(minutes=1))
    before = features_for(tidy, scenes_at(stamp))
    after = features_for(changed, scenes_at(stamp))
    assert before["q_24h_cfs"].iloc[0] != after["q_24h_cfs"].iloc[0]


def gate_rows() -> pd.DataFrame:
    rows = []
    for site in ("0001", "0002"):
        for position, day in enumerate(("2024-03-03", "2024-03-04")):
            for target in ("turbidity", "dissolved_oxygen"):
                rows.append(
                    {
                        "site_no": site,
                        "target": target,
                        "utc_date": timestamp(day),
                        "system_index": f"{site}_{position}",
                        "time_utc": timestamp(f"{day} 10:03"),
                        "site_layer": "core",
                        "value": 1.0,
                    }
                )
    return pd.DataFrame(rows)


def features_for_gate(gate: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for site in sorted(gate["site_no"].unique()):
        parts.append(features_for(make_tidy(), covariates.scenes_of_site(gate, site)))
    return pd.concat(parts, ignore_index=True)


def test_the_join_keeps_exactly_one_row_per_base_row():
    gate = gate_rows()
    joined = covariates.attach_features(gate, features_for_gate(gate), SETTINGS)
    assert len(joined) == len(gate)
    assert not joined.duplicated(SETTINGS["key"]).any()
    assert set(SETTINGS["key"]).issubset(joined.columns)
    assert joined["q_cfs"].notna().all()


def test_the_join_does_not_depend_on_the_input_order():
    gate = gate_rows()
    features = features_for_gate(gate)
    forward = covariates.attach_features(gate, features, SETTINGS)
    backward = covariates.attach_features(gate.iloc[::-1], features.iloc[::-1], SETTINGS)
    pd.testing.assert_frame_equal(forward, backward)


def test_duplicate_feature_rows_are_refused():
    gate = gate_rows()
    features = features_for_gate(gate)
    with pytest.raises(audit.JoinError):
        covariates.attach_features(gate, pd.concat([features, features.iloc[:1]]), SETTINGS)


def test_a_base_row_without_features_is_refused():
    gate = gate_rows()
    features = features_for_gate(gate)
    with pytest.raises(audit.JoinError):
        covariates.attach_features(gate, features.iloc[1:], SETTINGS)


def test_duplicate_base_keys_are_refused():
    gate = gate_rows()
    with pytest.raises(audit.JoinError):
        covariates.attach_features(
            pd.concat([gate, gate.iloc[:1]]), features_for_gate(gate), SETTINGS
        )


def test_the_same_inputs_give_the_same_table():
    gate = gate_rows()
    first = covariates.attach_features(gate, features_for_gate(gate), SETTINGS)
    second = covariates.attach_features(gate, features_for_gate(gate), SETTINGS)
    pd.testing.assert_frame_equal(first, second)


def test_scene_times_that_disagree_for_one_identifier_are_refused():
    gate = gate_rows()
    gate.loc[0, "time_utc"] = timestamp("2024-03-03 11:00")
    with pytest.raises(audit.JoinError):
        covariates.scenes_of_site(gate, "0001")


def turbidity_rows(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"target": "turbidity", "value": values})


@pytest.mark.parametrize("bad", [0.0, -0.5])
def test_the_guard_stops_on_a_turbidity_value_not_above_zero(bad):
    with pytest.raises(covariates.GuardError):
        covariates.assert_turbidity_positive(turbidity_rows([1.0, bad]), AUDIT)


def test_the_guard_accepts_positive_turbidity_and_ignores_other_targets():
    frame = pd.concat(
        [
            turbidity_rows([0.2, 3.0]),
            pd.DataFrame({"target": "fchl", "value": [0.0, -1.0]}),
        ]
    )
    covariates.assert_turbidity_positive(frame, AUDIT)


def site_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"site_no": ["01", "02", "03"], "site_layer": ["core", "core", "extended_caveat"]}
    )


def test_a_core_station_without_drainage_area_stops_the_run():
    sites = {"01": {"drainage_area_sqmi": 10.0}, "02": {}, "03": {"drainage_area_sqmi": 5.0}}
    with pytest.raises(covariates.DrainageAreaError):
        covariates.drainage_areas(sites, site_frame(), "core")


def test_an_extended_station_without_drainage_area_is_left_missing():
    sites = {"01": {"drainage_area_sqmi": 10.0}, "02": {"drainage_area_sqmi": 2.0}, "03": {}}
    areas = covariates.drainage_areas(sites, site_frame(), "core")
    assert areas["01"] == 10.0
    assert np.isnan(areas["03"])


def test_only_site_year_files_up_to_the_last_year_are_opened(tmp_path):
    folder = tmp_path / "tidy" / "0001"
    folder.mkdir(parents=True)
    kept = pd.concat(
        [
            tidy_series(["2024-12-31 10:00"], code=CODES["discharge"], site="0001"),
            tidy_series(["2024-12-31 10:00"], code="63680", site="0001"),
        ]
    )
    kept.to_parquet(folder / "0001_2024.parquet", index=False)
    (folder / "0001_2025.parquet").write_bytes(b"not a parquet file")
    (folder / "0001_2026.parquet").write_bytes(b"not a parquet file")
    tidy, paths = covariates.read_site_series(tmp_path, "0001", SETTINGS, AUDIT)
    assert [path.name for path in paths] == ["0001_2024.parquet"]
    assert set(tidy["parameter_code"]) == {CODES["discharge"]}


def test_a_timestamp_after_the_allowed_period_stops_the_read(tmp_path):
    folder = tmp_path / "tidy" / "0001"
    folder.mkdir(parents=True)
    late = tidy_series(["2025-01-01 00:15"], code=CODES["discharge"], site="0001")
    late.to_parquet(folder / "0001_2024.parquet", index=False)
    with pytest.raises(audit.DateRangeError):
        covariates.read_site_series(tmp_path, "0001", SETTINGS, AUDIT)


def test_a_site_without_files_gives_an_empty_frame(tmp_path):
    tidy, paths = covariates.read_site_series(tmp_path, "0009", SETTINGS, AUDIT)
    assert tidy.empty
    assert paths == []
