import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from rivwq.validation import covariates_overpass as cov
from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_job as oj
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_sealed_build as osb
from rivwq.validation import oot_test_rows as otr
from rivwq.validation import rating_baseline as rb
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import FLOOR, REFIT_ONLY
from tests import support_oot_inputs as soi
from tests import support_out_of_time as sot

CONFIG = sot.config()


def tiny_paths(root, table=None) -> ol.RunPaths:
    sealed = sot.write_sealed_inputs(root, table)
    allow_path = root / "allow.yaml"
    allow_path.write_text(yaml.safe_dump({"allowed": sealed["allowed"]}), encoding="utf-8")
    other = root / "unused"
    return ol.RunPaths(
        root,
        other,
        allow_path,
        root,
        other,
        other,
        root / "usgs" / "tidy",
        other,
        other,
        other,
        other,
        root / "ledgers",
        root / "out",
        other,
    )


def tiny_permit(paths: ol.RunPaths) -> oal.SealedPermit:
    ledger = paths.ledger_dir / "ledger.json"
    digest = ol.write_ledger(ledger, {"run": "tiny"})
    return oal.SealedPermit(ledger, digest, ol.allow_list(paths).config_sha256())


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    paths = tiny_paths(tmp_path_factory.mktemp("tiny_rows"))
    return otr.build_sealed(paths, CONFIG, sot.inputs(), tiny_permit(paths))


def test_tiny_tables_give_the_known_rows_per_target_and_year(built):
    for target in sot.TARGETS:
        frame = built["frames"][target]
        assert len(frame) == 27
        assert frame[sp.YEAR].value_counts().to_dict() == {2025: 21, 2026: 6}
        stages = built["record"]["stages"][target]
        assert stages["universe_rows"] == 28
        assert stages["rows_with_all_covariates"] == 27
        assert stages["full_rows"] == 27
    assert built["record"]["sealed_rows_per_target"] == {
        target: 28 for target in sorted(sot.TARGETS)
    }
    assert built["record"]["turbidity_rows_checked_positive"] == 28


def test_test_rows_hold_ids_observed_values_and_every_feature(built):
    frame = built["frames"]["turbidity"]
    names = otr.feature_columns(sot.inputs(), CONFIG)
    assert set(names) <= set(frame.columns)
    assert frame[names].notna().all().all()
    expected = np.log10(frame[otr.OBSERVED_RAW].to_numpy())
    assert np.allclose(frame[otr.OBSERVED].to_numpy(), expected)
    do = built["frames"]["dissolved_oxygen"]
    assert np.array_equal(do[otr.OBSERVED].to_numpy(), do[otr.OBSERVED_RAW].to_numpy())
    assert frame["spacecraft"].value_counts().to_dict() == {"S2A": 10, "S2B": 9, "S2C": 8}


def test_dn_flag_and_offset_check_are_recorded_without_a_stop(built):
    record = built["record"]
    assert record["dn_flag_rows_in_full_rows"] == {target: 1 for target in sot.TARGETS}
    assert record["offset_check"]["status"] == "not computable"
    assert record["offset_check"]["stop_decision"] is None


def test_counts_per_scenario_spacecraft_and_small_groups(built):
    counts = otr.frame_counts(built["frames"], CONFIG, CONFIG["min_rows"])
    entry = counts["turbidity"]
    assert entry["rows_per_scenario"] == {
        "all_data_with_provisional_labels": 27,
        "approved_only": 17,
        "without_high_provisional_stations": 27,
    }
    assert entry["spacecraft_per_scenario"]["approved_only"] == {"S2B": 9, "S2C": 8}
    assert entry["groups_below_min_rows_per_scenario"]["approved_only"] == ["kansas"]
    assert entry["missing_approval_per_scenario"]["all_data_with_provisional_labels"] == 0


def test_missing_approval_is_counted_per_scenario(built):
    frames = {"turbidity": built["frames"]["turbidity"].copy()}
    frames["turbidity"]["approval"] = frames["turbidity"]["approval"].astype(object)
    approved_lost = int((frames["turbidity"].loc[[1, 2], "approval"] == "approved").sum())
    frames["turbidity"].loc[[1, 2], "approval"] = None
    counts = otr.frame_counts(frames, CONFIG, CONFIG["min_rows"])["turbidity"]
    assert counts["missing_approval_per_scenario"] == {
        "all_data_with_provisional_labels": 2,
        "approved_only": 0,
        "without_high_provisional_stations": 2,
    }
    assert counts["rows_per_scenario"]["approved_only"] == 17 - approved_lost


def test_zero_turbidity_stops_before_any_feature_is_built(tmp_path):
    table = sot.sealed_table()
    table.loc[(table["target"] == "turbidity").idxmax(), "value"] = 0.0
    paths = tiny_paths(tmp_path, table)
    with pytest.raises(cov.GuardError, match="zero or negative"):
        otr.build_sealed(paths, CONFIG, sot.inputs(), tiny_permit(paths))


def test_rows_at_stations_without_allow_listed_files_stop(tmp_path):
    config = copy.deepcopy(CONFIG)
    config["inputs"]["tidy_entries"] = [
        entry for entry in config["inputs"]["tidy_entries"] if soi.SITES[0] not in entry["path"]
    ]
    paths = tiny_paths(tmp_path)
    with pytest.raises(otr.StationListError):
        otr.build_sealed(paths, config, sot.inputs(), tiny_permit(paths))


def test_covariates_by_station_equal_the_all_station_build(tmp_path):
    paths = tiny_paths(tmp_path)
    permit = tiny_permit(paths)
    allow = ol.allow_list(paths)
    inputs = sot.inputs()
    rows, _ = osb.sealed_rows(
        allow, permit, ol.sealed_table_path(paths), inputs["settings"], inputs["sites"]
    )
    scoped = otr.scoped_rows(rows, inputs)
    ours, _ = otr.covariates_by_station(scoped, paths, CONFIG, inputs, allow, permit)
    series = {}
    for site_no in soi.SITES:
        files = otr.series_files(paths, CONFIG, soi.COVARIATES, site_no)
        series[site_no], _ = osb.sealed_site_series(
            files, allow, permit, soi.COVARIATES, inputs["runner"], inputs["settings"]
        )
    areas = cov.drainage_areas(inputs["sites"], scoped, soi.AUDIT["core_layer"])
    together = osb.covariate_features(
        scoped, series, areas, soi.COVARIATES, soi.AUDIT, soi.MATCHING, soi.QC
    )
    pd.testing.assert_frame_equal(ours, together)


def coefficient_frame() -> pd.DataFrame:
    config = rb.load_config()
    columns = config["columns"]["coefficients"]
    rows = []
    for option in ("A", "B"):
        record = {name: "" for name in columns}
        record.update(
            {
                "target": "turbidity",
                "option": option,
                "site_no": soi.SITES[0],
                "status": "fitted",
                "intercept": "1.0",
                "slope_log_q_spec": "2.0",
                "x_min": "0.0",
                "x_max": "1.0",
            }
        )
        for name in config["harmonics"]:
            record[f"coef_{name}"] = "0.5" if option == "B" else ""
        rows.append(record)
    return pd.DataFrame(rows, columns=columns)


def rating_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            sp.ROW_INDEX: [0, 1, 2],
            sp.SITE: [soi.SITES[0], soi.SITES[0], soi.SITES[1]],
            "log_q_spec": [0.5, 1.5, 0.5],
            "doy_sin_1": [1.0, 0.0, 0.0],
            "doy_cos_1": [0.0, 0.0, 0.0],
            "doy_sin_2": [0.0, 0.0, 0.0],
            "doy_cos_2": [0.0, 0.0, 0.0],
        }
    )


def test_rating_predictions_extrapolated_flags_and_no_rating():
    config = rb.load_config()
    tables = {option: rb.RatingTable(coefficient_frame(), config) for option in ("A", "B")}
    ratings = otr.rating_predictions({"turbidity": rating_frame()}, tables, CONFIG)
    a = ratings[ratings["option"] == "A"].reset_index(drop=True)
    assert a["prediction"].iloc[:2].tolist() == [2.0, 4.0]
    assert a["extrapolated"].iloc[:2].tolist() == [False, True]
    assert a["rating_status"].tolist() == ["rated", "rated", "no rating"]
    assert np.isnan(a["prediction"].iloc[2])
    assert pd.isna(a["extrapolated"].iloc[2])
    b = ratings[ratings["option"] == "B"].reset_index(drop=True)
    assert b["prediction"].iloc[0] == 2.0 + 0.5
    counts = otr.rating_counts(ratings)["turbidity"]["A"]
    assert counts["rows_without_rating"] == 1
    assert counts["stations_without_rating"] == [soi.SITES[1]]
    assert counts["per_station"][soi.SITES[0]] == {"rated_rows": 2, "extrapolated_share": 0.5}


def test_rating_files_with_another_hash_are_refused(tmp_path):
    folder = tmp_path / "rating"
    folder.mkdir()
    for name in ("coefficients_A.csv", "coefficients_B.csv"):
        coefficient_frame().to_csv(folder / name, index=False)
    with pytest.raises(otr.TestRowsError, match="differs from the sha256"):
        otr.rating_tables(
            folder, CONFIG, {"coefficients_A.csv": "0" * 64, "coefficients_B.csv": "0" * 64}
        )


def test_plan_has_36_refits_and_6_floors_on_the_frozen_units():
    units, data_units, sources = oj.plan_units(sot.inputs(), CONFIG)
    refits = [unit for unit in units if unit.kind == REFIT_ONLY]
    floors = [unit for unit in units if unit.kind == FLOOR]
    assert (len(refits), len(floors)) == (36, 6)
    assert all(unit.fits == 5 and unit.depends_on is None for unit in refits)
    assert {data_units[unit.unit_id].unit_id for unit in refits} == set(sources.values())
    assert len(set(sources.values())) == 36
    assert all(data_units[unit.unit_id].scenario == "frozen" for unit in units)
    harmonic = [unit for unit in floors if unit.feature_set == "S"]
    assert len(harmonic) == 3
    assert all(data_units[unit.unit_id].feature_set == "S" for unit in harmonic)
