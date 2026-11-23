import copy

import pandas as pd
import pytest

from rivwq.validation import covariates_overpass as cov
from rivwq.validation import features as ft
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_sealed_build as osb
from rivwq.validation import runner_guards as guards
from rivwq.validation import splits as sp
from tests import support_oot_inputs as soi

CONFIG = oal.load_config()
SEALED_PATH = soi.REPO_ROOT / CONFIG["allowed"][0]["path"]
GEE_2025 = soi.REPO_ROOT / CONFIG["patterns"]["gee_tidy"]["path"].format(
    site_no="06888990", year=2025
)
USGS_2026 = soi.REPO_ROOT / CONFIG["patterns"]["usgs_tidy"]["path"].format(
    site_no="06888990", year=2026
)


@pytest.mark.parametrize("path", [SEALED_PATH, GEE_2025, USGS_2026])
def test_runner_guard_still_refuses_the_out_of_time_paths(path):
    rules = soi.inputs()["runner"]["forbidden_inputs"]
    with pytest.raises(guards.ForbiddenInputError):
        guards.assert_input_allowed(path, rules)


def test_runner_read_guard_still_refuses_a_file_with_the_out_of_time_name(tmp_path):
    path = soi.write_sealed_table(tmp_path)
    assert path.name == SEALED_PATH.name
    runner = soi.inputs()["runner"]
    with guards.ReadGuard(runner["forbidden_inputs"], runner["target_value_columns"], False):
        with pytest.raises(guards.ForbiddenInputError):
            pd.read_parquet(path, columns=["site_no"])


def test_band_reader_still_refuses_years_from_2025(tmp_path):
    settings = soi.settings()
    band = copy.deepcopy(soi.band_settings())
    band["last_year"] = 2025
    with pytest.raises(ft.FileYearError):
        ft.tidy_paths(tmp_path, ["06888990"], band, settings)
    paths = soi.write_band_files(tmp_path)
    with pytest.raises(ft.FileYearError):
        ft.read_scene_bands(paths, soi.band_settings(), settings)


def test_metadata_reader_still_refuses_rows_from_2025(tmp_path):
    path = soi.write_sealed_table(tmp_path)
    with pytest.raises(audit.DateRangeError):
        sp.read_metadata(path, soi.settings())


def test_covariate_reader_still_refuses_readings_after_2024(tmp_path):
    soi.write_usgs_files(tmp_path)
    with pytest.raises(audit.DateRangeError):
        cov.read_site_series(tmp_path / "usgs", soi.SITES[0], soi.COVARIATES, extended_audit())


def extended_audit() -> dict:
    settings = copy.deepcopy(soi.AUDIT)
    settings["last_year"] = 2026
    return settings


def test_sealed_rows_refuse_rows_before_2025(tmp_path):
    table = soi.sealed_table()
    table.loc[0, "utc_date"] = pd.Timestamp("2024-12-30")
    path = tmp_path / "rows.parquet"
    table.to_parquet(path, index=False)
    allow = soi.allow_list(tmp_path, [path])
    with pytest.raises(osb.SealedYearError, match="2024"):
        osb.sealed_rows(
            allow, soi.permit(allow, tmp_path), path, soi.settings(), soi.inputs()["sites"]
        )


def test_sealed_bands_refuse_a_2024_file(tmp_path):
    path = tmp_path / "06888990_2024.parquet"
    pd.DataFrame({"site_no": ["06888990"]}).to_parquet(path)
    allow = soi.allow_list(tmp_path, [path])
    with pytest.raises(osb.SealedYearError):
        osb.sealed_scene_bands(
            allow, soi.permit(allow, tmp_path), [path], soi.band_settings(), soi.settings()
        )


def test_series_refuse_a_2024_file_as_allowed_and_a_2025_file_as_plain(tmp_path):
    usgs = soi.write_usgs_files(tmp_path)
    paths = usgs[soi.SITES[0]]
    allow = soi.allow_list(tmp_path, paths)
    permit = soi.permit(allow, tmp_path)
    runner = soi.inputs()["runner"]
    early = [path for path in paths if path.name.endswith("2024.parquet")]
    late = [path for path in paths if path.name.endswith("2025.parquet")]
    with pytest.raises(osb.SealedYearError):
        osb.sealed_site_series(
            [osb.SeriesFile(early[0], True)], allow, permit, soi.COVARIATES, runner, soi.settings()
        )
    with pytest.raises(guards.ForbiddenInputError):
        osb.sealed_site_series(
            [osb.SeriesFile(late[0], False)], allow, permit, soi.COVARIATES, runner, soi.settings()
        )
