import numpy as np
import pandas as pd
import pytest

from rivwq.validation import covariates_overpass as cov
from rivwq.validation import oot_config as oc
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_run as orun
from rivwq.validation import rating_baseline_run as rbr
from rivwq.validation import runner_model_data as md
from rivwq.validation import splits as sp
from tests import support_out_of_time as sot

CONFIG = sot.config()
REPO = sot.REPO_ROOT
PATHS = ol.configured_paths(REPO, CONFIG)
RULES = sot.inputs()["runner"]["forbidden_inputs"]


@pytest.fixture(autouse=True)
def needs_data():
    if not PATHS.sibling_table.is_file():
        pytest.skip("the 2018-2024 matched table is not on this computer")


def test_sibling_table_has_the_columns_and_types_the_job_reads():
    found = orun.schema_check(PATHS.sibling_table, CONFIG, RULES)
    assert set(found) == set(CONFIG["inputs"]["schema_columns"])


def test_sibling_metadata_has_known_spacecraft_and_approval_values():
    columns = [CONFIG["inputs"]["spacecraft_column"], "approval"]
    with md.guarded_reads(sot.inputs()):
        frame = pd.read_parquet(PATHS.sibling_table, columns=columns)
    assert set(frame["spacecraft"].dropna()) <= set(CONFIG["inputs"]["spacecraft_values"])
    allowed = {"approved", "provisional"}
    assert set(frame["approval"].dropna()) <= allowed


def test_2018_2024_target_values_are_all_finite_through_the_runner_loader():
    inputs = sot.inputs()
    sources = rbr.real_sources(REPO, orun.splits_dir(REPO, CONFIG), inputs)
    metadata = sp.read_metadata(sources.modelling_table, inputs["settings"])
    values = md.read_target_values(sources, inputs, metadata)
    assert len(values) == len(metadata)
    assert bool(np.isfinite(values.to_numpy()).all())


def test_every_allow_listed_out_of_time_file_exists_by_its_exact_path():
    missing = [
        entry["path"] for entry in ol.allowed_entries(PATHS) if not entry["absolute"].is_file()
    ]
    assert missing == []
    assert len(ol.allowed_entries(PATHS)) == 85


def test_plain_usgs_files_exist_for_every_station():
    plain = ol.plain_usgs_files(PATHS, CONFIG, cov.load_config())
    stations = {path.parent.name for path in plain}
    assert stations == set(oc.stations(CONFIG))


@pytest.mark.parametrize("mode", [oc.FINAL, oc.REHEARSAL])
def test_rating_files_have_the_config_sha256(mode):
    if not PATHS.rating_final_dir.is_dir():
        pytest.skip("rating folders are not on this computer")
    found = ol.rating_hashes(PATHS, oc.expectations(CONFIG), mode)
    assert found == CONFIG["rating"][mode]["sha256"]
