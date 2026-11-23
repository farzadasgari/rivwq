import pandas as pd
import pytest

from rivwq.validation import sensitivity_scoring_guards as ssg
from tests import support_runner as support
from tests import support_sensitivity_scoring as sss

FLAGGED_ROWS = 3


@pytest.fixture(scope="module")
def flagged_sources(tmp_path_factory):
    tables = support.synthetic_tables(flagged_full_rows=FLAGGED_ROWS)
    return support.write_synthetic_sources(tmp_path_factory.mktemp("flagged"), tables)


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sss.shared_runs(tmp_path_factory, model_sources)


def test_no_flagged_full_rows_means_the_scenario_equals_the_headline(model_sources):
    result = ssg.check_dn_flag(model_sources, sss.inputs(), sss.config())
    assert result["flagged_full_rows"] == {"turbidity": 0, "dissolved_oxygen": 0}
    assert result["equals_headline"] is True


def test_flagged_full_rows_are_counted_and_refused(flagged_sources):
    shared_scenes = FLAGGED_ROWS
    counts = ssg.dn_flag_counts(flagged_sources, sss.inputs(), sss.config())
    assert counts == {"turbidity": FLAGGED_ROWS, "dissolved_oxygen": shared_scenes}
    with pytest.raises(ssg.DnFlagError, match="no longer equals the headline"):
        ssg.check_dn_flag(flagged_sources, sss.inputs(), sss.config())


def test_the_dn_flag_count_reads_feature_columns_only(flagged_sources, monkeypatch):
    columns_read = []
    original = pd.read_parquet

    def recording(path, *args, **kwargs):
        columns_read.append(kwargs.get("columns"))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", recording)
    ssg.dn_flag_counts(flagged_sources, sss.inputs(), sss.config())
    targets = set(sss.runner()["target_value_columns"])
    assert columns_read
    for columns in columns_read:
        assert columns is None or not targets & set(columns)


def test_a_real_run_with_flagged_full_rows_stops_before_any_output(runs, flagged_sources, tmp_path):
    flagged = sss.SyntheticRuns(
        runs.root, runs.models_run_dir, runs.labels, runs.config, flagged_sources
    )
    out_dir = tmp_path / "out"
    with pytest.raises(ssg.DnFlagError):
        sss.score(flagged, out_dir)
    assert not out_dir.exists()


def test_the_config_records_the_dn_flag_scenario_as_a_guard_without_units():
    rule = sss.config()["dn_flag_exclusion"]
    assert rule["units"] == 0
    assert rule["refuse_when_flagged_full_rows_above"] == 0
    assert rule["target_values_read"] is False
    plan = {unit.scenario for unit in sss.models_units()}
    assert "dn_flag_exclusion" not in plan
