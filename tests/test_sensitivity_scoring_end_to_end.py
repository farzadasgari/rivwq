import json

import pandas as pd
import pytest

from rivwq.validation import sensitivity_scoring as ss
from rivwq.validation import sensitivity_scoring_guards as ssg
from tests import support_sensitivity_scoring as sss

STATUS = "sensitivity, scoring rule written after the headline and ladder results were read"


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sss.shared_runs(tmp_path_factory, model_sources)


@pytest.fixture(scope="module")
def scored(runs, tmp_path_factory):
    return sss.shared_score(runs, tmp_path_factory)


def read(out_dir, name: str) -> pd.DataFrame:
    return pd.read_csv(out_dir / sss.config()["outputs"][name])


def test_every_configured_output_is_written_and_nothing_else(scored):
    out_dir, result = scored
    names = sorted(path.name for path in out_dir.iterdir())
    assert names == sorted(sss.config()["outputs"].values())
    assert [path.name for path in result["written"]] == list(sss.config()["outputs"].values())


def test_every_table_carries_the_status_words(scored):
    out_dir, _ = scored
    for name in sss.config()["outputs"]:
        if name == "provenance":
            continue
        table = read(out_dir, name)
        assert len(table) > 0, name
        assert set(table["status"]) == {STATUS}, name


def test_every_scenario_target_and_learner_is_scored(scored):
    out_dir, _ = scored
    comparisons = read(out_dir, ss.COMPARISONS)
    expected = {
        (name, target)
        for name, item in sss.config()["scenarios"].items()
        for target in item["targets"]
    }
    assert set(zip(comparisons["scenario"], comparisons["target"], strict=True)) == expected
    assert set(comparisons["learner"]) == set(sss.config()["learners"])
    outcomes = read(out_dir, ss.RULE_OUTCOMES)
    assert len(outcomes) == 15
    assert set(outcomes["scenario"]) == set(ss.scenario_names(sss.config(), ss.SPLIT)) | {
        "sensitivity_r0"
    }
    assert "label" not in outcomes.columns


def test_groupings_use_their_own_group_column_and_colorado_is_flagged(scored):
    out_dir, _ = scored
    scores = read(out_dir, ss.GROUP_SCORES)
    columns = scores.groupby("scenario")["group_column"].unique().to_dict()
    assert list(columns["grouping_river_only"]) == ["river_group"]
    assert list(columns["grouping_basin_only"]) == ["basin_group"]
    colorado = scores[(scores["scenario"] == "with_stations_09180500")]
    flags = colorado.groupby("group")["hyperparameters"].unique().to_dict()
    assert list(flags["colorado"]) == [ss.FROZEN_HYPERPARAMETERS]
    assert all(
        list(value) == [ss.HEADLINE_HYPERPARAMETERS]
        for name, value in flags.items()
        if name != "colorado"
    )


def test_quarter_blocks_regimes_and_fchl_are_written(scored):
    out_dir, _ = scored
    quarters = read(out_dir, ss.QUARTER_BLOCK_INTERVALS)
    assert set(quarters["target"]) == {"turbidity", "dissolved_oxygen"}
    assert set(quarters["block_rule"]) == {"calendar_quarters"}
    regimes = read(out_dir, "regimes")
    assert sorted(regimes["side"].unique()) == ["above", "below"]
    assert set(regimes["target"]) == {"turbidity"}
    fchl = read(out_dir, "fchl_results")
    assert set(fchl["scheme"]) == {"leave_one_station_out", "leave_year_out"}
    assert fchl["label"].isna().all()


def test_provenance_records_git_counts_labels_dn_flag_and_hashes(scored):
    out_dir, _ = scored
    record = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert record["status"] == STATUS
    assert set(record["git"]) >= {"head", "dirty"}
    assert record["unit_counts"][ssg.SENSITIVITY] == 2400
    assert record["models_run"]["units_total"] == 4114
    assert record["dn_flag_check"]["flagged_full_rows"] == {"turbidity": 0, "dissolved_oxygen": 0}
    assert record["labels_check"]["sha256"]
    assert sss.config()["release"]["config_path"] in record["config_sha256"]
    predictions = [path for path in record["inputs_sha256"] if path.endswith("predictions.parquet")]
    assert len(predictions) == 2400 + 288 + 132 + 22
    assert record["versions"]["python"]


def test_scoring_is_deterministic(runs, scored, tmp_path):
    out_dir, _ = scored
    again = tmp_path / "again"
    sss.score(runs, again)
    for name, file in sss.config()["outputs"].items():
        if name == "provenance":
            continue
        assert (again / file).read_bytes() == (out_dir / file).read_bytes(), name
    first = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    second = json.loads((again / "provenance.json").read_text(encoding="utf-8"))
    for record in (first, second):
        record.pop("created_at")
    assert first == second
