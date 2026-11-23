import hashlib
import json
import pathlib
import re
import sys

import pandas as pd
import pyarrow.parquet as pq
import pytest

from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import ladder_scoring_inputs as lsi
from rivwq.validation import runner_engine as engine
from rivwq.validation import sensitivity_scoring_guards as ssg
from rivwq.validation.runner_jobs import json_bytes
from tests import support_sensitivity_scoring as sss

ALLOWED_TEXT_READS = {
    "_done.json",
    "summary.json",
    "plan.csv",
    "progress.json",
    "run_manifest.json",
}
RUN_FILES = {"plan.csv", "progress.json", "run_manifest.json", "_done.json", "failures.jsonl"}
OPENED: list[str] = []
RECORDING: list[bool] = []


def record_open(event, args):
    if RECORDING and event == "open" and isinstance(args[0], str | pathlib.Path):
        OPENED.append(str(args[0]))


sys.addaudithook(record_open)


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sss.shared_runs(tmp_path_factory, model_sources)


@pytest.fixture
def copy(runs, tmp_path):
    return sss.copied_runs(runs, tmp_path / "copy")


def independent_digest(runs) -> str:
    lines = []
    for name in ssg.GROUPS:
        for unit in sss.groups()[name]:
            unit_dir = engine.unit_directory(runs.models_run_dir, sss.runner(), unit.unit_id)
            marker = json.loads((unit_dir / "_done.json").read_text(encoding="utf-8"))
            for file in marker["files"]:
                digest = hashlib.sha256((unit_dir / file).read_bytes()).hexdigest()
                lines.append(f"{unit.unit_id} {file} {digest}")
    text = "".join(f"{line}\n" for line in sorted(lines))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_check_only_counts_every_needed_unit_and_file(runs):
    summary = sss.check_only(runs)
    assert summary["units"] == {
        ssg.SENSITIVITY: 2400,
        ssg.HEADLINE_REFIT: 288,
        ssg.FROZEN_BO: 12,
        ssg.FCHL_REFIT: 132,
        ssg.FCHL_FLOOR: 22,
    }
    assert summary["per_target"][ssg.SENSITIVITY] == {"turbidity": 1220, "dissolved_oxygen": 1180}
    assert summary["files_hashed"] == {
        ssg.SENSITIVITY: 4800,
        ssg.HEADLINE_REFIT: 576,
        ssg.FROZEN_BO: 36,
        ssg.FCHL_REFIT: 264,
        ssg.FCHL_FLOOR: 44,
    }
    assert summary["digest_files"] == 5720
    assert summary["per_scenario"]["with_stations_09180500"] == {
        "dissolved_oxygen": {"random_forest": 72, "hist_gradient_boosting": 72}
    }
    assert summary["rows"]["set_totals_checked"] == 196


def test_digest_is_the_sha256_of_the_sorted_unit_file_hash_lines(runs):
    assert sss.check_only(runs)["digest"] == independent_digest(runs)


def test_digest_is_stable_between_runs_and_copies(runs, copy):
    assert sss.check_only(runs)["digest"] == sss.check_only(copy)["digest"]


def test_digest_changes_when_one_byte_changes_in_a_consistent_copy(runs, copy):
    unit = sss.groups()[ssg.SENSITIVITY][10]
    sss.flip_last_byte(sss.unit_file(copy.models_run_dir, unit.unit_id, "predictions.parquet"))
    sss.rewrite_marker(copy.models_run_dir, unit.unit_id)
    assert sss.check_only(copy)["digest"] != sss.check_only(runs)["digest"]


@pytest.mark.parametrize("group", ssg.GROUPS)
def test_one_changed_byte_without_its_marker_stops_the_check(copy, group):
    unit = sss.groups()[group][0]
    name = "best_hyperparameters.json" if group == ssg.FROZEN_BO else "predictions.parquet"
    sss.flip_last_byte(sss.unit_file(copy.models_run_dir, unit.unit_id, name))
    with pytest.raises(lsg.MarkerError, match="differs from its marker hash"):
        sss.check_only(copy)


def test_a_missing_marker_stops_the_check(copy):
    unit = sss.groups()[ssg.FCHL_FLOOR][3]
    sss.unit_file(copy.models_run_dir, unit.unit_id, "_done.json").unlink()
    with pytest.raises(lsg.MarkerError, match="done marker"):
        sss.check_only(copy)


def edit_summary(run_dir, unit_id, change):
    path = sss.unit_file(run_dir, unit_id, "summary.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_bytes(json_bytes(payload))
    sss.rewrite_marker(run_dir, unit_id)


@pytest.mark.parametrize("group", [ssg.SENSITIVITY, ssg.HEADLINE_REFIT, ssg.FCHL_FLOOR])
def test_rows_that_do_not_add_up_stop_the_check(copy, group):
    unit = sss.groups()[group][0]
    edit_summary(
        copy.models_run_dir, unit.unit_id, lambda p: p.update(test_rows=p["test_rows"] - 1)
    )
    with pytest.raises(ssg.RowCountError, match="row count problems") as error:
        sss.check_only(copy)
    assert unit.unit_id in str(error.value)


def test_variant_rows_that_differ_from_the_headline_fold_stop_the_check(copy):
    units = [unit for unit in sss.groups()[ssg.SENSITIVITY] if unit.scenario == "ablations"]
    target = units[0].target
    folds = sorted({unit.fold for unit in units if unit.target == target})[:2]
    for unit in units:
        if unit.target == target and unit.fold in folds:
            shift = 1 if unit.fold == folds[0] else -1
            edit_summary(
                copy.models_run_dir,
                unit.unit_id,
                lambda p, shift=shift: p.update(test_rows=p["test_rows"] + shift),
            )
    with pytest.raises(ssg.RowCountError, match="differ from the headline fold"):
        sss.check_only(copy)


def test_frozen_rows_used_that_differ_from_the_config_stop_the_check(copy):
    unit = sss.groups()[ssg.FROZEN_BO][0]
    edit_summary(copy.models_run_dir, unit.unit_id, lambda p: p.update(rows_used=1))
    with pytest.raises(ssg.RowCountError, match="rows_used"):
        sss.check_only(copy)


def test_seeds_other_than_zero_to_four_stop_the_check(copy):
    unit = sss.groups()[ssg.SENSITIVITY][3]
    edit_summary(copy.models_run_dir, unit.unit_id, lambda p: p.update(seeds=[0, 1, 2, 3]))
    with pytest.raises(ssg.RowCountError, match="seeds"):
        sss.check_only(copy)


def test_an_unfinished_models_run_stops_the_check(copy):
    path = copy.models_run_dir / "progress.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["units_failed"] = 1
    path.write_bytes(json_bytes(payload))
    with pytest.raises(lsg.RunStatusError, match="units_failed"):
        sss.check_only(copy)


def test_unit_counts_that_differ_from_the_config_stop_the_check(copy):
    copy.config["expected_units"]["sensitivity"]["total"] = 2256
    with pytest.raises(ssg.UnitCountError, match="2400 units, config expects 2256"):
        sss.check_only(copy)


def test_check_only_writes_nothing(runs):
    before = sss.listing(runs.root)
    sss.check_only(runs)
    assert sss.listing(runs.root) == before


def refuse(*args, **kwargs):
    raise AssertionError("prediction content was read")


def test_check_only_opens_no_prediction_content_and_reads_only_allowed_text(runs, monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", refuse)
    monkeypatch.setattr(pq, "read_table", refuse)
    monkeypatch.setattr(pq, "ParquetFile", refuse)
    read = []
    original_text = pathlib.Path.read_text
    original_bytes = pathlib.Path.read_bytes
    original_csv = pd.read_csv

    def read_text(self, *args, **kwargs):
        read.append(self.name)
        return original_text(self, *args, **kwargs)

    def read_bytes(self, *args, **kwargs):
        read.append(self.name)
        return original_bytes(self, *args, **kwargs)

    def read_csv(path, *args, **kwargs):
        read.append(pathlib.Path(path).name)
        return original_csv(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(pathlib.Path, "read_bytes", read_bytes)
    monkeypatch.setattr(pd, "read_csv", read_csv)
    summary = sss.check_only(runs)
    assert summary["units"][ssg.SENSITIVITY] == 2400
    assert set(read) <= ALLOWED_TEXT_READS


def test_check_lines_print_counts_and_the_digest_only(runs):
    summary = sss.check_only(runs)
    text = "\n".join(ssg.check_lines(summary))
    assert f"digest {summary['digest']} over 5720 files" in text
    assert "OK scenario sensitivity_r0: dissolved_oxygen 44, turbidity 52" in text
    assert "no prediction content read, no score, no file written" in text
    assert not re.search(r"\d\.\d", text)


def run_unit_files(paths: list[str], run_dir: pathlib.Path) -> set[str]:
    units = str(run_dir / "units")
    return {
        path
        for path in paths
        if path.startswith(units) and pathlib.Path(path).name not in RUN_FILES
    }


def test_files_hashed_by_check_only_equal_the_unit_files_the_scoring_reads(
    runs, tmp_path, monkeypatch
):
    hashed = set(sss.check_only(runs)["hashed_paths"])
    predictions = []
    original = lsi.read_predictions

    def recording(run_dir, unit, inputs):
        predictions.append(str(lsi.sinp.predictions_path(run_dir, unit, inputs["runner"])))
        return original(run_dir, unit, inputs)

    monkeypatch.setattr(lsi, "read_predictions", recording)
    OPENED.clear()
    RECORDING.append(True)
    try:
        sss.score(runs, tmp_path / "out")
    finally:
        RECORDING.clear()
    read = run_unit_files(OPENED + predictions, runs.models_run_dir)
    assert read == hashed
    assert len(hashed) == 5720
