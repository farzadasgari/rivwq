import hashlib
import json
import pathlib
import re

import pandas as pd
import pyarrow.parquet as pq
import pytest

from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation import runner_engine as engine
from rivwq.validation.runner_jobs import json_bytes
from tests import support_ladder_scoring as sls

ALLOWED_TEXT_READS = {
    "_done.json",
    "summary.json",
    "plan.csv",
    "progress.json",
    "run_manifest.json",
}


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sls.shared_runs(tmp_path_factory, model_sources)


@pytest.fixture
def copy(runs, tmp_path):
    return sls.copied_runs(runs, tmp_path / "copy")


def independent_digest(runs) -> str:
    lines = []
    for group, folder in (
        (lsg.LADDER, runs.models_run_dir),
        (lsg.RUNG, runs.rung_run_dir),
        (lsg.FROZEN_BO, runs.models_run_dir),
    ):
        for unit in sls.groups()[group]:
            unit_dir = engine.unit_directory(folder, sls.runner(), unit.unit_id)
            marker = json.loads((unit_dir / "_done.json").read_text(encoding="utf-8"))
            for name in marker["files"]:
                digest = hashlib.sha256((unit_dir / name).read_bytes()).hexdigest()
                lines.append(f"{unit.unit_id} {name} {digest}")
    text = "".join(f"{line}\n" for line in sorted(lines))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_check_only_counts_every_needed_unit_and_file(runs):
    summary = sls.check_only(runs)
    assert summary["units"][lsg.LADDER] == 768
    assert summary["units"][lsg.RUNG] == 288
    assert summary["units"][lsg.FROZEN_BO] == 36
    assert summary["per_target"][lsg.LADDER] == {"turbidity": 384, "dissolved_oxygen": 384}
    assert summary["per_target"][lsg.RUNG] == {"turbidity": 156, "dissolved_oxygen": 132}
    assert summary["per_target"][lsg.FROZEN_BO] == {
        "turbidity": 12,
        "dissolved_oxygen": 12,
        "fchl": 12,
    }
    assert summary["files_hashed"] == {lsg.LADDER: 1536, lsg.RUNG: 576, lsg.FROZEN_BO: 108}
    assert summary["digest_files"] == 1536 + 576 + 108
    assert summary["rows"]["ladder_split_sums_checked"] == 144
    assert summary["rows"]["rung_folds_checked"] == 24


def test_digest_is_the_sha256_of_the_sorted_unit_file_hash_lines(runs):
    assert sls.check_only(runs)["digest"] == independent_digest(runs)


def test_digest_is_stable_between_runs_and_copies(runs, copy):
    assert sls.check_only(runs)["digest"] == sls.check_only(copy)["digest"]


def test_digest_changes_when_one_byte_changes_in_a_consistent_copy(runs, copy):
    unit = sls.groups()[lsg.LADDER][10]
    sls.flip_last_byte(sls.unit_file(copy.models_run_dir, unit.unit_id, "predictions.parquet"))
    sls.rewrite_marker(copy.models_run_dir, unit.unit_id)
    assert sls.check_only(copy)["digest"] != sls.check_only(runs)["digest"]


@pytest.mark.parametrize("group", [lsg.LADDER, lsg.RUNG, lsg.FROZEN_BO])
def test_one_changed_byte_without_its_marker_stops_the_check(copy, group):
    unit = sls.groups()[group][0]
    run_dir = copy.rung_run_dir if group == lsg.RUNG else copy.models_run_dir
    name = "best_hyperparameters.json" if group == lsg.FROZEN_BO else "predictions.parquet"
    sls.flip_last_byte(sls.unit_file(run_dir, unit.unit_id, name))
    with pytest.raises(lsg.MarkerError, match="differs from its marker hash"):
        sls.check_only(copy)


def test_a_missing_marker_stops_the_check(copy):
    unit = sls.groups()[lsg.RUNG][7]
    sls.unit_file(copy.rung_run_dir, unit.unit_id, "_done.json").unlink()
    with pytest.raises(lsg.MarkerError, match="done marker"):
        sls.check_only(copy)


def edit_summary(run_dir, unit_id, change):
    path = sls.unit_file(run_dir, unit_id, "summary.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_bytes(json_bytes(payload))
    sls.rewrite_marker(run_dir, unit_id)


def test_ladder_rows_that_do_not_add_up_stop_the_check(copy):
    unit = sls.groups()[lsg.LADDER][0]
    edit_summary(
        copy.models_run_dir, unit.unit_id, lambda p: p.update(test_rows=p["test_rows"] - 1)
    )
    with pytest.raises(lsg.RowCountError, match="row count problems") as error:
        sls.check_only(copy)
    assert unit.unit_id in str(error.value)


def test_rung_rows_that_differ_from_the_headline_refit_stop_the_check(copy):
    unit = sls.groups()[lsg.RUNG][0]
    edit_summary(copy.rung_run_dir, unit.unit_id, lambda p: p.update(test_rows=p["test_rows"] + 1))
    with pytest.raises(lsg.RowCountError, match="row count problems") as error:
        sls.check_only(copy)
    assert unit.unit_id in str(error.value)


def test_frozen_rows_used_that_differ_from_the_config_stop_the_check(copy):
    unit = sls.groups()[lsg.FROZEN_BO][0]
    edit_summary(copy.models_run_dir, unit.unit_id, lambda p: p.update(rows_used=1))
    with pytest.raises(lsg.RowCountError, match="rows_used"):
        sls.check_only(copy)


def test_seeds_other_than_zero_to_four_stop_the_check(copy):
    unit = sls.groups()[lsg.RUNG][3]
    edit_summary(copy.rung_run_dir, unit.unit_id, lambda p: p.update(seeds=[0, 1, 2, 3]))
    with pytest.raises(lsg.RowCountError, match="seeds"):
        sls.check_only(copy)


def test_an_unfinished_rung_run_stops_the_check(copy):
    path = copy.rung_run_dir / "progress.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["status"] = "running"
    path.write_bytes(json_bytes(payload))
    with pytest.raises(lsg.RunStatusError, match="status"):
        sls.check_only(copy)


def test_check_only_writes_nothing(runs):
    before = sls.listing(runs.root)
    sls.check_only(runs)
    assert sls.listing(runs.root) == before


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
    summary = sls.check_only(runs)
    assert summary["units"][lsg.LADDER] == 768
    assert set(read) <= ALLOWED_TEXT_READS


def test_check_lines_print_counts_and_the_digest_only(runs):
    summary = sls.check_only(runs)
    lines = lsg.check_lines(summary)
    text = "\n".join(lines)
    assert f"digest {summary['digest']} over 2220 files" in text
    assert "no prediction content read, no score, no file written" in text
    assert not re.search(r"\d\.\d", text)
