import json
import shutil

import pandas as pd
import pyarrow.parquet as pq
import pytest

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_guards as eg
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from tests import support_extension as sx

CONFIG = sx.config()
OOT_LINES = list(CONFIG["release"]["out_of_time_lines"])


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return sx.shared(tmp_path_factory)


@pytest.fixture
def own(synthetic, tmp_path):
    return sx.copied(synthetic, tmp_path / "copy")


def test_check_only_prints_counts_digest_and_the_tag_lines(synthetic):
    summary = ech.check_only(synthetic.context())
    lines = ech.check_lines(summary)
    text = "\n".join(lines)
    assert "OK headline_refit units: 122 (dissolved_oxygen 44, turbidity 78), 244 files" in text
    assert "OK headline_bo units: 96 (dissolved_oxygen 44, turbidity 52), 288 files" in text
    assert "OK leave_year_out units: 42 (turbidity 42), 84 files" in text
    assert "24 headline folds, 1064 inner folds and 7 year folds" in text
    assert "e2 48 units, 240 fits; e4 96 units, 1064 inner folds, 5320 fits" in text
    assert "OK split files: 5 match sha256sums.txt" in text
    assert "OK complete-case files: 2 match sha256sums.txt" in text
    assert "OK out-of-time run: finished, 1 sessions, mode final" in text
    assert lines[-1].startswith("check only: hashes and counts only")
    tag_lines = summary["tag_message_lines"]
    assert len(tag_lines) == len(ec.MESSAGE_KEYS)
    assert tag_lines == eg.tag_message_lines(CONFIG, summary["values"])
    assert all(summary["values"][key] for key in ec.MESSAGE_KEYS)


def test_check_only_prints_no_score(synthetic):
    text = "\n".join(ech.check_lines(ech.check_only(synthetic.context()))).lower()
    for word in ("skill", "delta", "gain", "coverage", "hit rate", "auc", "spearman", "mse"):
        assert word not in text


def test_check_only_writes_nothing_and_the_digest_is_stable(synthetic):
    before = sx.listing(synthetic.root)
    first = ech.check_only(synthetic.context())
    second = ech.check_only(synthetic.context())
    assert sx.listing(synthetic.root) == before
    assert first["digest"] == second["digest"]
    assert first["values"] == second["values"]


def source_name(source) -> str:
    return str(source.name) if hasattr(source, "read") else str(source)


def test_check_only_parses_no_prediction_file_and_no_target_value(synthetic, monkeypatch):
    reads = []
    originals = {
        "read_parquet": pd.read_parquet,
        "read_table": pq.read_table,
        "ParquetFile": pq.ParquetFile,
    }

    def recorder(name):
        def record(source, *args, **kwargs):
            reads.append((name, source_name(source), kwargs.get("columns")))
            return originals[name](source, *args, **kwargs)

        return record

    monkeypatch.setattr(pd, "read_parquet", recorder("read_parquet"))
    monkeypatch.setattr(pq, "read_table", recorder("read_table"))
    monkeypatch.setattr(pq, "ParquetFile", recorder("ParquetFile"))
    ech.check_only(synthetic.context())
    assert {name for name, _, _ in reads} >= {"read_parquet"}
    allowed = (str(synthetic.sources.splits_dir), str(synthetic.paths.features_dir))
    for name, path, columns in reads:
        assert path.startswith(allowed), (name, path)
        assert "predictions" not in path and "test_rows" not in path
        assert columns is not None, (name, path)
        assert not {"value", "prediction", "observed", "observed_raw"} & set(columns)


def test_a_direct_pyarrow_read_of_a_prediction_file_would_be_caught(synthetic, monkeypatch):
    reads = []
    original = pq.read_table

    def record(source, *args, **kwargs):
        reads.append(str(source))
        return original(source, *args, **kwargs)

    monkeypatch.setattr(pq, "read_table", record)
    unit = sx.groups()[ech.HEADLINE_REFIT][0]
    path = sx.unit_dir(synthetic.paths.models_run_dir, unit.unit_id) / "predictions.parquet"
    pq.read_table(path, columns=["prediction"])
    assert reads == [str(path)]


def test_check_only_needs_no_tag_and_no_clean_tree(own):
    (own.repo / "untracked.txt").write_text("x\n", encoding="utf-8")
    summary = ech.check_only(own.context())
    assert summary["git_dirty"] is True


def test_the_printed_lines_are_the_values_the_run_checks(own):
    values = ech.check_only(own.context())["values"]
    sx.tag(own.repo, values)
    release = eg.assert_tag(own.repo, CONFIG, values, OOT_LINES)
    assert release["values"] == values


def test_without_the_out_of_time_run_it_says_not_on_this_machine(own):
    shutil.rmtree(own.paths.oot_run_dir)
    summary = ech.check_only(own.context())
    assert summary["values"]["oot_checksums"] is None
    assert summary["values"]["oot_ledger"] is None
    text = "\n".join(ech.check_lines(summary))
    assert "out-of-time run: not on this machine" in text
    assert "out-of-time ledger sha256 not on this machine" in text


def rewrite_summary(synthetic, unit_id: str, change) -> None:
    folder = sx.unit_dir(synthetic.paths.models_run_dir, unit_id)
    summary_path = folder / sx.runner()["files"]["summary"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    change(summary)
    summary_path.write_bytes(json_bytes(summary))
    marker_path = folder / sx.runner()["files"]["done_marker"]
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["files"][summary_path.name] = sha256_bytes(summary_path.read_bytes())
    marker_path.write_bytes(json_bytes(marker))


def first_unit(group: str):
    return sx.groups()[group][0]


def test_a_changed_prediction_file_is_refused(own):
    unit = first_unit(ech.HEADLINE_REFIT)
    path = sx.unit_dir(own.paths.models_run_dir, unit.unit_id) / "predictions.parquet"
    sx.flip_last_byte(path)
    with pytest.raises(lsg.MarkerError, match="differs from its marker hash"):
        ech.check_only(own.context())


def test_a_missing_unit_is_refused(own):
    unit = first_unit(ech.HEADLINE_BO)
    shutil.rmtree(sx.unit_dir(own.paths.models_run_dir, unit.unit_id))
    with pytest.raises(lsg.MarkerError, match="done marker missing"):
        ech.check_only(own.context())


@pytest.mark.parametrize("group", ech.UNIT_GROUPS)
def test_summary_rows_that_differ_from_the_split_files_are_refused(own, group):
    unit = first_unit(group)
    key = "inner_fold_rows" if group == ech.HEADLINE_BO else "test_rows"

    def change(summary):
        if key == "inner_fold_rows":
            summary[key][0]["test_rows"] += 1
        else:
            summary[key] += 1

    rewrite_summary(own, unit.unit_id, change)
    with pytest.raises(ech.RowCheckError, match="row count problems"):
        ech.check_only(own.context())


def test_a_changed_split_file_is_refused(own):
    name = ech.split_names(CONFIG, sx.inputs())["inner turbidity"]
    sx.flip_last_byte(own.sources.splits_dir / name)
    with pytest.raises(eg.InputHashError, match="differs from sha256sums.txt"):
        ech.check_only(own.context())


def test_a_changed_complete_case_file_is_refused(own):
    name = ech.complete_case_names(CONFIG)["dissolved_oxygen"]
    sx.flip_last_byte(own.paths.features_dir / name)
    with pytest.raises(eg.InputHashError, match="differs from sha256sums.txt"):
        ech.check_only(own.context())


def test_labels_that_differ_from_the_out_of_time_config_are_refused(own):
    own.paths.labels.write_bytes(b"target,label\nturbidity,unclear\n")
    with pytest.raises(eg.InputHashError, match="config/out_of_time.yaml"):
        ech.check_only(own.context())


def test_an_unfinished_models_run_is_refused(own):
    path = own.paths.models_run_dir / sx.runner()["files"]["progress"]
    progress = json.loads(path.read_text(encoding="utf-8"))
    progress["status"] = "stopped"
    path.write_bytes(json_bytes(progress))
    with pytest.raises(lsg.RunStatusError, match="status"):
        ech.check_only(own.context())


def test_a_changed_out_of_time_file_is_refused(own):
    sx.flip_last_byte(own.paths.oot_run_dir / "test_rows.parquet")
    with pytest.raises(eg.ChecksumError, match="differ from the list"):
        ech.check_only(own.context())


def test_a_ledger_not_named_by_the_out_of_time_manifest_is_refused(own):
    sx.flip_last_byte(own.paths.oot_ledger)
    with pytest.raises(eg.RunRecordError, match="another ledger"):
        ech.check_only(own.context())


def test_a_missing_out_of_time_ledger_is_refused(own):
    own.paths.oot_ledger.unlink()
    with pytest.raises(eg.InputHashError, match="does not exist"):
        ech.check_only(own.context())


def test_an_out_of_time_rehearsal_folder_is_refused(own):
    path = own.paths.oot_run_dir / sx.runner()["files"]["manifest"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["sessions"][0]["out_of_time"]["mode"] = "rehearsal"
    path.write_bytes(json_bytes(manifest))
    with pytest.raises(eg.RunRecordError, match="modes"):
        ech.check_only(own.context())


def test_an_unknown_machine_is_refused(synthetic):
    with pytest.raises(eg.MachineError, match="unknown machine"):
        ech.check_only(synthetic.context(machine="FeriX"))


def test_real_inputs_need_run_real_before_anything_is_read(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("nothing may be read")

    monkeypatch.setattr(pd, "read_parquet", refuse)
    monkeypatch.setattr(ech, "inputs_check", refuse)
    values = sx.real_values()
    paths = ec.configured_paths(sx.REPO_ROOT, CONFIG, values)
    ctx = ech.Context(paths, sx.inputs(), CONFIG, values, run_real=False)
    with pytest.raises(eg.RealDataError, match="--run-real"):
        ech.check_only(ctx)


def test_the_out_of_time_part_hashes_all_listed_files_and_parses_only_its_own_list(synthetic):
    runner, values = sx.runner(), synthetic.values
    check = ech.oot_parsed_files(CONFIG, values, runner, None)
    assert check == ["run_manifest.json", "sha256sums.txt"]
    e3 = ech.oot_parsed_files(CONFIG, values, runner, "e3_oot")
    e4 = ech.oot_parsed_files(CONFIG, values, runner, "e4_oot")
    assert "rating_predictions.parquet" in e3 and "rating_predictions.parquet" not in e4
    for names in (e3, e4):
        units = [name for name in names if name.startswith("units/")]
        assert len(units) == 8
        assert all("__R/" in name or "__Full/" in name for name in units)
        assert "test_rows.parquet" in names
    allowed = ech.oot_allowed_paths(synthetic.paths, CONFIG, values, runner, None)
    assert allowed == [synthetic.paths.oot_run_dir / name for name in check] + [
        synthetic.paths.oot_ledger
    ]
    summary = ech.check_only(synthetic.context())
    text = "\n".join(ech.check_lines(summary))
    assert "hashed all 11 files listed in sha256sums.txt and the ledger" in text
    assert "parsed only these 2 files: run_manifest.json, sha256sums.txt" in text
    assert "read only" not in text and "reads only" not in text
