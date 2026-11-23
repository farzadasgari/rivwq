import json
import shutil
import stat
from dataclasses import dataclass

import pandas as pd
import pytest

from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_run as orun
from rivwq.validation import oot_sealed_build as osb
from rivwq.validation import out_of_time_scoring_run as osr
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_guards as guards
from tests import support_out_of_time as sot

CONFIG = sot.config()
RUNNER = sot.inputs()["runner"]
WORDING = CONFIG["rehearsal"]["wording"]


@dataclass(frozen=True)
class Finished:
    synthetic: sot.Synthetic
    result: dict
    scored: dict
    scoring_dir: object


def score_context(synthetic, out_dir, mode=osr.FINAL) -> osr.ScoringContext:
    return osr.ScoringContext(
        synthetic.paths, sot.inputs(), CONFIG, mode, False, out_dir, synthetic.expected
    )


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return sot.build(tmp_path_factory.mktemp("oot_e2e_base"))


def finish_run(base, root) -> Finished:
    synthetic = sot.copied(base, root)
    sot.tag(synthetic)
    result = orun.run(sot.context(synthetic))
    scoring_dir = root / "scoring"
    scored = osr.score(score_context(synthetic, scoring_dir))
    return Finished(synthetic, result, scored, scoring_dir)


@pytest.fixture(scope="module")
def finished(base, tmp_path_factory):
    return finish_run(base, tmp_path_factory.mktemp("oot_e2e_a"))


@pytest.fixture
def run_copy(finished, tmp_path):
    synthetic = sot.copied(finished.synthetic, tmp_path / "copy")
    return synthetic


def test_run_finishes_every_unit_and_lists_every_file(finished):
    out_dir = finished.synthetic.paths.out_dir
    assert finished.result["outcome"]["status"] == engine.FINISHED
    assert len(finished.result["outcome"]["completed"]) == 42
    assert len(sot.unit_files(out_dir)) == 42
    listed = (out_dir / CONFIG["outputs"]["checksums"]).read_text(encoding="utf-8")
    for path in sot.unit_files(out_dir):
        assert path.relative_to(out_dir).as_posix() in listed


def test_ledger_and_manifest_record_the_tag_hashes_and_versions(finished):
    synthetic = finished.synthetic
    ledger = ol.ledger_path(synthetic.paths, CONFIG)
    assert stat.S_IMODE(ledger.stat().st_mode) == ol.READ_ONLY
    record = json.loads(ledger.read_text(encoding="utf-8"))
    assert record["values"] == sot.current_values(synthetic)
    assert record["versions"]["python"]
    manifest = engine.read_json(synthetic.paths.out_dir / RUNNER["files"]["manifest"])
    (session,) = manifest["sessions"]
    assert session["out_of_time"]["ledger_sha256"] == sot.ledger_sha256(synthetic)
    assert session["out_of_time"]["tag"] == CONFIG["release"]["tag"]
    assert session["git"]["dirty"] is False
    assert session["versions"]["python"]


def test_counts_record_every_stage(finished):
    out_dir = finished.synthetic.paths.out_dir
    counts = json.loads((out_dir / CONFIG["outputs"]["counts"]).read_text(encoding="utf-8"))
    assert counts["build"]["sealed_table"]["rows"] == 84
    assert counts["build"]["stages"]["turbidity"]["full_rows"] == 27
    assert counts["test_rows"]["fchl"]["rows_per_year"] == {"2025": 21, "2026": 6}
    assert counts["build"]["dn_flag_rows_in_full_rows"]["turbidity"] == 1
    assert counts["build"]["offset_check"]["status"] == "not computable"
    assert set(counts["rating"]) == set(sot.TARGETS)
    assert all(not names for names in counts["stations_without_files"].values())


def test_predictions_are_on_the_model_scale_with_five_seeds(finished):
    out_dir = finished.synthetic.paths.out_dir
    frame = pd.read_parquet(
        out_dir / "units" / "out_of_time__turbidity__random_forest__Full" / "predictions.parquet"
    )
    assert sorted(frame["seed"].unique()) == [0, 1, 2, 3, 4]
    assert set(frame["target_scale"]) == {"log10"}
    assert len(frame) == 5 * 27
    floor = pd.read_parquet(
        out_dir
        / "units"
        / "out_of_time__dissolved_oxygen__training_mean__none"
        / "predictions.parquet"
    )
    assert floor["seed"].isna().all() and len(floor) == 27


def test_same_inputs_give_the_same_sha256(base, finished, tmp_path):
    again = finish_run(base, tmp_path / "again")
    first = sot.listing(finished.synthetic.paths.out_dir)
    second = sot.listing(again.synthetic.paths.out_dir)
    assert first == second
    tables = {name for name in first if name.endswith(".parquet")}
    assert len(tables) == 44
    assert {k: v for k, v in finished.scored["written"].items()} == again.scored["written"]


def test_resume_computes_only_missing_units_and_keeps_the_ledger(run_copy):
    out_dir = run_copy.paths.out_dir
    before = sot.listing(out_dir)
    ledger = sot.ledger_sha256(run_copy)
    removed = [
        "out_of_time__fchl__random_forest__O",
        "out_of_time__turbidity__linear_harmonic_regression_on_S__S",
    ]
    for unit_id in removed:
        shutil.rmtree(out_dir / "units" / unit_id)
    (out_dir / CONFIG["outputs"]["checksums"]).unlink()
    result = orun.run(sot.context(run_copy), resume=True)
    assert sorted(result["outcome"]["completed"]) == sorted(removed)
    assert len(result["outcome"]["done_before"]) == 40
    assert sot.listing(out_dir) == before
    assert sot.ledger_sha256(run_copy) == ledger
    manifest = engine.read_json(out_dir / RUNNER["files"]["manifest"])
    assert [session["out_of_time"]["resume"] for session in manifest["sessions"]] == [False, True]


def test_resume_refuses_a_changed_ledger(run_copy):
    ledger = ol.ledger_path(run_copy.paths, CONFIG)
    ledger.chmod(stat.S_IWUSR | stat.S_IRUSR)
    ledger.write_text("{}", encoding="utf-8")
    with pytest.raises(ol.LedgerError, match="differs from the manifest"):
        orun.run(sot.context(run_copy), resume=True)


def test_resume_without_test_rows_is_a_void_run(run_copy):
    (run_copy.paths.out_dir / CONFIG["outputs"]["build_checksums"]).unlink()
    with pytest.raises(ol.FailurePolicyError, match="void"):
        orun.run(sot.context(run_copy), resume=True)


def test_second_run_is_refused(run_copy):
    with pytest.raises(ol.OutDirError, match="exists"):
        orun.run(sot.context(run_copy))
    elsewhere = sot.with_out_dir(run_copy, run_copy.root / "out" / "second")
    with pytest.raises(ol.LedgerError, match="second run"):
        orun.run(sot.context(elsewhere))
    assert not elsewhere.paths.out_dir.exists()


def test_scoring_writes_every_table_with_the_status_line(finished):
    outputs = CONFIG["scoring"]["outputs"]
    for name in outputs:
        assert (finished.scoring_dir / outputs[name]).is_file(), name
    results = pd.read_csv(finished.scoring_dir / outputs["results"])
    assert set(results["status_line"]) == {CONFIG["out_of_time"]["status_line"]}
    record = json.loads((finished.scoring_dir / outputs["provenance"]).read_text(encoding="utf-8"))
    assert record["tag"] == CONFIG["release"]["tag"]
    assert record["git"]["dirty"] is False
    assert record["run_counts"]["build"]["dn_flag_rows_in_full_rows"]["turbidity"] == 1


def test_rehearsal_never_touches_the_ledger_or_the_out_of_time_inputs(base, tmp_path, monkeypatch):
    synthetic = sot.copied(base, tmp_path / "copy")
    rehearsal = sot.with_out_dir(synthetic, synthetic.root / "out" / "rehearsal_v1")

    def failing(*args, **kwargs):
        raise AssertionError("the rehearsal must not read out-of-time inputs")

    for name in ("sealed_rows", "sealed_target_values", "sealed_scene_bands", "sealed_site_series"):
        monkeypatch.setattr(osb, name, failing)
    monkeypatch.setattr(oal.AllowList, "read_bytes", failing)
    monkeypatch.setattr(oal.AllowList, "from_config", failing)
    result = orun.rehearsal(sot.context(rehearsal))
    assert result["outcome"]["status"] == engine.FINISHED
    assert not synthetic.paths.ledger_dir.exists()
    for path in sot.unit_files(rehearsal.paths.out_dir):
        assert set(pd.read_parquet(path)["run_mode"]) == {WORDING}
    counts = json.loads((rehearsal.paths.out_dir / CONFIG["outputs"]["counts"]).read_text("utf-8"))
    assert counts["wording"] == WORDING
    rows = pd.read_parquet(rehearsal.paths.out_dir / CONFIG["outputs"]["test_rows"])
    assert set(rows["year"]) == {CONFIG["rehearsal"]["pseudo_test_year"]}
    monkeypatch.undo()
    scored = osr.score(
        score_context(rehearsal, synthetic.root / "scoring_rehearsal", osr.REHEARSAL)
    )
    for name, frame in scored["tables"].items():
        assert set(frame["run_mode"]) == {WORDING}, name
    with pytest.raises(ol.OutDirError, match="exists"):
        orun.rehearsal(sot.context(rehearsal))


def test_rehearsal_training_years_end_before_the_pseudo_test_year(base, tmp_path):
    synthetic = sot.copied(base, tmp_path / "copy")
    rehearsal = sot.with_out_dir(synthetic, synthetic.root / "out" / "rehearsal_v1")
    orun.rehearsal(sot.context(rehearsal))
    summary = json.loads(
        (
            rehearsal.paths.out_dir
            / "units"
            / "out_of_time__turbidity__random_forest__Full"
            / "summary.json"
        ).read_text("utf-8")
    )
    assert summary["training_years"] == [2018, 2023]
    rows = pd.read_parquet(rehearsal.paths.out_dir / CONFIG["outputs"]["test_rows"])
    turbidity = int((rows["target"] == "turbidity").sum())
    assert summary["test_rows"] == turbidity
    assert summary["train_rows"] + turbidity == synthetic.expected["rows_used"]["turbidity"]


def test_scoring_check_only_reads_no_prediction_and_writes_nothing(run_copy, monkeypatch):
    def failing(*args, **kwargs):
        raise AssertionError("check-only must not read predictions")

    monkeypatch.setattr(pd, "read_parquet", failing)
    out_dir = run_copy.root / "scoring_check"
    summary = osr.check_only(score_context(run_copy, out_dir))
    assert summary["files"] > 42
    assert not out_dir.exists()
    assert any(line.startswith("digest") for line in osr.check_lines(summary))


def scoring_refused(synthetic, error, match=None, mode=osr.FINAL):
    out_dir = synthetic.root / "scoring_new"
    with pytest.raises(error, match=match):
        osr.score(score_context(synthetic, out_dir, mode))
    assert not out_dir.exists()


def test_scoring_refuses_without_a_ledger(run_copy):
    ledger = ol.ledger_path(run_copy.paths, CONFIG)
    ledger.chmod(stat.S_IWUSR | stat.S_IRUSR)
    ledger.unlink()
    scoring_refused(run_copy, ol.LedgerError, "no ledger")


def test_scoring_refuses_a_ledger_that_differs_from_the_tag(run_copy):
    ledger = ol.ledger_path(run_copy.paths, CONFIG)
    record = json.loads(ledger.read_text(encoding="utf-8"))
    record["values"]["sealed_table"] = "f" * 64
    ledger.chmod(stat.S_IWUSR | stat.S_IRUSR)
    ledger.write_text(json.dumps(record), encoding="utf-8")
    scoring_refused(run_copy, ol.TagMessageError)


def test_scoring_refuses_a_manifest_that_names_another_ledger(run_copy):
    path = run_copy.paths.out_dir / RUNNER["files"]["manifest"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["sessions"][0]["out_of_time"]["ledger_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    scoring_refused(run_copy, ol.LedgerError, "another ledger")


def test_scoring_refuses_a_changed_prediction_file(run_copy):
    path = sot.unit_files(run_copy.paths.out_dir)[3]
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    scoring_refused(run_copy, osr.ChecksumError)


def test_scoring_refuses_an_unfinished_run(run_copy):
    path = run_copy.paths.out_dir / RUNNER["files"]["manifest"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["status"] = "interrupted"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    scoring_refused(run_copy, osr.RunRecordError, "not finished")


def test_scoring_refuses_the_final_run_as_a_rehearsal(run_copy):
    scoring_refused(run_copy, osr.RunRecordError, "modes", osr.REHEARSAL)


def test_scoring_refuses_another_labels_file(run_copy):
    run_copy.paths.labels_path.write_text("target,label\n", encoding="utf-8")
    scoring_refused(run_copy, ol.InputHashError, "labels")


def test_scoring_refuses_a_dirty_tree(run_copy):
    (run_copy.paths.repo_root / "untracked.txt").write_text("x\n", encoding="utf-8")
    scoring_refused(run_copy, guards.DirtyRepoError)


def test_scoring_refuses_an_out_dir_inside_the_run(run_copy):
    inside = run_copy.paths.out_dir / "scoring"
    with pytest.raises(ol.OutDirError, match="overlaps"):
        osr.score(score_context(run_copy, inside))


def rewrite_listed(synthetic, path) -> None:
    out_dir = synthetic.paths.out_dir
    checksum = out_dir / CONFIG["outputs"]["checksums"]
    name = path.relative_to(out_dir).as_posix()
    lines = []
    for line in checksum.read_text(encoding="utf-8").splitlines():
        digest, listed = line.split("  ", 1)
        lines.append(f"{sot.sha256(path) if listed == name else digest}  {listed}")
    checksum.write_text("\n".join(lines) + "\n", encoding="utf-8")


def no_scoring_folders(synthetic) -> bool:
    return not any(path.name.startswith("scoring_new") for path in synthetic.root.iterdir())


def test_counts_file_without_a_key_leaves_no_scoring_folder(run_copy):
    path = run_copy.paths.out_dir / CONFIG["outputs"]["counts"]
    counts = json.loads(path.read_text(encoding="utf-8"))
    del counts["build"]["offset_check"]
    path.write_text(json.dumps(counts), encoding="utf-8")
    rewrite_listed(run_copy, path)
    scoring_refused(run_copy, osr.RunRecordError, "offset_check")
    assert no_scoring_folders(run_copy)


def test_failure_while_writing_leaves_no_partial_folder(run_copy, monkeypatch):
    def failing(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(osr, "provenance", failing)
    scoring_refused(run_copy, OSError, "disk full")
    assert no_scoring_folders(run_copy)


def test_scoring_tables_are_written_once_into_the_final_folder(run_copy):
    out_dir = run_copy.root / "scoring_new"
    result = osr.score(score_context(run_copy, out_dir))
    assert not osr.partial_dir(out_dir).exists()
    for name, digest in result["written"].items():
        assert sot.sha256(out_dir / name) == digest


@pytest.mark.parametrize("change", ["row", "seed", "nan"])
def test_prediction_file_with_missing_rows_seeds_or_nan_is_refused(run_copy, change):
    unit_dir = run_copy.paths.out_dir / "units" / "out_of_time__turbidity__random_forest__Full"
    path = unit_dir / CONFIG["outputs"]["unit_predictions"]
    frame = pd.read_parquet(path)
    if change == "row":
        frame = frame[frame["row_index"] != frame["row_index"].iloc[0]]
    elif change == "seed":
        frame = frame[frame["seed"] != 3]
    else:
        frame.loc[frame.index[0], "prediction"] = float("nan")
    frame.to_parquet(path, index=False)
    rewrite_listed(run_copy, path)
    scoring_refused(
        run_copy, osr.PredictionRowsError, "out_of_time__turbidity__random_forest__Full"
    )


def test_floor_file_with_a_missing_row_is_refused(run_copy):
    unit_dir = run_copy.paths.out_dir / "units" / "out_of_time__fchl__training_mean__none"
    path = unit_dir / CONFIG["outputs"]["unit_predictions"]
    frame = pd.read_parquet(path).iloc[1:]
    frame.to_parquet(path, index=False)
    rewrite_listed(run_copy, path)
    scoring_refused(run_copy, osr.PredictionRowsError, "1 expected rows missing")


def test_malformed_checksum_line_is_refused(run_copy):
    path = run_copy.paths.out_dir / CONFIG["outputs"]["checksums"]
    path.write_text(path.read_text(encoding="utf-8") + "not a checksum line\n", encoding="utf-8")
    scoring_refused(run_copy, osr.ChecksumError, "malformed")


def test_scoring_never_reads_out_of_time_inputs(run_copy, monkeypatch):
    def failing(*args, **kwargs):
        raise AssertionError("the scoring must not read out-of-time inputs")

    for name in ("sealed_rows", "sealed_target_values", "sealed_scene_bands", "sealed_site_series"):
        monkeypatch.setattr(osb, name, failing)
    for name in ("read_bytes", "read_parquet", "from_config"):
        monkeypatch.setattr(oal.AllowList, name, failing)
    summary = osr.check_only(score_context(run_copy, run_copy.root / "scoring_check"))
    assert summary["files"] > 42
    result = osr.score(score_context(run_copy, run_copy.root / "scoring_new"))
    assert result["tables"]["results"]["status_line"].notna().all()


def test_scoring_refuses_head_after_the_tag(run_copy):
    repo = run_copy.paths.repo_root
    (repo / "later.txt").write_text("x\n", encoding="utf-8")
    sot.support.git(repo, "add", "later.txt")
    sot.support.git(repo, "commit", "--quiet", "-m", "later")
    with pytest.raises(ol.HeadNotTaggedError):
        osr.check_only(score_context(run_copy, run_copy.root / "scoring_check"))
    scoring_refused(run_copy, ol.HeadNotTaggedError)
