import io

import pandas as pd
import pyarrow.parquet as pq
import pytest

from rivwq.validation import ext_e3 as e3
from rivwq.validation import ext_e4 as e4
from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_oot_inputs as eo
from rivwq.validation import runner_models as rm
from rivwq.validation import splits as sp
from tests import support_extension as sx
from tests import support_extension_oot as soo

CONFIG = sx.config()
RUN_MODE = CONFIG["extension"]["out_of_time_run_mode"]


def placed(synthetic, root):
    own = sx.copied(synthetic, root)
    repo = own.repo
    run_dir = repo / sx.real_values()["out_of_time"]["run_dir"]
    ledger = repo / "data/interim/out_of_time/ledgers/prereg-oot-v1.json"
    own = sx.with_paths(own, oot_run_dir=run_dir, oot_ledger=ledger, out_dir=root / "ext_v1")
    soo.write_run(own)
    return own


@pytest.fixture(scope="module")
def oot(tmp_path_factory):
    synthetic = sx.shared(tmp_path_factory)
    return placed(synthetic, tmp_path_factory.mktemp("oot") / "copy")


@pytest.fixture(scope="module")
def with_e4(oot):
    digest = soo.write_e4_output(oot.paths.out_dir)
    return oot, digest


def recorded_reads(monkeypatch) -> list[str]:
    reads = []
    originals = {"read_parquet": pd.read_parquet, "read_table": pq.read_table}

    def recorder(name):
        def record(source, *args, **kwargs):
            reads.append(str(source.name) if hasattr(source, "read") else str(source))
            return originals[name](source, *args, **kwargs)

        return record

    monkeypatch.setattr(pd, "read_parquet", recorder("read_parquet"))
    monkeypatch.setattr(pq, "read_table", recorder("read_table"))
    return reads


def parsed_names(oot, reads: list[str]) -> set[str]:
    base = str(oot.paths.oot_run_dir) + "/"
    return {path.removeprefix(base) for path in reads if path.startswith(base)}


def test_e3_out_of_time_parses_only_its_own_list(oot, monkeypatch):
    ctx = sx.package_context(oot)
    reads = recorded_reads(monkeypatch)
    checked = eo.assert_run(ctx, "e3_oot")
    e3.e3_oot_tables(ctx)
    allowed = set(soo.ech.oot_parsed_files(CONFIG, oot.values, sx.runner(), "e3_oot"))
    found = parsed_names(oot, reads)
    assert found and found <= allowed
    assert "rating_predictions.parquet" in found and "counts.json" not in found
    assert len(checked["parsed_files"]) == 12


def test_e4_out_of_time_never_parses_the_rating_file(with_e4, monkeypatch):
    oot, _ = with_e4
    ctx = sx.package_context(oot)
    reads = recorded_reads(monkeypatch)
    eo.assert_run(ctx, "e4_oot")
    e4.e4_oot_tables(ctx)
    found = parsed_names(oot, reads)
    assert "rating_predictions.parquet" not in found
    assert found <= set(soo.ech.oot_parsed_files(CONFIG, oot.values, sx.runner(), "e4_oot"))


def test_the_access_wording_says_hashed_all_and_parsed_only(oot):
    checked = eo.assert_run(sx.package_context(oot), "e3_oot")
    text = eo.wording(checked)
    assert text.startswith(f"hashed all {checked['hashed_files']} files listed in sha256sums.txt")
    assert "and the ledger; parsed only these 12 files: run_manifest.json, sha256sums.txt" in text


def test_the_read_guard_refuses_out_of_time_files_outside_the_package_list(with_e4):
    oot, _ = with_e4
    ctx = sx.package_context(oot)
    run_dir = oot.paths.oot_run_dir
    with eo.guard(ctx, "e4_oot"):
        pd.read_parquet(run_dir / "test_rows.parquet", columns=[sp.ROW_INDEX])
        with pytest.raises(eg.ForbiddenReadError, match="out_of_time"):
            pd.read_parquet(run_dir / "rating_predictions.parquet", columns=[sp.ROW_INDEX])
    with eo.guard(ctx, "e3_oot"):
        pd.read_parquet(run_dir / "rating_predictions.parquet", columns=[sp.ROW_INDEX])
        with pytest.raises(eg.ForbiddenReadError):
            pd.read_csv(run_dir / "counts.json", usecols=["x"])


def test_e3_out_of_time_tables_compare_full_r_and_rating_a(oot):
    ctx = sx.package_context(oot)
    tables = e3.e3_oot_tables(ctx)
    scores, summary, events = tables["scores"], tables["summary"], tables["events"]
    assert set(scores["model"]) == {"Full", "R", "rating_A"}
    assert set(scores.loc[scores["model"] == "rating_A", "learner"]) == {"none"}
    by_set = summary.groupby("row_set")["comparison"].agg(set).to_dict()
    assert by_set == {
        "scenario_rows": {"Full_vs_R"},
        "rows_with_rating": {"Full_vs_rating_A", "R_vs_rating_A"},
    }
    assert (events["rows_without_rating"] == 0).all()
    counts = events.pivot_table("test_rows", ["target", "threshold", "cv_group"], "row_set")
    assert (counts["scenario_rows"] == counts["rows_with_rating"]).all()
    assert (events["scenario"] == "all_data_with_provisional_labels").all()
    for frame in tables.values():
        assert (frame["run_mode"] == RUN_MODE).all()
        assert (frame["status_line"] == CONFIG["extension"]["status_line"]).all()


def test_rows_without_a_rating_are_left_out_of_the_rating_comparisons_only(oot, tmp_path):
    own = placed(oot, tmp_path / "copy")
    files = soo.oot_files()
    rating = pd.read_parquet(io.BytesIO(files["rating_predictions.parquet"]))
    rating.loc[rating.index[:3], "rating_status"] = "no rating"
    rating.loc[rating.index[:3], "prediction"] = float("nan")
    files["rating_predictions.parquet"] = rm.parquet_bytes(rating)
    soo.write_run(own, files)
    tables = e3.e3_oot_tables(sx.package_context(own))
    events, scores = tables["events"], tables["scores"]
    target = rating.iloc[0]["target"]
    first = events[events["target"] == target]
    unrated = first.groupby(["row_set", "threshold"])["rows_without_rating"].sum()
    assert (unrated == 3).all()
    rows = first.pivot_table("test_rows", "threshold", "row_set", aggfunc="sum")
    assert (rows["scenario_rows"] - rows["rows_with_rating"] == 3).all()
    full_vs_r = scores[(scores["target"] == target) & (scores["row_set"] == "scenario_rows")]
    assert set(full_vs_r["model"]) == {"Full", "R"}
    evaluable = first[(first["row_set"] == "scenario_rows") & first["evaluable"]]
    expected = evaluable.groupby("threshold")["test_rows"].sum()
    used = full_vs_r.groupby(["threshold", "learner", "model"])["test_rows"].sum()
    assert not used.empty
    for (threshold, _, _), count in used.items():
        assert count == expected[threshold]


def test_e4_out_of_time_needs_the_e4_sha256_of_the_copied_folder(with_e4, tmp_path):
    oot, digest = with_e4
    ctx = sx.package_context(oot)
    assert e4.e4_output_check(ctx, digest)["sha256"] == digest
    with pytest.raises(e4.OutputCopyError, match="needs --e4-sha256"):
        e4.e4_output_check(ctx, None)
    with pytest.raises(e4.OutputCopyError, match="differs from --e4-sha256"):
        e4.e4_output_check(ctx, "0" * 64)
    own = sx.with_paths(oot, out_dir=tmp_path / "ext_v1")
    changed = soo.write_e4_output(own.paths.out_dir)
    sx.flip_last_byte(own.paths.out_dir / "e4" / CONFIG["e4"]["pool_file"])
    with pytest.raises(eg.ChecksumError, match="differ from the list"):
        e4.e4_output_check(sx.package_context(own), changed)


def test_e4_out_of_time_tables_use_only_the_2018_2024_pool(with_e4):
    oot, _ = with_e4
    ctx = sx.package_context(oot)
    tables = e4.e4_oot_tables(ctx)
    pools = tables["pools"]
    pool = soo.pool_frame()
    for _, row in pools.iterrows():
        chosen = pool[
            (pool["target"] == row["target"])
            & (pool["learner"] == row["learner"])
            & (pool["feature_set"] == row["feature_set"])
            & (pool[rm.SEED] == row[rm.SEED])
        ]
        assert row["pool_rows"] == len(chosen)
    coverage = tables["coverage"]
    assert set(coverage[sp.CV_GROUP]) == set(soo.GROUPS)
    width = tables["width"]
    assert "pooled" in set(width[sp.CV_GROUP])
    for frame in tables.values():
        assert (frame["run_mode"] == RUN_MODE).all()
        assert (frame["pool"] == "all_a2_pools_pooled_per_seed").all()


def test_the_out_of_time_pool_records_count_distinct_rows_and_repeats(with_e4, monkeypatch):
    oot, _ = with_e4
    pool = soo.pool_frame(rows=40)
    again = pool.copy()
    again[e4.OUTER_FOLD] = "ohio"
    again = again[again[sp.ROW_INDEX] < 10]
    again2 = again.copy()
    again2[e4.OUTER_FOLD] = "broad"
    repeated = pd.concat([pool, again, again2], ignore_index=True)
    monkeypatch.setattr(e4, "read_pool", lambda ctx: repeated)
    tables = e4.e4_oot_tables(sx.package_context(oot))
    pools = tables["pools"]
    assert (pools["pool_distinct_rows"] == 40).all()
    assert (pools["pool_row_repeat_max"] == 3).all()
    assert (pools["pool_rows"] == 60).all()


def test_the_in_sample_pool_tables_have_no_repeat_columns():
    assert "pool_row_repeat_max" not in e4.POOL_COLUMNS


def test_out_of_time_predictions_with_a_missing_seed_are_refused():
    index = pd.Index([0, 1], name=sp.ROW_INDEX)
    frame = pd.DataFrame(
        {sp.ROW_INDEX: [0, 1, 0], rm.SEED: [0, 0, 1], rm.PREDICTION: [1.0, 2.0, 3.0]}
    )
    with pytest.raises(eo.PredictionRowsError, match="expected rows missing"):
        eo.assert_prediction_rows("unit", frame, index, [0, 1])
