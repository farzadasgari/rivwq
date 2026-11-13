from __future__ import annotations

import gzip
import json

import pandas as pd

from rivwq.gee import manifest, verify

SETTINGS = {
    "expected_roi_hash": "a" * 64,
    "expected_roi_flags_sha256": "b" * 64,
    "expected_manifest_files": 2,
    "few_scenes_per_year": 2,
    "reflectance_bands": ["B2"],
    "reflectance_reducers": ["mean", "median"],
    "reflectance_dn_max": 10000,
}


def tidy_frame(site: str, year: int, scenes: int = 2) -> pd.DataFrame:
    rows = []
    for number in range(scenes):
        time = pd.Timestamp(year=year, month=6, day=1 + number, tz="UTC")
        for roi in ("near_gauge", "reach"):
            for variant in ("cs50", "scl"):
                rows.append(
                    {
                        "system_index": f"scene{number}",
                        "time_utc": time,
                        "time_start_ms": int(time.timestamp() * 1000),
                        "mgrs_tile": "15SUD",
                        "site_no": site,
                        "roi": roi,
                        "erosion_px": 0,
                        "cloud_variant": variant,
                        "total_count": 10,
                        "valid_count": 5,
                        "B2_mean": 500.0,
                        "B2_median": 400.0,
                        "B2_std": 10.0,
                    }
                )
    return pd.DataFrame(rows)


def make_run(tmp_path, frames: dict[str, pd.DataFrame]):
    run_dir = tmp_path / "run"
    entries = []
    for name, frame in frames.items():
        site = name.split("_")[0]
        path = run_dir / "tidy" / site / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        entries.append(manifest.file_entry(run_dir, path, "2026-11-09T00:00:00Z"))
    current = {"files": entries, "total_rows": sum(entry["rows"] for entry in entries)}
    manifest.atomic_write_json(run_dir / "manifest.json", current)
    return run_dir, current


def test_manifest_check_passes_for_untouched_files(tmp_path):
    run_dir, current = make_run(tmp_path, {"s1_2018": tidy_frame("s1", 2018)})
    assert verify.manifest_check(run_dir, current)["ok"].all()


def test_manifest_check_detects_changed_and_missing_files(tmp_path):
    frames = {"s1_2018": tidy_frame("s1", 2018), "s2_2018": tidy_frame("s2", 2018)}
    run_dir, current = make_run(tmp_path, frames)
    tidy_frame("s1", 2018, scenes=3).to_parquet(run_dir / "tidy/s1/s1_2018.parquet", index=False)
    (run_dir / "tidy/s2/s2_2018.parquet").unlink()
    table = verify.manifest_check(run_dir, current).set_index("path")
    changed = table.loc["tidy/s1/s1_2018.parquet"]
    assert not changed["sha256_ok"] and not changed["rows_ok"]
    assert not table.loc["tidy/s2/s2_2018.parquet", "exists"]


def test_unlisted_files_separate_tidy_from_responses_and_geometries(tmp_path):
    run_dir, current = make_run(tmp_path, {"s1_2018": tidy_frame("s1", 2018)})
    (run_dir / "run_state.json").write_text("{}", encoding="utf-8")
    stray = run_dir / "tidy" / "s1" / "s1_2019.parquet"
    tidy_frame("s1", 2019).to_parquet(stray, index=False)
    response = run_dir / "responses" / "s1" / "s1_2018.json.gz"
    response.parent.mkdir(parents=True)
    feature = {"type": "Feature", "properties": {"system_index": "scene0"}}
    with gzip.open(response, "wt", encoding="utf-8") as handle:
        json.dump([feature], handle)
    geometry = run_dir / "roi_geometries" / "s1.json"
    geometry.parent.mkdir(parents=True)
    geometry.write_text(json.dumps({"reach": {"type": "Polygon"}}), encoding="utf-8")
    unlisted = verify.unlisted_files(run_dir, current, ["manifest.json", "run_state.json"])
    assert verify.tidy_outside_manifest(unlisted, "tidy") == ["tidy/s1/s1_2019.parquet"]
    described = verify.describe_unlisted(run_dir, unlisted).set_index("path")
    assert described.loc["responses/s1/s1_2018.json.gz", "looks_right"]
    assert described.loc["roi_geometries/s1.json", "looks_right"]
    assert not described.loc["tidy/s1/s1_2019.parquet", "looks_right"]


def test_response_without_scene_index_does_not_look_right(tmp_path):
    path = tmp_path / "bad.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump([{"type": "Feature", "properties": {}}], handle)
    assert not verify.looks_like_response(path)[0]


def test_state_check_requires_every_job_done_and_nothing_open():
    expected = verify.expected_job_names(["s1", "s2"], 2018, 2019)
    assert len(expected) == 4
    good = {"done": list(expected), "pending": [], "failed": {}}
    assert verify.state_check(good, expected)["ok"]
    open_state = {"done": expected[:3], "pending": [expected[3]], "failed": {}}
    result = verify.state_check(open_state, expected)
    assert not result["ok"]
    assert result["missing_from_done"] == [expected[3]]
    failed = {"done": list(expected), "pending": [], "failed": {"x": "boom"}}
    assert not verify.state_check(failed, expected)["ok"]


def test_frozen_checks_flag_any_hash_difference():
    current = {
        "roi_hash": "a" * 64,
        "roi_flags_sha256": "b" * 64,
        "files": [{"rows": 3}, {"rows": 4}],
        "total_rows": 7,
    }
    recomputed = {"roi_hash": "a" * 64, "roi_flags_sha256": "b" * 64}
    assert verify.frozen_checks(current, SETTINGS, recomputed)["ok"].all()
    changed = {"roi_hash": "c" * 64, "roi_flags_sha256": "b" * 64}
    table = verify.frozen_checks(current, SETTINGS, changed).set_index("check")
    assert not table.loc["roi_hash_recomputed", "ok"]
    assert table.loc["roi_hash_manifest", "ok"]


def test_skipped_roi_in_data_is_reported():
    plan = verify.plan_from_skips(["s1", "s2"], ["near_gauge", "extended"], ["s1:extended"])
    assert plan == {"s1": ["near_gauge"], "s2": ["near_gauge", "extended"]}
    found = {"s1": {"near_gauge", "extended"}, "s2": {"near_gauge", "extended"}}
    assert verify.skipped_present(found, plan, "tidy") == [
        {"site_no": "s1", "roi": "extended", "where": "tidy"}
    ]
    assert verify.skipped_present({"s1": {"near_gauge"}}, plan, "tidy") == []


def test_compare_runs_labels_each_path(tmp_path):
    new = tmp_path / "new"
    old = tmp_path / "old"
    for folder in (new, old):
        folder.mkdir()
        (folder / "same.txt").write_text("x", encoding="utf-8")
    (new / "changed.txt").write_text("1", encoding="utf-8")
    (old / "changed.txt").write_text("2", encoding="utf-8")
    (new / "added.txt").write_text("a", encoding="utf-8")
    (old / "run.lock").write_text("1", encoding="utf-8")
    status = verify.compare_runs(new, old).set_index("path")["status"].to_dict()
    assert status == {
        "added.txt": "only_new",
        "changed.txt": "different",
        "run.lock": "only_old",
        "same.txt": "identical",
    }


def test_file_profile_clean_frame():
    profile = verify.file_profile(tidy_frame("s1", 2018), "s1_2018", SETTINGS)
    assert profile["scenes"] == 2
    assert profile["rows_equal_scenes_times_variants"]
    assert profile["rows_outside_year"] == 0
    assert profile["duplicate_key_rows"] == 0
    assert profile["scene_ids_with_extra_rows"] == 0
    assert not profile["few_scenes"]


def test_file_profile_finds_dates_outside_year_duplicates_and_few_scenes():
    frame = tidy_frame("s1", 2018, scenes=1)
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    frame.loc[1, "time_utc"] = pd.Timestamp("2019-01-01", tz="UTC")
    profile = verify.file_profile(frame, "s1_2018", SETTINGS)
    assert profile["rows_outside_year"] == 1
    assert profile["duplicate_key_rows"] == 1
    assert profile["scene_ids_with_extra_rows"] == 1
    assert not profile["rows_equal_scenes_times_variants"]
    assert profile["few_scenes"]


def test_file_profile_counts_repeated_tile_time_acquisitions():
    frame = tidy_frame("s1", 2018, scenes=2)
    frame["time_start_ms"] = frame["time_start_ms"].iloc[0]
    assert verify.file_profile(frame, "s1_2018", SETTINGS)["repeated_tile_time_acquisitions"] == 1


def test_value_counts_use_only_rows_with_valid_pixels():
    frame = tidy_frame("s1", 2018)
    frame.loc[0, "B2_mean"] = -5.0
    frame.loc[1, "B2_median"] = 12000.0
    frame.loc[2, ["valid_count", "B2_mean"]] = [0, -99.0]
    table = verify.value_counts(frame, SETTINGS).set_index("column")
    assert table.loc["B2_mean", "negative"] == 1
    assert table.loc["B2_median", "above_dn_max"] == 1
    assert table.loc["B2_std", "above_dn_max"] == 0
    assert table.loc["B2_mean", "valid_rows"] == len(frame) - 1


def test_combine_value_counts_sums_counts_and_keeps_extremes():
    first = verify.value_counts(tidy_frame("s1", 2018), SETTINGS)
    second_frame = tidy_frame("s2", 2018)
    second_frame.loc[0, "B2_mean"] = -1.0
    second = verify.value_counts(second_frame, SETTINGS)
    combined = verify.combine_value_counts([first, second]).set_index("column")
    assert combined.loc["B2_mean", "negative"] == 1
    assert combined.loc["B2_mean", "minimum"] == -1.0
    assert combined.loc["B2_mean", "valid_rows"] == 16


def test_null_rates_and_zero_pixel_counts():
    frame = tidy_frame("s1", 2018)
    frame.loc[0, "B2_mean"] = None
    frame.loc[0, ["valid_count", "total_count"]] = [0, 0]
    rates = verify.null_rates([verify.null_counts(frame)], len(frame)).set_index("column")
    assert rates.loc["B2_mean", "null_rate"] == 1 / len(frame)
    zeros = verify.zero_pixel_counts(frame)
    assert zeros["valid_zero"].sum() == 1
    assert zeros["total_zero"].sum() == 1


def test_schema_signature_ignores_pandas_metadata(tmp_path):
    first = tmp_path / "a.parquet"
    second = tmp_path / "b.parquet"
    tidy_frame("s1", 2018).to_parquet(first, index=False)
    tidy_frame("s2", 2019, scenes=3).to_parquet(second, index=False)
    assert verify.schema_signature(first) == verify.schema_signature(second)
    changed = tidy_frame("s3", 2018).astype({"erosion_px": "float64"})
    changed.to_parquet(first, index=False)
    assert verify.schema_signature(first) != verify.schema_signature(second)
