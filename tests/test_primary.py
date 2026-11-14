import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from rivwq.matching import gate_rule, primary
from tests.test_matching_table import CONFIG, QC, SITE, build, gee_rows, usgs_frame

RULE = gate_rule.load_rule()
FULL = primary.load_full_config()
PRIMARY = {**RULE["primary"], "cloud_variant": "cs50"}
VALID = PRIMARY["valid_fraction"]
TARGETS = list(CONFIG["targets"])


def wide(gee=None, tidy=None):
    return build(gee=gee, tidy=tidy)["table"]


def test_primary_rows_use_only_the_primary_configuration():
    rows = primary.primary_rows(wide(), PRIMARY, VALID, TARGETS)
    assert set(rows["roi"]) == {"reach"}
    assert set(rows["erosion_px"]) == {0}
    assert set(rows["cloud_variant"]) == {"cs50"}
    assert set(rows["matching_variant"]) == {"nearest"}
    assert set(rows["qc_level"]) == {"standard"}


def test_one_row_per_scene_and_target_with_unique_key():
    rows = primary.primary_rows(wide(), PRIMARY, VALID, TARGETS)
    assert len(rows) == 2 * 2
    assert primary.duplicate_key_count(rows) == 0
    assert sorted(rows["target"].unique()) == ["dissolved_oxygen", "turbidity"]


def test_a_duplicated_row_is_detected_by_the_key_check():
    rows = primary.primary_rows(wide(), PRIMARY, VALID, TARGETS)
    doubled = pd.concat([rows, rows.iloc[[0]]], ignore_index=True)
    assert primary.duplicate_key_count(doubled) == 1


def test_scene_without_a_reading_is_not_a_matched_row():
    gee = gee_rows("0001", ["2025-03-01 10:07", "2025-03-20 10:07"])
    rows = primary.primary_rows(wide(gee=gee), PRIMARY, VALID, TARGETS)
    assert set(rows["system_index"]) == {"scene0"}


def test_scene_below_the_valid_share_is_not_a_matched_row():
    gee = gee_rows("0001", ["2025-03-01 10:07", "2025-03-02 10:07"])
    cs50 = gee["cloud_variant"] == "cs50"
    scene0 = gee["system_index"] == "scene0"
    gee.loc[cs50 & scene0, ["valid_count", "valid_fraction"]] = [49, 0.49]
    rows = primary.primary_rows(wide(gee=gee), PRIMARY, VALID, TARGETS)
    assert set(rows["system_index"]) == {"scene1"}


@pytest.mark.parametrize(
    ("fraction", "at_least", "above"), [(0.5, True, True), (0.49, False, True), (0.0, False, False)]
)
def test_valid_share_rules_differ_exactly_at_the_boundaries(fraction, at_least, above):
    frame = pd.DataFrame({"valid_count": [10 if fraction else 0], "valid_fraction": [fraction]})
    at_least_rule = {"kind": "at_least", "value": 0.5}
    above_rule = {"kind": "above", "value": 0.0}
    assert bool(primary.valid_scene_mask(frame, at_least_rule).iloc[0]) is at_least
    assert bool(primary.valid_scene_mask(frame, above_rule).iloc[0]) is above


def test_unknown_valid_share_rule_is_refused():
    frame = pd.DataFrame({"valid_count": [1], "valid_fraction": [1.0]})
    with pytest.raises(ValueError):
        primary.valid_scene_mask(frame, {"kind": "other", "value": 0.0})


def test_sensitivity_rule_keeps_more_rows_than_the_primary():
    gee = gee_rows("0001", ["2025-03-01 10:07", "2025-03-02 10:07"])
    cs50 = gee["cloud_variant"] == "cs50"
    scene0 = gee["system_index"] == "scene0"
    gee.loc[cs50 & scene0, ["valid_count", "valid_fraction"]] = [10, 0.1]
    frame = wide(gee=gee)
    strict = primary.primary_rows(frame, PRIMARY, VALID, TARGETS)
    sensitivity = RULE["sensitivity"]["valid_gt_0"]["valid_fraction"]
    loose = primary.primary_rows(frame, PRIMARY, sensitivity, TARGETS)
    assert len(loose) == len(strict) + 2


def test_split_puts_the_year_boundary_in_the_sealed_file():
    rows = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(
                ["2024-12-31 23:59:59", "2025-01-01 00:00:00", "2018-01-01 00:00:01"], utc=True
            ),
            "x": [1, 2, 3],
        }
    )
    gate, sealed = primary.split_periods(rows, RULE)
    assert sorted(gate["x"]) == [1, 3]
    assert list(sealed["x"]) == [2]
    assert (gate["time_utc"] < pd.Timestamp("2025-01-01", tz="UTC")).all()
    assert (sealed["time_utc"] >= pd.Timestamp("2025-01-01", tz="UTC")).all()


def test_rows_before_the_gate_start_are_refused():
    rows = pd.DataFrame({"time_utc": pd.to_datetime(["2017-12-31 23:00"], utc=True)})
    with pytest.raises(primary.IntegrityError):
        primary.split_periods(rows, RULE)


def test_period_violations_find_misplaced_rows():
    early = pd.DataFrame({"time_utc": pd.to_datetime(["2024-06-01"], utc=True)})
    late = pd.DataFrame({"time_utc": pd.to_datetime(["2025-06-01"], utc=True)})
    assert primary.period_violations(early, late, RULE) == {
        "sealed_rows_in_gate_file": 0,
        "early_rows_in_sealed_file": 0,
        "rows_before_gate_start": 0,
    }
    swapped = primary.period_violations(late, early, RULE)
    assert swapped["sealed_rows_in_gate_file"] == 1
    assert swapped["early_rows_in_sealed_file"] == 1


def test_offset_rule_allows_exactly_half_the_native_interval_and_nothing_more():
    rows = pd.DataFrame(
        {"dt_min": [-7.5, 7.5, 7.6, np.nan], "native_min": [15.0, 15.0, 15.0, 15.0]}
    )
    bad = primary.offset_violations(rows, FULL["native_tolerance_epsilon_minutes"], 0.5)
    assert bad == 2


def test_real_matched_rows_obey_the_offset_rule():
    rows = primary.primary_rows(wide(), PRIMARY, VALID, TARGETS)
    assert primary.offset_violations(rows, 0.001, CONFIG["nearest_max_fraction_of_native"]) == 0


def test_configuration_check_catches_a_foreign_row():
    rows = primary.primary_rows(wide(), PRIMARY, VALID, TARGETS)
    assert primary.configuration_violations(rows, PRIMARY, VALID) == 0
    foreign = rows.copy()
    foreign.loc[0, "roi"] = "extended"
    assert primary.configuration_violations(foreign, PRIMARY, VALID) == 1


def test_matched_values_are_supported_by_kept_readings():
    rows = primary.primary_rows(wide(), PRIMARY, VALID, TARGETS)
    missing = primary.unsupported_value_count(rows, usgs_frame(), SITE, QC, CONFIG)
    assert missing == 0


def test_a_value_taken_from_a_qc_excluded_reading_is_counted():
    tidy = usgs_frame()
    scene = pd.Timestamp("2025-03-01 10:00", tz="UTC")
    hit = (tidy["parameter_code"] == "63680") & (tidy["datetime_utc"] == scene)
    clean = primary.primary_rows(wide(tidy=tidy), PRIMARY, VALID, TARGETS)
    flagged = tidy.copy()
    flagged.loc[hit, "qualifiers"] = "ICE"
    assert hit.sum() == 1
    missing = primary.unsupported_value_count(clean, flagged, SITE, QC, CONFIG)
    assert missing == 1


def test_a_changed_value_is_counted_as_unsupported():
    rows = primary.primary_rows(wide(), PRIMARY, VALID, TARGETS)
    altered = rows.copy()
    altered.loc[altered.index[0], "value"] += 0.5
    assert primary.unsupported_value_count(altered, usgs_frame(), SITE, QC, CONFIG) == 1


def test_porcelain_lines_become_paths():
    text = " M Makefile\n?? config/gate_a.yaml\n"
    assert primary.parse_porcelain(text) == ["Makefile", "config/gate_a.yaml"]


def test_backup_and_pilot_paths_are_refused():
    assert primary.input_markers_ok(["data/raw/gee/gee_20261109/manifest.json"])
    assert not primary.input_markers_ok(["data/raw/gee/gee_20261109_old_backup/manifest.json"])
    assert not primary.input_markers_ok(["data/raw/gee/gee_pilot_20261108/manifest.json"])


def test_file_hash_is_stable_and_content_dependent(tmp_path):
    first = tmp_path / "a.bin"
    first.write_bytes(b"abc")
    second = tmp_path / "b.bin"
    second.write_bytes(b"abd")
    assert primary.file_sha256(first) == primary.file_sha256(first)
    assert primary.file_sha256(first) != primary.file_sha256(second)


def write_interim(root, gee_run_id, level="standard"):
    config = copy.deepcopy(CONFIG)
    frame = build(level=level)
    folder = root / config["output_root"] / gee_run_id / level
    folder.mkdir(parents=True)
    frame["table"].to_parquet(folder / "matched_0001.parquet", index=False)
    frame["scene_matches"].to_parquet(folder / "scenes_0001.parquet", index=False)
    return config


def test_build_writes_gate_and_sealed_files_with_manifest(tmp_path, monkeypatch):
    config = write_interim(tmp_path, "run1")
    usgs = tmp_path / "usgs"
    (usgs / "tidy" / "0001").mkdir(parents=True)
    usgs_frame().to_parquet(usgs / "tidy" / "0001" / "0001_2025.parquet", index=False)
    (usgs / "manifest.json").write_text("{}")
    gee = tmp_path / config["gee_root"] / "run1"
    gee.mkdir(parents=True)
    (gee / "manifest.json").write_text("{}")
    (gee / "run_state.json").write_text("{}")
    config["usgs_run_dir"] = str(usgs.relative_to(tmp_path))
    config["sites_file"] = "sites.yaml"
    sites = {
        "layers": {
            "core": [{**SITE, "site_no": "0001", "cv_group": "alpha", "targets": SITE["targets"]}]
        }
    }
    (tmp_path / "sites.yaml").write_text(yaml.safe_dump(sites))
    (tmp_path / "config").mkdir()
    for name in primary.CONFIG_FILES:
        (tmp_path / "config" / name).write_text(name)
    monkeypatch.setattr(
        primary, "git_state", lambda root: {"head": "h", "dirty": False, "dirty_files": {}}
    )
    rule = copy.deepcopy(RULE)
    rule["primary"]["cloud_variant"] = "cs50"
    out = tmp_path / "out"
    manifest = primary.build(config, FULL, rule, "run1", out, tmp_path)
    assert manifest["outputs"]["gate"]["rows"] == 0
    assert manifest["outputs"]["sealed"]["rows"] == 4
    sealed = out / FULL["paths"]["sealed_file"]
    assert not (sealed.stat().st_mode & 0o222)
    assert manifest["git"]["head"] == "h"
    assert set(manifest["configs_sha256"]) == set(primary.CONFIG_FILES)
    rerun = primary.build(config, FULL, rule, "run1", out, tmp_path)
    assert rerun["outputs"]["sealed"]["sha256"] == manifest["outputs"]["sealed"]["sha256"]
    assert rerun["outputs"]["gate"]["sha256"] == manifest["outputs"]["gate"]["sha256"]
