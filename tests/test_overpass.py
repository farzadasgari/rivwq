import hashlib
import json

import pandas as pd
import pytest

from rivwq.matching import gate_rule, overpass, primary

UNIT = overpass.load_unit_config()
RULE = gate_rule.load_rule()
KEY = UNIT["unit"]["key"]
DATATAKE_KEY = UNIT["unit"]["datatake_key"]
GATE_FILE = "matched_primary_2018_2024.parquet"
SEALED_FILE = "matched_sealed_2025_plus.parquet"


def make_row(site, scene, tile, time, valid, target="turbidity", value=5.0, layer="core"):
    stamp = pd.Timestamp(time, tz="UTC")
    return {
        "site_no": site,
        "target": target,
        "site_layer": layer,
        "cv_group": "kansas",
        "sensitivity_only": False,
        "system_index": scene,
        "time_utc": stamp,
        "spacecraft": "S2A",
        "mgrs_tile": tile,
        "roi": "reach",
        "erosion_px": 0,
        "cloud_variant": "cs60",
        "matching_variant": "nearest",
        "qc_level": "standard",
        "total_count": 600,
        "valid_count": valid,
        "valid_fraction": valid / 600,
        "value": value,
        "n": 1,
        "dt_min": 2.0,
        "sensor_id": "s1",
        "approval": "approved",
        "utc_date": stamp.floor("D"),
    }


def scene_id(date, tile, datatake_time="T101010"):
    return f"{date}{datatake_time}_{date}T101015_T{tile}"


def table(rows):
    return pd.DataFrame(rows)


def two_tile_day(site="01", date="20240301", target="turbidity", valid=(500, 400)):
    return [
        make_row(site, scene_id(date, "14SQJ"), "14SQJ", "2024-03-01 16:00:01", valid[0], target),
        make_row(site, scene_id(date, "14SQH"), "14SQH", "2024-03-01 16:00:07", valid[1], target),
    ]


def test_collapse_keeps_the_scene_with_the_largest_valid_count():
    kept, dropped = overpass.collapse(table(two_tile_day(valid=(400, 500))), KEY, UNIT)
    assert kept["valid_count"].tolist() == [500]
    assert dropped["valid_count"].tolist() == [400]
    assert dropped[overpass.KEPT_SYSTEM_INDEX].tolist() == kept["system_index"].tolist()


def test_equal_valid_counts_go_to_the_smaller_tile_id():
    kept, _ = overpass.collapse(table(two_tile_day(valid=(450, 450))), KEY, UNIT)
    assert kept["mgrs_tile"].tolist() == ["14SQH"]


def test_same_tile_and_count_goes_to_the_smaller_system_index():
    rows = [
        make_row("01", "b_scene", "14SQJ", "2024-03-01 16:00:01", 450),
        make_row("01", "a_scene", "14SQJ", "2024-03-01 16:00:02", 450),
    ]
    kept, _ = overpass.collapse(table(rows), KEY, UNIT)
    assert kept["system_index"].tolist() == ["a_scene"]


def test_selection_does_not_depend_on_input_order():
    rows = two_tile_day(valid=(450, 450))
    forward, _ = overpass.collapse(table(rows), KEY, UNIT)
    backward, _ = overpass.collapse(table(rows[::-1]), KEY, UNIT)
    assert forward["system_index"].tolist() == backward["system_index"].tolist()


def test_values_are_never_averaged_or_changed():
    rows = two_tile_day()
    rows[0]["value"] = 10.0
    rows[1]["value"] = 30.0
    kept, dropped = overpass.collapse(table(rows), KEY, UNIT)
    assert kept["value"].tolist() == [10.0]
    assert dropped["value"].tolist() == [30.0]


def test_targets_are_collapsed_separately():
    rows = two_tile_day(target="turbidity") + two_tile_day(target="dissolved_oxygen")
    kept, dropped = overpass.collapse(table(rows), KEY, UNIT)
    assert sorted(kept["target"]) == ["dissolved_oxygen", "turbidity"]
    assert len(dropped) == 2


def test_a_target_row_is_not_lost_when_only_the_smaller_scene_has_it():
    rows = two_tile_day(target="turbidity", valid=(500, 400))
    rows += [
        make_row("01", scene_id("20240301", "14SQH"), "14SQH", "2024-03-01 16:00:07", 400, "fchl")
    ]
    kept, _ = overpass.collapse(table(rows), KEY, UNIT)
    assert sorted(kept["target"]) == ["fchl", "turbidity"]
    assert overpass.different_scene_overpasses(kept) == 1


def test_different_days_and_sites_are_separate_overpasses():
    rows = [
        make_row("01", "s1", "14SQJ", "2024-03-01 16:00:01", 500),
        make_row("01", "s2", "14SQJ", "2024-03-02 16:00:01", 500),
        make_row("02", "s3", "14SQJ", "2024-03-01 16:00:01", 500),
    ]
    kept, dropped = overpass.collapse(table(rows), KEY, UNIT)
    assert len(kept) == 3
    assert dropped.empty


def test_overpass_scene_count_and_collapsed_flag():
    rows = two_tile_day() + [make_row("01", "solo", "14SQJ", "2024-04-01 16:00:01", 500)]
    kept, _ = overpass.collapse(table(rows), KEY, UNIT)
    by_scene_count = dict(zip(kept["overpass_scenes"], kept["is_collapsed"], strict=True))
    assert by_scene_count == {2: True, 1: False}


def test_datatake_key_keeps_two_spacecraft_that_share_a_day():
    rows = [
        make_row(
            "01", scene_id("20250301", "14SQJ", "T100000"), "14SQJ", "2025-03-01 16:00:01", 500
        ),
        make_row(
            "01", scene_id("20250301", "14SQJ", "T101000"), "14SQJ", "2025-03-01 16:10:01", 480
        ),
    ]
    by_date, _ = overpass.collapse(table(rows), KEY, UNIT)
    by_datatake, _ = overpass.collapse(table(rows), DATATAKE_KEY, UNIT)
    assert len(by_date) == 1
    assert len(by_datatake) == 2


def test_datatake_token_is_the_first_part_of_the_scene_id():
    tokens = overpass.datatake_token(pd.Series(["20240301T101010_20240301T101015_T14SQJ"]), UNIT)
    assert tokens.tolist() == ["20240301T101010"]


def partitions(rows_gate, rows_sealed):
    originals = {"gate": table(rows_gate), "sealed": table(rows_sealed)}
    kept, dropped = {}, {}
    for name, frame in originals.items():
        kept[name], dropped[name] = overpass.collapse(frame, KEY, UNIT)
    return originals, kept, dropped


def sealed_rows():
    return [
        make_row("01", scene_id("20250301", "14SQJ"), "14SQJ", "2025-03-01 16:00:01", 500),
        make_row("01", scene_id("20250301", "14SQH"), "14SQH", "2025-03-01 16:00:07", 300),
    ]


def run_checks(originals, kept, dropped):
    return overpass.integrity_checks(originals, kept, dropped, KEY, RULE["primary"], RULE)


def test_clean_collapse_passes_every_integrity_check():
    originals, kept, dropped = partitions(two_tile_day(), sealed_rows())
    checks = run_checks(originals, kept, dropped)
    assert {name: count for name, count in checks.items() if count} == {}


def test_a_kept_row_that_is_not_in_the_original_is_detected():
    originals, kept, dropped = partitions(two_tile_day(), sealed_rows())
    kept["gate"].loc[0, "value"] = 999.0
    checks = run_checks(originals, kept, dropped)
    assert checks["kept_rows_not_in_original_gate"] == 1


def test_a_wrongly_dropped_single_row_is_detected():
    originals, kept, dropped = partitions(two_tile_day(), sealed_rows())
    extra = make_row("09", "lonely", "14SQJ", "2024-05-01 16:00:01", 500)
    originals["gate"] = pd.concat([originals["gate"], table([extra])], ignore_index=True)
    dropped["gate"] = pd.concat(
        [dropped["gate"], table([extra]).assign(overpass_scenes=1, kept_system_index="lonely")],
        ignore_index=True,
    )
    checks = run_checks(originals, kept, dropped)
    assert checks["dropped_rows_from_single_row_groups_gate"] == 1


def test_a_missing_dropped_row_is_detected():
    originals, kept, dropped = partitions(two_tile_day(), sealed_rows())
    dropped["gate"] = dropped["gate"].iloc[0:0]
    checks = run_checks(originals, kept, dropped)
    assert checks["rows_unaccounted_gate"] == 1
    assert checks["dropped_count_differs_from_duplicates_gate"] == 1


def test_keeping_the_smaller_scene_is_detected():
    originals, kept, dropped = partitions(two_tile_day(valid=(500, 400)), sealed_rows())
    smaller = originals["gate"][originals["gate"]["valid_count"] == 400]
    kept["gate"] = smaller.assign(overpass_scenes=2, is_collapsed=True).reset_index(drop=True)
    checks = run_checks(originals, kept, dropped)
    assert checks["kept_row_is_not_the_selected_one_gate"] == 1


def test_a_duplicate_key_in_the_kept_table_is_detected():
    originals, kept, dropped = partitions(two_tile_day(), sealed_rows())
    kept["gate"] = pd.concat([kept["gate"], kept["gate"]], ignore_index=True)
    checks = run_checks(originals, kept, dropped)
    assert checks["duplicate_keys_gate"] == 1


def test_a_sealed_period_row_in_the_gate_file_is_detected():
    originals, kept, dropped = partitions(two_tile_day(), sealed_rows())
    originals["gate"], kept["gate"], dropped["gate"] = (
        originals["sealed"],
        kept["sealed"],
        dropped["sealed"],
    )
    checks = run_checks(originals, kept, dropped)
    assert checks["sealed_rows_in_gate_file"] > 0


def test_a_group_never_straddles_the_period_border():
    rows = [
        make_row("01", "late", "14SQJ", "2024-12-31 23:59:59", 500),
        make_row("01", "early", "14SQJ", "2025-01-01 00:00:05", 500),
    ]
    frame = table(rows)
    gate, sealed = primary.split_periods(frame, RULE)
    assert set(gate["utc_date"]).isdisjoint(set(sealed["utc_date"]))


def write_inputs(root, gate, sealed):
    directory = root / "data" / "interim" / "matched_full" / "run1"
    directory.mkdir(parents=True)
    entries = {}
    for name, file_name, frame in (("gate", GATE_FILE, gate), ("sealed", SEALED_FILE, sealed)):
        path = directory / file_name
        frame.to_parquet(path, index=False)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries[name] = {"path": str(path.relative_to(root)), "sha256": digest, "rows": len(frame)}
    full = primary.load_full_config()
    (directory / full["paths"]["manifest_file"]).write_text(json.dumps({"outputs": entries}))
    config_dir = root / "config"
    config_dir.mkdir()
    for name in UNIT["config_files"]:
        (config_dir / name).write_text("a: 1\n")
    return directory, full


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(
        primary, "git_state", lambda root: {"head": "h", "dirty": False, "dirty_files": {}}
    )
    gate = table(two_tile_day() + [make_row("02", "solo", "14SQJ", "2024-05-01 16:00:01", 500)])
    sealed = table(sealed_rows())
    directory, full = write_inputs(tmp_path, gate, sealed)
    manifest = overpass.build(full, RULE, UNIT, "run1", directory, tmp_path)
    return directory, manifest


def test_build_writes_four_tables_and_a_manifest(built):
    directory, manifest = built
    assert manifest["outputs"]["gate"]["rows"] == 2
    assert manifest["outputs"]["dropped_gate"]["rows"] == 1
    assert manifest["outputs"]["sealed"]["rows"] == 1
    assert (directory / UNIT["paths"]["manifest_file"]).exists()
    assert not any(manifest["checks"].values())


def test_build_leaves_the_original_tables_untouched(built):
    directory, _ = built
    manifest = json.loads((directory / "manifest.json").read_text())
    for name, file_name in (("gate", GATE_FILE), ("sealed", SEALED_FILE)):
        digest = hashlib.sha256((directory / file_name).read_bytes()).hexdigest()
        assert digest == manifest["outputs"][name]["sha256"]


def test_sealed_outputs_are_read_only_and_gate_outputs_are_not(built):
    directory, _ = built
    sealed = directory / UNIT["paths"]["sealed_file"]
    dropped = directory / UNIT["paths"]["dropped_sealed_file"]
    gate = directory / UNIT["paths"]["gate_file"]
    assert sealed.stat().st_mode & 0o222 == 0
    assert dropped.stat().st_mode & 0o222 == 0
    assert gate.stat().st_mode & 0o222 != 0


def test_second_build_gives_identical_hashes(tmp_path, built, monkeypatch):
    directory, manifest = built
    full = primary.load_full_config()
    again = overpass.build(full, RULE, UNIT, "run1", tmp_path / "second", tmp_path)
    for name in ("gate", "sealed", "dropped_gate", "dropped_sealed"):
        assert again["outputs"][name]["sha256"] == manifest["outputs"][name]["sha256"]


def test_build_refuses_a_changed_input_table(tmp_path, monkeypatch):
    monkeypatch.setattr(
        primary, "git_state", lambda root: {"head": "h", "dirty": False, "dirty_files": {}}
    )
    directory, full = write_inputs(tmp_path, table(two_tile_day()), table(sealed_rows()))
    (directory / GATE_FILE).write_bytes(b"changed")
    with pytest.raises(Exception, match="does not match the manifest|Parquet|parquet"):
        overpass.build(full, RULE, UNIT, "run1", directory, tmp_path)
