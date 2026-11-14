import copy
import json

import pandas as pd
import pytest
import yaml

from rivwq.matching import full_run, gate_rule, primary, table
from tests.test_matching_table import CONFIG, SITE, gee_rows, usgs_frame

FULL = primary.load_full_config()
LEVELS = ["standard", "lenient", "strict"]
BANDS = [
    f"{b}_{r}"
    for b in FULL["reflectance_flag"]["bands"]
    for r in FULL["reflectance_flag"]["reducers"]
]


def shifted_usgs():
    older = usgs_frame()
    older["datetime_utc"] = older["datetime_utc"] - pd.Timedelta(days=366)
    return pd.concat([older, usgs_frame()], ignore_index=True)


def synthetic_gee():
    first = gee_rows("0001", ["2024-03-01 10:07", "2024-03-02 10:07"])
    second = gee_rows("0001", ["2025-03-01 10:07", "2025-03-02 10:07"])
    second["system_index"] = second["system_index"].str.replace("scene", "late")
    frame = pd.concat([first, second], ignore_index=True)
    frame["has_cloud_score"] = True
    for column in BANDS:
        frame[column] = 500.0
    frame.loc[(frame["system_index"] == "late1") & (frame["roi"] == "reach"), "B2_median"] = 12000.0
    return frame


@pytest.fixture
def synthetic(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    usgs = repo / "usgs" / "tidy" / "0001"
    usgs.mkdir(parents=True)
    shifted_usgs().to_parquet(usgs / "0001_all.parquet", index=False)
    (repo / "usgs" / "manifest.json").write_text("{}")
    gee_dir = repo / "gee" / "run1"
    (gee_dir / "tidy" / "0001").mkdir(parents=True)
    synthetic_gee().to_parquet(gee_dir / "tidy" / "0001" / "0001_all.parquet", index=False)
    (gee_dir / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"path": "tidy/0001/0001_all.parquet", "scenes": 4},
                    {"path": "roi_areas.parquet"},
                ]
            }
        )
    )
    (gee_dir / "run_state.json").write_text("{}")
    site = {**SITE, "est_scenes_matched": 10.0, "station": "x"}
    (repo / "sites.yaml").write_text(yaml.safe_dump({"layers": {"core": [site]}}))
    (repo / "flags.yaml").write_text(yaml.safe_dump({"extended_invalid": {}}))
    (repo / "config").mkdir()
    for name in primary.CONFIG_FILES:
        (repo / "config" / name).write_text(name)
    config = copy.deepcopy(CONFIG)
    config.update(
        {
            "usgs_run_dir": "usgs",
            "gee_root": "gee",
            "sites_file": "sites.yaml",
            "roi_flags_file": "flags.yaml",
            "output_root": "out",
        }
    )
    table.run(config, "run1", LEVELS, None, repo)
    rule = copy.deepcopy(gate_rule.load_rule())
    rule["primary"]["cloud_variant"] = "cs50"
    monkeypatch.setattr(
        primary, "git_state", lambda root: {"head": "h", "dirty": False, "dirty_files": {}}
    )
    return repo, config, rule


def test_build_and_reports_end_to_end(synthetic, tmp_path):
    repo, config, rule = synthetic
    primary_dir = repo / "primary"
    manifest = primary.build(config, FULL, rule, "run1", primary_dir, repo)
    assert manifest["outputs"]["gate"]["rows"] == 4
    assert manifest["outputs"]["sealed"]["rows"] == 4
    reports = tmp_path / "reports"
    paths = full_run.run_reports(config, FULL, rule, "run1", primary_dir, reports, repo)
    names = {path.name for path in paths}
    prefix = FULL["paths"]["report_prefix"]
    for stem in (
        "funnel",
        "exclusion_reasons",
        "variant_counts",
        "selection_summary",
        "reflectance_n",
        "gate_a_verdict",
        "out_of_time_scenarios",
        "valid_pixel_distribution",
        "estimated_vs_real",
    ):
        assert f"{prefix}{stem}.csv" in names
    funnel = pd.read_csv(reports / f"{prefix}funnel.csv")
    turbidity = funnel[(funnel["target"] == "turbidity") & (funnel["period"] == "gate")].iloc[0]
    assert turbidity["scenes_extraction"] == 2
    assert turbidity["scenes_valid_target"] == 2
    flagged = pd.read_csv(reports / f"{prefix}reflectance_n.csv")
    sealed = flagged[(flagged["period"] == "sealed") & (flagged["target"] == "turbidity")].iloc[0]
    assert sealed["rows_flagged"] == 1
    assert sealed["rows_without_flagged"] == 1
    verdict = pd.read_csv(reports / f"{prefix}gate_a_verdict.csv")
    assert set(verdict["configuration"]) == {"primary", "valid_gt_0"}
    assert (verdict.loc[verdict["target"] == "turbidity", "verdict"] == gate_rule.NO_GO).all()


def test_report_refuses_a_table_that_changed_after_the_manifest(synthetic, tmp_path):
    repo, config, rule = synthetic
    primary_dir = repo / "primary"
    primary.build(config, FULL, rule, "run1", primary_dir, repo)
    gate_file = primary_dir / FULL["paths"]["primary_file"]
    rows = pd.read_parquet(gate_file)
    rows.loc[0, "value"] = rows.loc[0, "value"] + 1.0
    rows.to_parquet(gate_file, index=False)
    with pytest.raises(primary.IntegrityError):
        full_run.run_reports(config, FULL, rule, "run1", primary_dir, tmp_path / "r", repo)


def test_build_refuses_when_a_matched_value_has_no_kept_reading(synthetic):
    repo, config, rule = synthetic
    path = repo / "out" / "run1" / "standard" / "matched_0001.parquet"
    frame = pd.read_parquet(path)
    chosen = (
        (frame["variant"] == "nearest") & (frame["roi"] == "reach") & (frame["erosion_px"] == 0)
    )
    chosen &= frame["cloud_variant"] == "cs50"
    frame.loc[chosen, "turbidity_value"] = frame.loc[chosen, "turbidity_value"] + 0.25
    frame.to_parquet(path, index=False)
    with pytest.raises(primary.IntegrityError):
        primary.build(config, FULL, rule, "run1", repo / "primary", repo)


def test_two_builds_give_identical_table_hashes(synthetic):
    repo, config, rule = synthetic
    first = primary.build(config, FULL, rule, "run1", repo / "one", repo)
    second = primary.build(config, FULL, rule, "run1", repo / "two", repo)
    for name in ("gate", "sealed"):
        assert first["outputs"][name]["sha256"] == second["outputs"][name]["sha256"]


def test_output_outside_the_repo_is_recorded_with_an_absolute_path(synthetic, tmp_path):
    repo, config, rule = synthetic
    out = tmp_path / "elsewhere"
    manifest = primary.build(config, FULL, rule, "run1", out, repo)
    assert manifest["outputs"]["gate"]["path"].startswith(str(out))
    reports = tmp_path / "reports"
    full_run.run_reports(config, FULL, rule, "run1", out, reports, repo)
    assert (reports / f"{FULL['paths']['report_prefix']}funnel.csv").exists()
