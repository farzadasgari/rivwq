import json

import pandas as pd
import pytest

from rivwq.validation import runner_convergence as rc
from tests import support_runner as support

RF_UNIT = "bo__fchl__random_forest__S__fchl_leave_one_station_out__06887500"
HGB_UNIT = "bo__turbidity__hist_gradient_boosting__Full__frozen__all"
RF_FAILED = {5, 40}


def write_unit(run_dir, unit_id, records, best, marker=True):
    files = support.settings()["files"]
    folder = run_dir / files["units_dir"] / unit_id
    folder.mkdir(parents=True)
    text = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    (folder / files["bo_trial_log"]).write_text(text, encoding="utf-8")
    payload = {
        "best_params": best["params"],
        "best_trial_number": best["number"],
        "best_objective": best["objective"],
    }
    (folder / files["bo_best_hyperparameters"]).write_text(json.dumps(payload), encoding="utf-8")
    if marker:
        (folder / files["done_marker"]).write_text("{}", encoding="utf-8")


def rf_records():
    params = {"n_estimators": 300, "max_features": 0.5, "min_samples_leaf": 4}
    records = []
    for number in range(50):
        failed = number in RF_FAILED
        records.append(
            {
                "number": number,
                "params": params
                if number != 49
                else {"n_estimators": 103, "max_features": 0.5, "min_samples_leaf": 20},
                "objective": None if failed else float(50 - number),
                "state": "FAIL" if failed else "COMPLETE",
                "duration_seconds": 10.0 if number == 49 else 1.0,
                "error": "planned" if failed else None,
            }
        )
    return records


def hgb_records():
    best = {"max_iter": 101, "learning_rate": 0.3, "max_leaf_nodes": 62, "min_samples_leaf": 5}
    other = {"max_iter": 102, "learning_rate": 0.1, "max_leaf_nodes": 63, "min_samples_leaf": 10}
    return [
        {
            "number": 0,
            "params": other,
            "objective": 2.0,
            "state": "COMPLETE",
            "duration_seconds": 2.0,
            "error": None,
        },
        {
            "number": 1,
            "params": best,
            "objective": 0.5,
            "state": "COMPLETE",
            "duration_seconds": 4.0,
            "error": None,
        },
        {
            "number": 2,
            "params": other,
            "objective": 0.5,
            "state": "COMPLETE",
            "duration_seconds": 6.0,
            "error": None,
        },
    ]


@pytest.fixture
def run_dir(tmp_path):
    folder = tmp_path / "run"
    rf = rf_records()
    write_unit(folder, RF_UNIT, rf, rf[49])
    hgb = hgb_records()
    write_unit(folder, HGB_UNIT, hgb, hgb[1])
    write_unit(folder, RF_UNIT.replace("06887500", "unfinished"), rf, rf[0], marker=False)
    write_unit(folder, RF_UNIT.replace("bo__", "refit__"), rf, rf[0])
    return folder


def tables(run_dir):
    return rc.convergence_tables(run_dir, support.settings(), support.inputs()["models"])


def unit_row(units, unit_id):
    return units.set_index("unit_id").loc[unit_id]


def test_only_finished_bo_units_are_read(run_dir):
    units, _ = tables(run_dir)
    assert sorted(units["unit_id"]) == sorted([RF_UNIT, HGB_UNIT])


def test_bound_hits_use_one_percent_of_the_transformed_range(run_dir):
    units, _ = tables(run_dir)
    rf = unit_row(units, RF_UNIT)
    assert rf["n_estimators_bound"] == "low"
    assert rf["max_features_bound"] == "inside"
    assert rf["min_samples_leaf_bound"] == "high"
    hgb = unit_row(units, HGB_UNIT)
    assert hgb["max_iter_bound"] == "low"
    assert hgb["learning_rate_bound"] == "high"
    assert hgb["max_leaf_nodes_bound"] == "inside"
    assert hgb["min_samples_leaf_bound"] == "low"
    assert bool(rf["any_parameter_at_bound"]) and bool(hgb["any_parameter_at_bound"])


@pytest.mark.parametrize(
    ("value", "position"),
    [(100, "low"), (104, "low"), (105, "inside"), (496, "high"), (495, "inside")],
)
def test_uniform_bound_edges(value, position):
    entry = support.inputs()["models"]["search_spaces"]["random_forest"]["n_estimators"]
    assert rc.bound_position(value, entry, 0.01) == position


@pytest.mark.parametrize(("value", "position"), [(1, "low"), (19, "inside"), (20, "high")])
def test_log_uniform_bound_edges(value, position):
    entry = support.inputs()["models"]["search_spaces"]["random_forest"]["min_samples_leaf"]
    assert rc.bound_position(value, entry, 0.01) == position


def test_best_so_far_failures_and_best_trial(run_dir):
    units, _ = tables(run_dir)
    rf = unit_row(units, RF_UNIT)
    assert rf["best_so_far_after_10"] == 41.0
    assert rf["best_so_far_after_25"] == 26.0
    assert rf["best_so_far_after_50"] == 1.0
    assert rf["failed_trials"] == 2
    assert rf["best_trial_number"] == 49
    assert bool(rf["best_matches_trial_log"])
    hgb = unit_row(units, HGB_UNIT)
    assert pd.isna(hgb["best_so_far_after_10"])
    assert hgb["best_trial_number"] == 1
    assert bool(hgb["best_matches_trial_log"])


def test_timing_per_unit_and_per_group(run_dir):
    units, groups = tables(run_dir)
    rf = unit_row(units, RF_UNIT)
    assert rf["trial_seconds_median"] == 1.0
    assert rf["trial_seconds_p95"] == 1.0
    assert rf["trial_seconds_max"] == 10.0
    assert rf["trial_seconds_total"] == 59.0
    hgb = groups.set_index("learner").loc["hist_gradient_boosting"]
    assert hgb["scenario"] == "frozen"
    assert hgb["trial_seconds_median"] == 4.0
    assert hgb["trial_seconds_p95"] == pytest.approx(5.8)
    assert hgb["trial_seconds_total"] == 12.0
    assert hgb["units_any_parameter_at_bound"] == 1
    assert hgb["learning_rate_at_high"] == 1


def test_report_reads_no_data_and_writes_markdown_and_csv(run_dir, tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the convergence report must not read data tables")

    monkeypatch.setattr(pd, "read_parquet", refuse)
    monkeypatch.setattr(pd, "read_csv", refuse)
    paths = rc.write_convergence_report(
        run_dir, tmp_path / "report", support.settings(), support.inputs()["models"]
    )
    assert sorted(path.name for path in paths.values()) == [
        "convergence_groups.csv",
        "convergence_report.md",
        "convergence_units.csv",
    ]
    text = paths["report"].read_text(encoding="utf-8")
    assert "within 0.01 of the parameter range" in text
    assert "natural log for log-uniform" in text
    assert "| random_forest | n_estimators | 1 | 1 | 0 |" in text


def test_a_run_without_finished_bo_units_is_reported(tmp_path):
    (tmp_path / "run" / "units").mkdir(parents=True)
    with pytest.raises(rc.ConvergenceError, match="no finished BO unit"):
        tables(tmp_path / "run")


def test_cli_convergence_report(run_dir, tmp_path):
    result = support.cli(
        "--convergence-report", str(run_dir), "--out-dir", str(tmp_path / "report")
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "report" / "convergence_report.md").exists()
