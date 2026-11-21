import json

import pandas as pd
import pytest

from rivwq.validation import ladder_scoring as ls
from rivwq.validation import ladder_scoring_guards as lsg
from rivwq.validation.runner_jobs import json_bytes
from tests import support_ladder_scoring as sls

DESCRIPTIVE = "descriptive, not a test"
DIAGNOSTIC = "diagnostic, not a gate"


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sls.shared_runs(tmp_path_factory, model_sources)


@pytest.fixture(scope="module")
def scored(runs, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("ladder_scores") / "out"
    return out_dir, sls.score(runs, out_dir)


def test_every_configured_output_is_written(scored):
    out_dir, result = scored
    names = sorted(path.name for path in out_dir.iterdir())
    assert names == sorted(sls.config()["outputs"].values())
    assert [path.name for path in result["written"]][-1] == "provenance.json"


def test_every_table_is_labelled_descriptive_or_diagnostic(scored):
    out_dir, _ = scored
    for name, file in sls.config()["outputs"].items():
        if name == "provenance":
            continue
        table = pd.read_csv(out_dir / file)
        expected = DIAGNOSTIC if name == "objective_consistency" else DESCRIPTIVE
        assert set(table["status"]) == {expected}


def test_every_scheme_and_split_seed_is_scored_for_both_learners_and_targets(scored):
    _, result = scored
    table = result["tables"][ls.SKILL_SUMMARY]
    keys = set(
        zip(
            table["scheme"],
            table["split_seed"].astype("object").where(table["split_seed"].notna(), None),
            strict=True,
        )
    )
    assert keys == set(ls.all_scheme_keys(sls.config()))
    assert set(table["learner"]) == set(sls.config()["learners"])
    assert set(table["target"]) == set(sls.config()["targets"])
    assert len(table) == 2 * 2 * 8 * len(ls.model_reference_pairs(sls.config()))


def test_main_and_supplement_roles_follow_the_config(scored):
    _, result = scored
    table = result["tables"][ls.INFLATION]
    skill = table[table["statistic"] == "skill_inflation"]
    assert set(skill.loc[skill["model"].isin(["O", "O_S"]), "role"]) == {"supplement"}
    assert set(skill.loc[skill["model"].isin(["Full", "S_H", "S"]), "role"]) == {"main"}
    ratio = table[table["statistic"] == "same_set_log_mse_ratio"]
    assert set(ratio["role"]) == {"supplement"}
    assert set(table["component"]) == {"tuning", "split", "total"}
    assert set(table["decomposition"]) == {"random_5_fold", "leave_year_out"}


def test_decomposition_group_counts_are_printed_and_recorded(scored):
    _, result = scored
    lines = [line for line in result["lines"] if line.startswith("decomposition")]
    assert len(lines) == 2 * 2 * 2
    assert all("intersection" in line for line in lines)
    assert len(result["provenance"]["decomposition_groups"]) == 8


def test_consistency_check_passes_on_reproduced_objectives(scored):
    out_dir, result = scored
    table = pd.read_csv(out_dir / "objective_consistency.csv")
    assert len(table) == 2 * 2 * 6
    assert table["within_tolerance"].all()
    summary = result["provenance"]["objective_consistency"]
    assert summary["all_within_tolerance"] is True
    assert "largest relative difference" in result["lines"][-1]


def test_conventional_table_covers_the_registered_schemes_sets_and_scales(scored):
    _, result = scored
    table = result["tables"]["conventional_metrics"]
    assert set(table["scheme"]) == {"headline", "rung", "random_5_fold", "leave_year_out"}
    assert set(table["model"]) == {"Full", "R", "S_H", "S"}
    assert set(table.loc[table["target"] == "turbidity", "scale"]) == {"log10", "raw"}
    assert set(table.loc[table["target"] == "dissolved_oxygen", "scale"]) == {"raw"}
    assert set(table["level"]) == {"pooled", "cv_group"}


def test_provenance_records_git_runs_inputs_and_checks(scored, runs):
    _, result = scored
    record = result["provenance"]
    assert set(record["git"]) >= {"head", "dirty"}
    assert record["run_git"]["rung"] == [{"head": sls.rung_commit(), "dirty": False}]
    assert record["labels_check"]["path"] == str(runs.labels)
    assert record["unit_counts"][lsg.LADDER] == 768
    assert record["rung_run"]["plan_hash"] == sls.config()["inputs"]["rung_run"]["plan_hash"]
    predictions = [path for path in record["inputs_sha256"] if path.endswith("predictions.parquet")]
    assert len(predictions) == 288 + 48 + 768 + 288
    best = [path for path in record["inputs_sha256"] if path.endswith("best_hyperparameters.json")]
    assert len(best) == 36
    assert record["status"] == DESCRIPTIVE
    assert record["release_check"] is None


def test_scoring_is_deterministic(scored, runs, tmp_path):
    out_dir, first = scored
    second_dir = tmp_path / "again"
    second = sls.score(runs, second_dir)
    for name in sls.config()["outputs"].values():
        if name.endswith(".csv"):
            assert (out_dir / name).read_bytes() == (second_dir / name).read_bytes()
    left = {key: value for key, value in first["provenance"].items() if key != "created_at"}
    right = {key: value for key, value in second["provenance"].items() if key != "created_at"}
    assert json.dumps(left, sort_keys=True, default=str) == json.dumps(
        right, sort_keys=True, default=str
    )


def test_a_failing_consistency_check_is_reported_and_does_not_stop_the_scoring(runs, tmp_path):
    copy = sls.copied_runs(runs, tmp_path / "copy")
    for unit in sls.groups()[lsg.FROZEN_BO]:
        path = sls.unit_file(copy.models_run_dir, unit.unit_id, "best_hyperparameters.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["best_objective"] *= 1.0 + 2e-6
        path.write_bytes(json_bytes(payload))
        sls.rewrite_marker(copy.models_run_dir, unit.unit_id)
    out_dir = tmp_path / "out"
    result = sls.score(copy, out_dir)
    summary = result["provenance"]["objective_consistency"]
    assert summary["all_within_tolerance"] is False
    assert summary["largest_relative_difference"] == pytest.approx(2e-6 / (1 + 2e-6), rel=1e-6)
    assert "fail" in result["lines"][-1]
    assert (out_dir / "inflation.csv").exists()
