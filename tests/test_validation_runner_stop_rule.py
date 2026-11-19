import json

import pytest

from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_stop as rs
from tests import support_runner as support
from tests import support_runner_models as sm

STOP_RULE_EXIT_CODE = 3


def fake_rule(reference: float, factor: float = 1.5) -> rs.StopRule:
    return rs.StopRule(factor, 20, 10, {"rf": 4}, {"rf": 100.0}, {"rf": reference}, {"rf": "toy"})


def test_projected_hours_follow_the_formula():
    result = rs.check(fake_rule(10.0), "rf", [(10.0, 3600.0), (15.0, 3600.0)])
    assert result["share_done"] == 0.25
    assert result["projected_wall_hours"] == 2.0
    assert result["limit_hours"] == 15.0
    assert result["exceeded"] is False


def test_the_threshold_is_strictly_more_than_factor_times_reference():
    finished = [(25.0, 7200.0)]
    at_limit = rs.check(fake_rule(2.0 / 1.5), "rf", finished)
    assert at_limit["projected_wall_hours"] == pytest.approx(at_limit["limit_hours"])
    assert at_limit["exceeded"] is False
    above = rs.check(fake_rule(1.0), "rf", finished)
    assert above["exceeded"] is True
    assert "resume with a larger --stop-factor" in rs.stop_reason(above)["message"]


def test_checks_are_due_at_twenty_and_every_ten_after():
    rule = fake_rule(1.0)
    assert [n for n in range(60) if rs.due(rule, n)] == [20, 30, 40, 50]


REPORT_09_PLAN_A_WORST_HOURS = {sm.RF: 26.04, sm.HGB: 8.3}


def without_per_learner_reference() -> dict:
    settings = json.loads(json.dumps(support.settings()))
    settings["stop_rule"]["reference_per_learner_hours"] = {}
    return settings


def bo_cost(units, learner, headline_only=False):
    return sum(
        unit.planned_cost
        for unit in units
        if unit.kind == "bo"
        and unit.learner == learner
        and (not headline_only or unit.scenario == "headline")
    )


def test_configured_reference_is_report_09_plan_a_scaled_to_all_bo_units():
    units = support.plan().units
    configured = support.settings()["stop_rule"]["reference_per_learner_hours"]
    assert sum(REPORT_09_PLAN_A_WORST_HOURS.values()) == pytest.approx(34.34)
    for learner, hours in REPORT_09_PLAN_A_WORST_HOURS.items():
        ratio = bo_cost(units, learner) / bo_cost(units, learner, headline_only=True)
        assert configured[learner] == pytest.approx(hours * ratio, abs=1e-4)
    rule = rs.build_stop_rule(units, units, support.settings(), support.settings()["workers"], None)
    assert rule.reference_hours == pytest.approx(configured)
    assert all("D21" in text for text in rule.reference_origin.values())


def test_a_filtered_run_scales_the_per_learner_reference_to_its_bo_units():
    units = support.plan().units
    chosen = [unit for unit in units if unit.target == "fchl"]
    rule = rs.build_stop_rule(
        units, chosen, support.settings(), support.settings()["workers"], None
    )
    configured = support.settings()["stop_rule"]["reference_per_learner_hours"]
    for learner in (sm.RF, sm.HGB):
        share = bo_cost(chosen, learner) / bo_cost(units, learner)
        assert rule.reference_hours[learner] == pytest.approx(configured[learner] * share)


def test_reference_from_the_plan_level_worst_corner_and_bo_cost_share():
    units = support.plan().units
    workers = support.settings()["workers"]
    rule = rs.build_stop_rule(units, units, without_per_learner_reference(), workers, None)
    assert rule.factor == 1.5
    assert sum(rule.reference_hours.values()) == pytest.approx(36.79)
    cost = rs.bo_cost_by_learner(units)
    assert set(cost) == {sm.RF, sm.HGB}
    for learner, hours in rule.reference_hours.items():
        assert hours == pytest.approx(36.79 * cost[learner] / sum(cost.values()))
        assert "09_models_config.md" in rule.reference_origin[learner]
    assert rule.workers == {sm.RF: 24, sm.HGB: 16}


def test_a_per_learner_reference_wins_over_the_share():
    units = support.plan().units
    settings = without_per_learner_reference()
    settings["stop_rule"]["reference_per_learner_hours"] = {sm.RF: 20.0}
    rule = rs.build_stop_rule(units, units, settings, settings["workers"], 2.0)
    assert rule.reference_hours[sm.RF] == 20.0
    assert rule.reference_hours[sm.HGB] < 36.79
    assert rule.factor == 2.0
    with pytest.raises(rs.StopRuleError):
        rs.build_stop_rule(units, units, settings, settings["workers"], 0.0)


def separated_run(tmp_path, references, factor=1.5):
    units = sm.bo_units(sm.HGB, 22) + sm.bo_units(sm.RF, 22)
    rule = sm.stop_rule(references, factor=factor, units=units)
    job = sm.learner_sleep_job({sm.RF: 0.05})
    return units, sm.run(units, tmp_path / "run", job, workers=1, stop_rule=rule)


def test_each_learner_is_judged_on_its_own_units(tmp_path):
    units, outcome = separated_run(tmp_path, {sm.RF: 1e-9, sm.HGB: 1e3})
    assert outcome.status == engine.STOPPED
    assert outcome.stop_reason["kind"] == rs.STOP_RULE
    assert outcome.stop_reason["learner"] == sm.RF
    by_learner = {}
    for check in outcome.stop_checks:
        by_learner.setdefault(check["learner"], []).append(check)
    assert [check["finished_bo_units"] for check in by_learner[sm.HGB]] == [20]
    assert by_learner[sm.HGB][0]["exceeded"] is False
    assert by_learner[sm.RF][-1]["exceeded"] is True
    assert by_learner[sm.RF][-1]["finished_bo_units"] == 20
    rf_done = [unit_id for unit_id in outcome.completed if f"__{sm.RF}__" in unit_id]
    assert len(rf_done) == 20


def test_progress_json_holds_the_reason_and_the_numbers(tmp_path):
    separated_run(tmp_path, {sm.RF: 1e-9, sm.HGB: 1e3})
    progress = json.loads((tmp_path / "run" / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == engine.STOPPED
    numbers = progress["stop_reason"]["numbers"]
    for key in ("projected_wall_hours", "reference_hours", "factor", "limit_hours", "share_done"):
        assert key in numbers
    assert set(progress["stop_rule_last_checks"]) == {sm.RF, sm.HGB}
    assert progress["stop_rule"]["factor"] == 1.5


def test_a_resume_with_the_same_factor_stops_again_and_a_larger_one_continues(tmp_path):
    units, first = separated_run(tmp_path, {sm.RF: 1e-9, sm.HGB: 1e3})
    assert first.status == engine.STOPPED
    _, again = separated_run(tmp_path, {sm.RF: 1e-9, sm.HGB: 1e3})
    assert again.status == engine.STOPPED
    assert again.completed == []
    _, larger = separated_run(tmp_path, {sm.RF: 1e-9, sm.HGB: 1e3}, factor=1e12)
    assert larger.status == engine.FINISHED
    assert larger.stop_reason is None
    assert len(larger.done_before) + len(larger.completed) == len(units)


def cli_run(tmp_path, *extra):
    return support.cli(
        "--run",
        "--job",
        "dummy",
        "--learner",
        "random_forest",
        "--target",
        "fchl",
        "--workers",
        "4",
        "--out-dir",
        str(tmp_path / "out"),
        "--run-id",
        "stop_cli",
        *extra,
        timeout=300,
    )


def test_cli_exits_non_zero_on_the_stop_rule_and_resumes_with_a_larger_factor(tmp_path):
    stopped = cli_run(tmp_path, "--stop-factor", "1e-12")
    assert stopped.returncode == STOP_RULE_EXIT_CODE, stopped.stderr
    assert "stopped: random_forest: projected" in stopped.stdout
    run_dir = tmp_path / "out" / "stop_cli"
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    reason = manifest["sessions"][-1]["stop_reason"]
    assert reason["kind"] == rs.STOP_RULE
    assert reason["numbers"]["factor"] == 1e-12
    assert manifest["status"] == engine.STOPPED
    resumed = cli_run(tmp_path, "--resume", "--stop-factor", "1e12")
    assert resumed.returncode == 0, resumed.stderr
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert [session["status"] for session in manifest["sessions"]] == ["stopped", "finished"]
    assert manifest["sessions"][-1]["stop_rule"]["factor"] == 1e12
