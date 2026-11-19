from __future__ import annotations

from dataclasses import dataclass

from rivwq.validation.runner_unit import BO, Unit

SECONDS_PER_HOUR = 3600.0
STOP_RULE = "stop_rule"
UNIT_FAILED = "unit_failed"


class StopRuleError(RuntimeError):
    pass


def rounded(values: dict[str, float], digits: int) -> dict[str, float]:
    return {key: round(value, digits) for key, value in values.items()}


@dataclass(frozen=True)
class StopRule:
    factor: float
    first_check: int
    every: int
    workers: dict[str, int]
    planned_bo_cost: dict[str, float]
    reference_hours: dict[str, float]
    reference_origin: dict[str, str]

    def describe(self) -> dict:
        return {
            "factor": self.factor,
            "first_check_bo_units": self.first_check,
            "recheck_every_bo_units": self.every,
            "workers": self.workers,
            "planned_bo_cost": rounded(self.planned_bo_cost, 3),
            "reference_hours": rounded(self.reference_hours, 4),
            "reference_origin": self.reference_origin,
        }


def bo_cost_by_learner(units: list[Unit]) -> dict[str, float]:
    result: dict[str, float] = {}
    for unit in units:
        if unit.kind == BO:
            result[unit.learner] = result.get(unit.learner, 0.0) + unit.planned_cost
    return result


def reference_hours(
    settings: dict, run_cost: dict[str, float], plan_cost: dict[str, float]
) -> tuple[dict[str, float], dict[str, str]]:
    rule = settings["stop_rule"]
    per_learner = rule["reference_per_learner_hours"] or {}
    per_learner_origin = rule.get("reference_per_learner_origin") or {}
    total = sum(plan_cost.values())
    hours, origin = {}, {}
    for learner, cost in run_cost.items():
        if learner in per_learner:
            run_share = cost / plan_cost[learner]
            hours[learner] = float(per_learner[learner]) * run_share
            text = per_learner_origin.get(learner, "per-learner reference")
            origin[learner] = f"{per_learner[learner]} h ({text}) x run share {run_share:.4f}"
            continue
        share = cost / total
        hours[learner] = float(rule["reference_all_plans_hours"]) * share
        origin[learner] = (
            f"{rule['reference_all_plans_hours']} h for all plans ({rule['reference_source']}) "
            f"x planned BO cost share {share:.4f}"
        )
    return hours, origin


def build_stop_rule(
    plan_units: list[Unit],
    run_units: list[Unit],
    settings: dict,
    workers: dict[str, int],
    factor: float | None,
) -> StopRule:
    rule = settings["stop_rule"]
    chosen = float(rule["default_factor"] if factor is None else factor)
    if chosen <= 0:
        raise StopRuleError(f"stop factor must be positive, got {chosen}")
    run_cost = bo_cost_by_learner(run_units)
    plan_cost = bo_cost_by_learner(plan_units)
    hours, origin = reference_hours(settings, run_cost, plan_cost)
    return StopRule(
        chosen,
        int(rule["first_check_bo_units"]),
        int(rule["recheck_every_bo_units"]),
        {learner: int(workers[learner]) for learner in run_cost},
        run_cost,
        hours,
        origin,
    )


def due(rule: StopRule, finished: int) -> bool:
    return finished >= rule.first_check and (finished - rule.first_check) % rule.every == 0


def check(rule: StopRule, learner: str, finished: list[tuple[float, float]]) -> dict:
    cost_done = sum(cost for cost, _ in finished)
    seconds_done = sum(seconds for _, seconds in finished)
    share = cost_done / rule.planned_bo_cost[learner]
    workers = rule.workers[learner]
    projected = seconds_done / share / workers / SECONDS_PER_HOUR
    reference = rule.reference_hours[learner]
    limit = rule.factor * reference
    return {
        "learner": learner,
        "finished_bo_units": len(finished),
        "measured_seconds": round(seconds_done, 3),
        "planned_cost_done": round(cost_done, 3),
        "planned_cost_total": round(rule.planned_bo_cost[learner], 3),
        "share_done": round(share, 6),
        "workers": workers,
        "projected_wall_hours": round(projected, 4),
        "reference_hours": round(reference, 4),
        "reference_origin": rule.reference_origin[learner],
        "factor": rule.factor,
        "limit_hours": round(limit, 4),
        "exceeded": projected > limit,
        "formula": "(measured seconds / share done) / workers / 3600",
    }


def stop_reason(result: dict) -> dict:
    return {
        "kind": STOP_RULE,
        "learner": result["learner"],
        "message": (
            f"{result['learner']}: projected {result['projected_wall_hours']} h is more than "
            f"{result['factor']} x reference {result['reference_hours']} h = "
            f"{result['limit_hours']} h; resume with a larger --stop-factor to continue"
        ),
        "numbers": result,
    }
