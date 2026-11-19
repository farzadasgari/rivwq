from __future__ import annotations

import time
from dataclasses import dataclass, field

from rivwq.validation import runner_jobs as jobs
from rivwq.validation.runner_unit import BO, REFIT, REFIT_ONLY


@dataclass(frozen=True)
class LearnerSleepJob:
    best_name: str
    trial_name: str
    best_key: str
    seconds: dict[str, float] = field(default_factory=dict)
    name: str = "learner_sleep_test_job"
    kinds: frozenset[str] = frozenset({BO, REFIT, REFIT_ONLY})
    requires_clean_repo: bool = False
    reads_real_data: bool = False

    def output_names(self, unit) -> tuple[str, ...]:
        if unit.kind == BO:
            return ("result.txt", self.best_name, self.trial_name)
        return ("result.txt",)

    def run(self, request: jobs.JobRequest) -> jobs.JobResult:
        time.sleep(self.seconds.get(request.unit.learner, 0.0))
        files = {"result.txt": b"ok\n"}
        if request.unit.kind == BO:
            files[self.best_name] = jobs.json_bytes({self.best_key: {"test_parameter": 1}})
            files[self.trial_name] = b'{"trial": 0}\n'
        return jobs.JobResult(files, {"unit_id": request.unit.unit_id})
