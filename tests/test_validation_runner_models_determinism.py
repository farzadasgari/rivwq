import json
import os
import subprocess
import sys

import pytest

from rivwq.validation import runner_engine as engine
from tests import support_runner as support
from tests import support_runner_models as sm

TPE_TRIALS = 12
HASH_SEED_SCRIPT = """
import json, sys
from pathlib import Path
from rivwq.validation import runner_data as rd, runner_jobs as jobs
from tests import support_runner_models as sm
root = Path(sys.argv[1])
sources = rd.Sources(*[Path(value) for value in sys.argv[2:6]], *json.loads(sys.argv[6]))
job = sm.make_job(sources, trials=int(sys.argv[7]))
unit = sm.find("bo", sm.HGB, "fchl", sm.FCHL_STATION, "S", sm.fchl_folds(1)[0])
result = job.run(jobs.JobRequest(unit, None, (0,)))
text = result.files["trials.jsonl"].decode("utf-8")
keys = [[line["number"], line["params"], line["objective"], line["state"]]
        for line in map(json.loads, text.splitlines())]
print(json.dumps(keys))
"""


@pytest.fixture(scope="module")
def plan_units():
    return sm.fchl_plan(learners=(sm.RF, sm.HGB), folds=1)


@pytest.fixture(scope="module")
def one_worker(model_sources, plan_units, tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("one_worker") / "run"
    outcome = sm.run(plan_units, run_dir, sm.make_job(model_sources), workers=1)
    assert outcome.status == engine.FINISHED
    return sm.comparable(run_dir, plan_units)


def test_plan_holds_both_learners_and_every_model_kind(plan_units):
    assert {unit.learner for unit in plan_units} >= {sm.RF, sm.HGB}
    assert {unit.kind for unit in plan_units} == {"bo", "refit", "floor"}


def test_three_workers_give_the_same_trials_and_prediction_hashes(
    model_sources, plan_units, one_worker, tmp_path
):
    outcome = sm.run(plan_units, tmp_path / "run", sm.make_job(model_sources), workers=3)
    assert outcome.status == engine.FINISHED
    assert sm.comparable(tmp_path / "run", plan_units) == one_worker


def test_a_stop_and_resume_gives_the_same_results(model_sources, plan_units, one_worker, tmp_path):
    job = sm.make_job(model_sources)
    first = sm.run(plan_units, tmp_path / "run", job, workers=3, stop_after=2)
    assert first.status == engine.STOPPED
    assert 2 <= len(first.completed) < len(plan_units)
    second = sm.run(plan_units, tmp_path / "run", job, workers=3)
    assert second.status == engine.FINISHED
    assert set(first.completed).isdisjoint(second.completed)
    assert sorted(second.done_before) == sorted(first.completed)
    assert sm.comparable(tmp_path / "run", plan_units) == one_worker


def test_saved_best_parameters_are_the_first_lowest_trial(one_worker):
    for unit_id, value in one_worker.items():
        if unit_id.startswith("bo__"):
            keys, best = value
            assert len(keys) == sm.FEW_TRIALS
            assert all(state == "COMPLETE" for *_, state in keys)
            assert best == keys[min(range(len(keys)), key=lambda n: (keys[n][2], n))][1]


def run_in_process_with_hash_seed(model_sources, seed: str) -> list:
    band = json.dumps([model_sources.band, None, None])
    paths = [
        str(model_sources.modelling_table),
        str(model_sources.covariates_table),
        str(model_sources.tidy_dir),
        str(model_sources.splits_dir),
    ]
    env = {
        **os.environ,
        "PYTHONHASHSEED": seed,
        "PYTHONPATH": os.pathsep.join([str(support.REPO_ROOT), str(support.REPO_ROOT / "src")]),
    }
    result = subprocess.run(
        [sys.executable, "-c", HASH_SEED_SCRIPT, "x", *paths, band, str(TPE_TRIALS)],
        cwd=support.REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_tpe_trials_match_across_processes_with_different_hash_seeds(model_sources):
    first = run_in_process_with_hash_seed(model_sources, "1")
    second = run_in_process_with_hash_seed(model_sources, "2")
    startup = support.inputs()["models"]["optimization"]["startup_trials"]
    assert len(first) == TPE_TRIALS > startup
    assert first == second
