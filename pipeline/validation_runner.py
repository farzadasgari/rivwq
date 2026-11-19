import argparse
import json
import sys
from pathlib import Path

INTERRUPTED_EXIT_CODE = 130
FAILED_EXIT_CODE = 1
STOP_RULE_EXIT_CODE = 3
MODELS_JOB = "models"
DESCRIPTION = (
    "Runner for the pre-registered model plan. --plan lists every unit (BO, refit, refit-only, "
    "floor) from the config files only, with counts, dependencies and the planned cost proxy. "
    "--check-data loads the feature, cv_group, station and date columns of the 2018-2024 tables, "
    "never a target value, and checks rows, folds and units against the plan; it fits nothing. "
    "--run executes units with a job: 'models' fits the learners and floors on the 2018-2024 "
    "tables (needs --splits-dir and a clean repository); 'dummy' reads no data. Results are "
    "written atomically per unit with sha256 done markers; a restart with --resume skips "
    "verified units. The stop rule ends a run cleanly (exit code 3) when a learner's projected "
    "wall time exceeds --stop-factor times its reference; resume with a larger factor to go on. "
    "--convergence-report RUN_DIR reads only trial logs and best-hyperparameter files and writes "
    "markdown and csv to --out-dir. Ctrl+C or SIGTERM once: running units finish, none start; "
    "twice: running units are discarded."
)


def parse_workers(values: list[str] | None, defaults: dict) -> dict:
    workers = dict(defaults)
    for value in values or []:
        if "=" in value:
            name, count = value.split("=", 1)
            workers[name] = int(count)
        else:
            workers = {name: int(value) for name in workers}
    return workers


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="list the units; reads no data")
    mode.add_argument(
        "--check-data",
        action="store_true",
        help="load feature, group, station and date columns and check them against the plan",
    )
    mode.add_argument("--run", action="store_true", help="execute units with --job")
    mode.add_argument(
        "--convergence-report",
        type=Path,
        metavar="RUN_DIR",
        help="summarise the BO trial logs of a run folder; reads no data",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="folder for plan files, check_data.json, the run folder <out-dir>/<run-id>, "
        "or the convergence report",
    )
    parser.add_argument(
        "--workers",
        action="append",
        help="LEARNER=N (repeatable) or N for every learner; defaults from "
        "config/validation_runner.yaml (random_forest 24, hist_gradient_boosting 16)",
    )
    parser.add_argument("--learner", help="only units of this learner")
    parser.add_argument("--target", help="only units of this target")
    parser.add_argument("--resume", action="store_true", help="continue an existing --run-id")
    parser.add_argument("--run-id", help="run id; a new one is made from the time if omitted")
    parser.add_argument("--job", help="job for --run: models (real fits) or dummy")
    parser.add_argument(
        "--splits-dir",
        type=Path,
        help="split files folder, needed by --check-data and --run --job models",
    )
    parser.add_argument(
        "--stop-factor",
        type=float,
        help="stop when a learner's projected wall hours exceed this factor times its "
        "reference (default from config/validation_runner.yaml: 1.5)",
    )
    parser.add_argument(
        "--stop-after", type=int, help="stop cleanly after this many units (testing aid)"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    from rivwq.validation import (
        runner_data,
        runner_engine,
        runner_guards,
        runner_jobs,
        runner_stop,
    )
    from rivwq.validation import runner_plan as rp

    repo_root = rp.REPO_ROOT
    inputs = rp.load_inputs(repo_root)
    settings = inputs["runner"]
    frozen = runner_guards.check_frozen_files(repo_root, settings["frozen_files"])
    print("frozen files match their tags:", ", ".join(f"{e['path']}@{e['tag']}" for e in frozen))
    if args.convergence_report is not None:
        from rivwq.validation import runner_convergence

        paths = runner_convergence.write_convergence_report(
            args.convergence_report, args.out_dir, settings, inputs["models"]
        )
        for path in paths.values():
            print(path)
        return
    plan = rp.build_plan(inputs)
    units = rp.select(plan, args.learner, args.target)
    if not units:
        sys.exit(f"no unit matches learner {args.learner!r} and target {args.target!r}")
    if args.plan:
        print(rp.plan_text(plan, units))
        for path in rp.write_plan(plan, units, args.out_dir, settings["files"]).values():
            print(path)
        return
    if args.check_data:
        if args.splits_dir is None:
            sys.exit("--check-data needs --splits-dir")
        sources = runner_data.real_sources(repo_root, args.splits_dir, inputs)
        from rivwq.validation import runner_check_added

        result = runner_data.check_data(units, sources, inputs)
        added = runner_check_added.added_station_counts(units, sources, inputs)
        result["added_station_rows"] = added
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = args.out_dir / settings["files"]["check_data"]
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(runner_data.summary_text(result))
        print("\n".join(runner_check_added.summary_lines(added)))
        print(f"target value columns read for added rows: {added['target_value_columns_read']}")
        print(path)
        runner_data.assert_check_passed(result)
        return
    job_names = sorted([*runner_jobs.job_registry(settings), MODELS_JOB])
    if args.job not in job_names:
        sys.exit(
            f"--run needs --job, one of {job_names}; a learner name is not a job "
            f"(stage 1: no learner job; stage 2 runs every learner and floor in --job {MODELS_JOB})"
        )
    if args.resume and args.run_id is None:
        sys.exit("--resume needs --run-id")
    extra_jobs = ()
    if args.job == MODELS_JOB:
        if args.splits_dir is None:
            sys.exit(f"--job {MODELS_JOB} needs --splits-dir")
        from rivwq.validation import runner_models

        sources = runner_data.real_sources(repo_root, args.splits_dir, inputs)
        extra_jobs = (runner_models.models_job(settings, sources, repo_root),)
    registry = runner_jobs.job_registry(settings, extra_jobs)
    run_id = args.run_id or runner_engine.new_run_id(settings)
    workers = parse_workers(args.workers, settings["workers"])
    filters = {"learner": args.learner, "target": args.target}
    result = runner_engine.execute_run(
        repo_root,
        plan,
        units,
        registry[args.job],
        args.out_dir,
        run_id,
        args.resume,
        workers,
        settings,
        filters,
        stop_after=args.stop_after,
        stop_factor=args.stop_factor,
    )
    outcome = result["outcome"]
    print(
        outcome["status"],
        f"run {run_id}:",
        f"{len(outcome['done_before'])} verified before,",
        f"{len(outcome['completed'])} completed,",
        f"{len(outcome['failed'])} failed,",
        f"{len(outcome['blocked'])} blocked,",
        f"{len(outcome['not_run_by_job'])} not run by job {args.job}",
    )
    print(result["run_dir"])
    reason = outcome["stop_reason"]
    if reason is not None:
        print("stopped:", reason["message"])
    if outcome["status"] == runner_engine.INTERRUPTED:
        sys.exit(INTERRUPTED_EXIT_CODE)
    if outcome["failed"]:
        sys.exit(FAILED_EXIT_CODE)
    if reason is not None and reason["kind"] == runner_stop.STOP_RULE:
        sys.exit(STOP_RULE_EXIT_CODE)


if __name__ == "__main__":
    main()
