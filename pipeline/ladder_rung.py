import argparse
import sys
from pathlib import Path

REFUSED_EXIT_CODE = 2
FAILED_EXIT_CODE = 1
INTERRUPTED_EXIT_CODE = 130
DESCRIPTION = (
    "Middle rung of the leakage ladder (D27 L13 B): leave-one-cv_group-out refits of turbidity "
    "and dissolved oxygen on the headline folds and complete-case rows, with the hyperparameters "
    "of the frozen BO unit of the same target, learner and set from the finished models run. No "
    "tuning, no floor units, not a headline unit; settings in config/ladder_rung.yaml. --plan "
    "lists the 288 units and writes plan files to --out-dir; it reads no data. --check-only "
    "checks the source run, the frozen BO done markers and hashes, the headline refit row counts "
    "and the split folds and prints counts only; it writes nothing. --run fits the units into "
    "<out-dir>/<run id from the config>; it refuses a dirty repository, a missing annotated tag "
    "prereg-rung-v1, a HEAD that is not the tagged commit, a config sha256 that differs from the "
    "value in the tag message, a bad frozen BO marker or hash, and any output folder that "
    "overlaps the source run. Real inputs need --run-real. Ctrl+C or SIGTERM once: running "
    "units finish, none start; twice: running units are discarded; --resume continues."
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
    mode.add_argument("--plan", action="store_true", help="list the rung units; reads no data")
    mode.add_argument(
        "--check-only",
        action="store_true",
        help="check the source run and inputs and print counts; writes nothing",
    )
    mode.add_argument("--run", action="store_true", help="fit the rung units")
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="folder for the plan files (--plan) or the runs folder that holds the run folder "
        "(--run, must be data/interim/validation_runner/runs of this repository); "
        "not needed with --check-only",
    )
    parser.add_argument(
        "--models-run-dir",
        type=Path,
        help="finished models run with the frozen BO units (models_v1); read only",
    )
    parser.add_argument("--splits-dir", type=Path, help="split files folder used by models_v1")
    parser.add_argument(
        "--run-real", action="store_true", help="allow the real run folder and the real tables"
    )
    parser.add_argument("--resume", action="store_true", help="continue the existing rung run")
    parser.add_argument(
        "--workers",
        action="append",
        help="LEARNER=N (repeatable) or N for every learner; defaults from "
        "config/validation_runner.yaml",
    )
    parser.add_argument(
        "--stop-after", type=int, help="stop cleanly after this many units (testing aid)"
    )
    return parser


def require(parser: argparse.ArgumentParser, args, names: list[str], mode: str) -> None:
    for name in names:
        if getattr(args, name) is None:
            parser.error(f"{mode} needs --{name.replace('_', '-')}")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.plan:
        require(parser, args, ["out_dir"], "--plan")
    if args.check_only:
        require(parser, args, ["models_run_dir", "splits_dir"], "--check-only")
    if args.run:
        require(parser, args, ["out_dir", "models_run_dir", "splits_dir"], "--run")
    from rivwq.validation import ladder_rung_plan as lp
    from rivwq.validation import ladder_rung_run as lr
    from rivwq.validation import runner_data, runner_engine, runner_guards
    from rivwq.validation import runner_plan as rp

    repo_root = rp.REPO_ROOT
    inputs = rp.load_inputs(repo_root)
    settings = inputs["runner"]
    rung = lp.load_rung_config()
    frozen = runner_guards.check_frozen_files(repo_root, settings["frozen_files"])
    print("frozen files match their tags:", ", ".join(f"{e['path']}@{e['tag']}" for e in frozen))
    plan = lp.build_rung_plan(rung, inputs)
    if args.plan:
        print(lp.plan_text(plan))
        for path in lp.write_plan(plan, args.out_dir, settings["files"]).values():
            print(path)
        return
    try:
        paths = [args.models_run_dir, args.splits_dir]
        if args.out_dir is not None:
            paths.append(args.out_dir)
        lr.assert_real_allowed(lr.real_reasons(repo_root, rung, paths), args.run_real)
        sources = runner_data.real_sources(repo_root, args.splits_dir, inputs)
        lr.assert_real_allowed(lr.real_reasons(repo_root, rung, paths, sources), args.run_real)
        if args.check_only:
            summary = lr.check_only(
                repo_root, rung, inputs, plan, args.models_run_dir, args.splits_dir
            )
            for line in lr.check_lines(summary):
                print(line)
            return
        job = lr.prepare_real_job(repo_root, rung, plan, settings, sources, args.models_run_dir)
        result = lr.execute_rung_run(
            repo_root,
            rung,
            plan,
            job,
            args.out_dir,
            rung["run_id"],
            args.resume,
            parse_workers(args.workers, settings["workers"]),
            settings,
            args.models_run_dir,
            stop_after=args.stop_after,
        )
    except (lr.RealDataError, runner_guards.GuardError, runner_engine.RunStateError) as error:
        print(f"refused: {error}", file=sys.stderr)
        sys.exit(REFUSED_EXIT_CODE)
    outcome = result["outcome"]
    print(
        outcome["status"],
        f"run {rung['run_id']}:",
        f"{len(outcome['done_before'])} verified before,",
        f"{len(outcome['completed'])} completed,",
        f"{len(outcome['failed'])} failed,",
        f"{len(outcome['blocked'])} blocked",
    )
    print(result["run_dir"])
    if outcome["status"] == runner_engine.INTERRUPTED:
        sys.exit(INTERRUPTED_EXIT_CODE)
    if outcome["failed"]:
        sys.exit(FAILED_EXIT_CODE)


if __name__ == "__main__":
    main()
