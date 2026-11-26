from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_inputs as ei
from rivwq.validation import oot_job as oj
from rivwq.validation import out_of_time_scenarios as scen
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_models as rm
from rivwq.validation import scoring
from rivwq.validation import splits as sp

CODE_ROOT = ech.CODE_ROOT
APPROVAL = "approval"
TEST_ROW_COLUMNS = [
    sp.ROW_INDEX,
    sp.SITE,
    sp.DATE,
    sp.CV_GROUP,
    sp.TARGET,
    sp.YEAR,
    APPROVAL,
    scoring.OBSERVED,
    scoring.OBSERVED_RAW,
]
RATING_COLUMNS = [sp.ROW_INDEX, sp.TARGET, "option", "rating_status", "prediction"]
RATED = "rated"


class PredictionRowsError(eg.guards.GuardError):
    pass


def section(package: str) -> str:
    return ech.oot_section(package)


def allowed(ctx: ei.Context, package: str) -> list[Path]:
    return ech.oot_allowed_paths(ctx.paths, ctx.config, ctx.values, ctx.runner(), package)


def guard(ctx: ei.Context, package: str) -> eg.ExtensionReadGuard:
    rules = ctx.runner()["forbidden_inputs"]
    return eg.ExtensionReadGuard(ctx.config, rules, ctx.paths.repo_root, allowed(ctx, package))


def assert_run(ctx: ei.Context, package: str) -> dict:
    paths, config, values, runner = ctx.paths, ctx.config, ctx.values, ctx.runner()
    if not paths.oot_run_dir.is_dir():
        raise eg.RunRecordError(f"{package} needs the out-of-time run folder {paths.oot_run_dir}")
    names = ech.oot_parsed_files(config, values, runner, package)
    permitted = set(allowed(ctx, package))
    rules = runner["forbidden_inputs"]
    for path in permitted:
        eg.assert_read_allowed(path, config, rules, paths.repo_root, permitted)
    manifest = eg.read_manifest(paths.oot_run_dir, runner)
    run = eg.assert_manifest(manifest, eg.FINAL_MODE, len(ech.oot_unit_ids(config, package)))
    checksums = values["out_of_time"]["checksums"]
    needed = [name for name in names if name != checksums]
    checked = eg.assert_checksums(paths.oot_run_dir, checksums, needed)
    ledger = eg.hash_file(paths.oot_ledger, config, rules, paths.repo_root, permitted)
    eg.assert_manifest_ledger(manifest, ledger)
    return {
        "run": run,
        "hashed_files": checked["files"],
        "checksums_sha256": checked["sha256"],
        "ledger_sha256": ledger,
        "parsed_files": names,
    }


def wording(checked: dict) -> str:
    return (
        f"hashed all {checked['hashed_files']} files listed in sha256sums.txt and the ledger; "
        f"parsed only these {len(checked['parsed_files'])} files: "
        f"{', '.join(checked['parsed_files'])}"
    )


def scenario_rows(ctx: ei.Context, package: str) -> pd.DataFrame:
    path = ctx.paths.oot_run_dir / ctx.values["out_of_time"]["test_rows"]
    with guard(ctx, package):
        frame = pd.read_parquet(path, columns=TEST_ROW_COLUMNS)
    frame[sp.SITE] = frame[sp.SITE].astype(str)
    scenario = ctx.config[section(package)]["out_of_time"]["scenario"]
    scenarios = scen.load_config(CODE_ROOT / scen.CONFIG_NAME)
    return scen.scenario_rows(frame, scenarios)[scenario]


def assert_prediction_rows(unit_id: str, frame: pd.DataFrame, index: pd.Index, seeds) -> None:
    rows = frame[sp.ROW_INDEX].to_numpy(dtype="int64")
    values = pd.to_numeric(frame[rm.PREDICTION], errors="coerce")
    problems = []
    expected = pd.MultiIndex.from_product([index.to_numpy(dtype="int64"), list(seeds)])
    seed_values = pd.to_numeric(frame[rm.SEED], errors="coerce")
    if seed_values.isna().any():
        problems.append("a refit row has no seed")
    found = pd.MultiIndex.from_arrays([rows, seed_values.fillna(-1).astype("int64")])
    if found.duplicated().any():
        problems.append(f"{int(found.duplicated().sum())} repeated rows")
    missing = len(expected.difference(found))
    extra = len(found.difference(expected))
    if missing or extra:
        problems.append(f"{missing} expected rows missing, {extra} rows not expected")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        problems.append(
            f"{int((~np.isfinite(values.to_numpy(dtype=float))).sum())} predictions not finite"
        )
    if problems:
        raise PredictionRowsError(f"{unit_id}: {'; '.join(problems)}")


def by_seed(frame: pd.DataFrame, index: pd.Index, seeds: list[int]) -> pd.DataFrame:
    table = frame.pivot(index=sp.ROW_INDEX, columns=rm.SEED, values=rm.PREDICTION)
    table.columns = [int(seed) for seed in table.columns]
    return table.reindex(index=index, columns=seeds)


def unit_predictions(
    ctx: ei.Context, package: str, target: str, learner: str, name: str, rows: pd.DataFrame
) -> pd.DataFrame:
    unit_id = oj.unit_id(target, learner, name)
    folder = engine.unit_directory(ctx.paths.oot_run_dir, ctx.runner(), unit_id)
    path = folder / ctx.values["out_of_time"]["unit_predictions"]
    with guard(ctx, package):
        frame = pd.read_parquet(path, columns=rm.PREDICTION_COLUMNS)
    frame = frame[frame[sp.ROW_INDEX].isin(rows.index)]
    assert_prediction_rows(unit_id, frame, rows.index, ctx.seeds())
    return by_seed(frame, rows.index, ctx.seeds())


def target_rows(rows: pd.DataFrame, target: str) -> pd.DataFrame:
    chosen = rows[rows[sp.TARGET] == target].set_index(sp.ROW_INDEX).sort_index()
    if not chosen.index.is_unique:
        raise PredictionRowsError(f"{target}: test rows repeat a row index")
    return chosen


def rating_predictions(ctx: ei.Context, package: str, target: str, rows: pd.DataFrame) -> pd.Series:
    path = ctx.paths.oot_run_dir / ctx.values["out_of_time"]["rating_predictions"]
    option = ctx.config[section(package)]["out_of_time"]["rating_option"]
    with guard(ctx, package):
        frame = pd.read_parquet(path, columns=RATING_COLUMNS)
    chosen = frame[(frame[sp.TARGET] == target) & (frame["option"] == option)]
    chosen = chosen.set_index(sp.ROW_INDEX)
    if not chosen.index.is_unique:
        raise PredictionRowsError(f"{target}: rating {option} repeats a row index")
    missing = rows.index.difference(chosen.index)
    if len(missing):
        raise PredictionRowsError(f"{target}: {len(missing)} test rows have no rating {option} row")
    rated = chosen.loc[rows.index]
    values = rated["prediction"].where(rated["rating_status"] == RATED)
    return values.astype(float)
