from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_inputs as ei
from rivwq.validation import ext_oot_inputs as eo
from rivwq.validation import ext_refit as er
from rivwq.validation import metrics, scoring
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, REFIT

GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
ROW_INDEX = sp.ROW_INDEX
PACKAGE = "e4"
OUT_OF_TIME_PACKAGE = "e4_oot"
BINNED = "binned"
UNBINNED = "unbinned"
METHODS = (BINNED, UNBINNED)
SCORE = "score"
OUTER_FOLD = "outer_fold"
SEED_WIDTHS = "seed_mean_widths"
POOLED = "pooled"
POOL_COLUMNS = [
    "target",
    "learner",
    "feature_set",
    OUTER_FOLD,
    er.INNER_FOLD,
    GROUP,
    ROW_INDEX,
    rm.SEED,
    rm.PREDICTION,
    SCORE,
]


class PoolError(ei.ExtensionInputError):
    pass


class OutputCopyError(eg.guards.GuardError):
    pass


def conformal_rank(n: int, level: float) -> int:
    share = Fraction(str(level))
    return -((-(n + 1) * share.numerator) // share.denominator)


def conformal_quantile(scores, level: float) -> float:
    values = np.sort(np.asarray(scores, dtype=float))
    rank = conformal_rank(len(values), level)
    if len(values) == 0 or rank > len(values):
        return float("inf")
    return float(values[rank - 1])


def bin_edges(predictions, bins: int) -> np.ndarray:
    return np.quantile(np.asarray(predictions, dtype=float), np.linspace(0.0, 1.0, bins + 1))


def calibration(predictions, scores, levels: list[float], bins: int) -> dict:
    predictions = np.asarray(predictions, dtype=float)
    scores = np.asarray(scores, dtype=float)
    edges = bin_edges(predictions, bins)
    bin_of = metrics.assign_bins(predictions, edges)
    found = {
        "edges": edges,
        "bin_rows": [int(np.sum(bin_of == number)) for number in range(bins)],
        "pool_rows": int(len(predictions)),
    }
    for level in levels:
        found[(BINNED, level)] = np.array(
            [conformal_quantile(scores[bin_of == number], level) for number in range(bins)]
        )
        found[(UNBINNED, level)] = conformal_quantile(scores, level)
    return found


def half_widths(predictions, found: dict, method: str, level: float) -> np.ndarray:
    values = np.asarray(predictions, dtype=float)
    if method == UNBINNED:
        return np.full(len(values), found[(UNBINNED, level)])
    return found[(BINNED, level)][metrics.assign_bins(values, found["edges"])]


def levels(config: dict) -> list[float]:
    return [float(level) for level in config["e4"]["nominal_coverage"]]


def plan(ctx: ei.Context) -> dict:
    config = ctx.config
    units, data_units, bo_units = [], {}, {}
    for target in config["e4"]["targets"]:
        for learner in ctx.learners():
            for name in config["e4"]["sets"]:
                for fold in ei.headline_folds(ctx, target):
                    bo = ei.headline_unit(ctx, BO, target, learner, name, fold)
                    unit = er.refit_unit(
                        PACKAGE, name, bo, bo.inner_folds, len(ctx.seeds()), bo.n_features
                    )
                    units.append(unit)
                    data_units[unit.unit_id] = bo
                    bo_units[unit.unit_id] = bo
    return {"units": units, "data_units": data_units, "bo_units": bo_units}


def job(ctx: ei.Context, planned: dict) -> er.RefitJob:
    entries = {unit_id: ei.bo_entry(ctx, bo) for unit_id, bo in planned["bo_units"].items()}
    return er.refit_job(
        ctx.sources,
        er.CODE_ROOT,
        ctx.runner(),
        PACKAGE,
        planned["data_units"],
        entries,
        inner=True,
    )


def read_unit(ctx: ei.Context, run_dir: Path, unit) -> tuple[pd.DataFrame, dict]:
    runner = ctx.runner()
    summary = ei.verified_summary(run_dir, unit, runner)
    path = (
        engine.unit_directory(run_dir, runner, unit.unit_id)
        / runner["models_job"]["predictions_file"]
    )
    with eg.ExtensionReadGuard(ctx.config, runner["forbidden_inputs"], ctx.paths.repo_root):
        frame = pd.read_parquet(path, columns=[*rm.PREDICTION_COLUMNS, er.INNER_FOLD])
    return frame, summary


def assert_pool(frame: pd.DataFrame, unit, summary: dict, seeds: list[int]) -> None:
    problems = []
    if (frame[GROUP].astype(str) == unit.fold).any():
        problems.append(
            f"{int((frame[GROUP].astype(str) == unit.fold).sum())} rows of the outer fold"
        )
    if (frame[GROUP].astype(str) != frame[er.INNER_FOLD].astype(str)).any():
        problems.append("rows whose group is not their inner fold")
    counts = {str(entry["fold"]): int(entry["test_rows"]) for entry in summary["inner_fold_rows"]}
    found = frame.groupby(er.INNER_FOLD)[ROW_INDEX].nunique().to_dict()
    if {str(key): int(value) for key, value in found.items()} != counts:
        problems.append("held-out rows per inner fold differ from the summary")
    counts = frame.groupby([er.INNER_FOLD, ROW_INDEX])[rm.SEED].agg(["size", "nunique"])
    wrong = (counts["size"] != len(seeds)) | (counts["nunique"] != len(seeds))
    if wrong.any() or not frame[rm.SEED].isin(seeds).all():
        problems.append("rows without exactly the seeds of the config")
    if not np.isfinite(frame[rm.PREDICTION].to_numpy(dtype=float)).all():
        problems.append("predictions not finite")
    if problems:
        raise PoolError(f"{unit.unit_id}: {'; '.join(problems)}")


def pool_rows(frame: pd.DataFrame, unit, observed: pd.Series) -> pd.DataFrame:
    values = observed.reindex(frame[ROW_INDEX].to_numpy())
    if values.isna().any():
        raise PoolError(f"{unit.unit_id}: {int(values.isna().sum())} pool rows without a value")
    pool = pd.DataFrame(
        {
            "target": unit.target,
            "learner": unit.learner,
            "feature_set": unit.feature_set,
            OUTER_FOLD: unit.fold,
            er.INNER_FOLD: frame[er.INNER_FOLD].astype(str).to_numpy(),
            GROUP: frame[GROUP].astype(str).to_numpy(),
            ROW_INDEX: frame[ROW_INDEX].to_numpy(dtype="int64"),
            rm.SEED: frame[rm.SEED].astype("int64").to_numpy(),
            rm.PREDICTION: frame[rm.PREDICTION].to_numpy(dtype=float),
        }
    )
    pool[SCORE] = np.abs(values.to_numpy(dtype=float) - pool[rm.PREDICTION].to_numpy())
    return pool


def fold_frames(ctx: ei.Context, target: str, progress) -> dict[str, pd.DataFrame]:
    frames = {}
    for fold in ei.headline_folds(ctx, target):
        data = ei.load_fold(ctx, ei.fold_unit(ctx, rp.HEADLINE, target, fold))
        (rows,) = data.folds
        frames[fold] = ei.held_out_frame(data, rows.test)
        progress.step()
    return frames


def interval_rows(observed, predictions: pd.DataFrame, pools: dict, config: dict) -> dict:
    found = {}
    for level in levels(config):
        for method in METHODS:
            covered, width, infinite = [], [], []
            for seed in predictions.columns:
                values = predictions[seed].to_numpy(dtype=float)
                half = half_widths(values, pools[int(seed)], method, level)
                covered.append(np.abs(np.asarray(observed, dtype=float) - values) <= half)
                width.append(2.0 * half)
                infinite.append(int(np.isinf(half).sum()))
            found[(level, method)] = {
                "covered": np.vstack(covered),
                "width": np.vstack(width),
                "infinite": infinite,
            }
    return found


def group_records(found: dict, labels: dict, rows: int) -> list[dict]:
    records = []
    for (level, method), parts in found.items():
        records.append(
            {
                **labels,
                "level": level,
                "method": method,
                "test_rows": rows,
                "coverage": float(parts["covered"].mean(axis=1).mean()),
                "mean_width": float(parts["width"].mean(axis=1).mean()),
                "seeds_averaged": int(parts["covered"].shape[0]),
                "infinite_half_widths": int(sum(parts["infinite"])),
                SEED_WIDTHS: parts["width"].mean(axis=1).tolist(),
            }
        )
    return records


def pool_record(labels: dict, seed: int, found: dict, config: dict) -> dict:
    record = {
        **labels,
        rm.SEED: seed,
        "pool_rows": found["pool_rows"],
        "bin_rows": scoring.joined(found["bin_rows"]),
        "bin_edges": scoring.joined([repr(float(edge)) for edge in found["edges"]]),
    }
    for level in levels(config):
        record[f"binned_quantiles_{level}"] = scoring.joined(
            [repr(float(value)) for value in found[(BINNED, level)]]
        )
        record[f"unbinned_quantile_{level}"] = found[(UNBINNED, level)]
    return record


def ratio_rows(records: pd.DataFrame, keys: list[str], config: dict) -> list[dict]:
    first, second = config["e4"]["sets"]
    rows = []
    for key, part in records.groupby(keys, sort=True):
        by_set = part.set_index("feature_set")
        if not {first, second} <= set(by_set.index):
            continue
        low = np.asarray(by_set.loc[first, SEED_WIDTHS], dtype=float)
        high = np.asarray(by_set.loc[second, SEED_WIDTHS], dtype=float)
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                f"mean_width_{first}": float(low.mean()),
                f"mean_width_{second}": float(high.mean()),
                f"width_ratio_{second}_over_{first}": float((high / low).mean()),
                "seeds_averaged": int(len(low)),
            }
        )
    return rows


def width_rows(coverage: pd.DataFrame, pooled: list[dict], config: dict) -> pd.DataFrame:
    keys = ["target", "learner", "level", "method", GROUP]
    rows = ratio_rows(coverage, keys, config)
    pooled_frame = pd.DataFrame(pooled).assign(**{GROUP: POOLED})
    rows += ratio_rows(pooled_frame, keys, config)
    return pd.DataFrame(rows)


def summary_rows(coverage: pd.DataFrame, pooled: list[dict], config: dict, minimum: int) -> list:
    margin = float(config["e4"]["below_nominal_margin"])
    found = []
    pooled_frame = pd.DataFrame(pooled)
    keys = ["target", "learner", "feature_set", "level", "method"]
    for key, part in coverage.groupby(keys, sort=True):
        included = part[part["test_rows"] >= minimum]
        record = dict(zip(keys, key, strict=True))
        match = pooled_frame
        for name, value in record.items():
            match = match[match[name] == value]
        record.update(
            {
                "pooled_coverage": float(match["pooled_coverage"].iloc[0]),
                "pooled_mean_width": float(match["pooled_mean_width"].iloc[0]),
                "macro_coverage_included_groups": float(included["coverage"].mean()),
                "included_groups": int(len(included)),
                "groups_below_nominal_minus_margin": int(
                    (included["coverage"] < record["level"] - margin).sum()
                ),
                "below_nominal_flag": config["e4"]["below_nominal_flag"],
            }
        )
        found.append(record)
    return found


def pooled_record(labels: dict, level: float, method: str, parts: list[dict]) -> dict:
    covered = np.hstack([part["covered"] for part in parts])
    width = np.hstack([part["width"] for part in parts])
    return {
        **labels,
        "level": level,
        "method": method,
        "pooled_coverage": float(covered.mean(axis=1).mean()),
        "pooled_mean_width": float(width.mean(axis=1).mean()),
        SEED_WIDTHS: width.mean(axis=1).tolist(),
    }


def logo_target(ctx, run_dir, planned, target, progress) -> dict:
    config, seeds = ctx.config, ctx.seeds()
    frames = fold_frames(ctx, target, progress)
    observed = pd.concat(frames.values()).set_index(ROW_INDEX)[OBSERVED]
    found = {"coverage": [], "pools": [], "pool_rows": [], "pooled": []}
    by_id = {unit.unit_id: unit for unit in planned["units"]}
    for learner in ctx.learners():
        for name in config["e4"]["sets"]:
            parts: dict = {}
            for fold, rows in frames.items():
                unit = by_id[er.unit_id(PACKAGE, target, learner, name, fold)]
                frame, summary = read_unit(ctx, run_dir, unit)
                assert_pool(frame, unit, summary, seeds)
                pool = pool_rows(frame, unit, observed)
                found["pool_rows"].append(pool)
                labels = {"target": target, "learner": learner, "feature_set": name}
                pools = {}
                for seed in seeds:
                    chosen = pool[pool[rm.SEED] == seed]
                    pools[seed] = calibration(
                        chosen[rm.PREDICTION], chosen[SCORE], levels(config), config["e4"]["bins"]
                    )
                    found["pools"].append(
                        pool_record({**labels, OUTER_FOLD: fold}, seed, pools[seed], config)
                    )
                source = ei.headline_unit(ctx, REFIT, target, learner, name, fold)
                wide = ei.unit_predictions(ctx, ctx.paths.models_run_dir, source, rows, True)
                intervals = interval_rows(rows[OBSERVED], wide, pools, config)
                found["coverage"] += group_records(intervals, {**labels, GROUP: fold}, len(rows))
                for key, value in intervals.items():
                    parts.setdefault(key, []).append(value)
                progress.step()
            for (level, method), pieces in parts.items():
                found["pooled"].append(
                    pooled_record(
                        {"target": target, "learner": learner, "feature_set": name},
                        level,
                        method,
                        pieces,
                    )
                )
    return found


def tables(found: dict, ctx: ei.Context, out_of_time: bool) -> dict[str, pd.DataFrame]:
    config = ctx.config
    minimum = ctx.values["validation"]["min_rows"]
    coverage = pd.DataFrame(found["coverage"])
    result = {
        "pools": pd.DataFrame(found["pools"]),
        "summary": pd.DataFrame(summary_rows(coverage, found["pooled"], config, minimum)),
        "coverage": coverage.drop(columns=[SEED_WIDTHS]),
        "width": width_rows(coverage, found["pooled"], config),
    }
    return {name: ei.with_status(frame, config, out_of_time) for name, frame in result.items()}


def e4_tables(ctx: ei.Context, run_dir: Path, planned: dict) -> dict:
    config = ctx.config
    found = {"coverage": [], "pools": [], "pool_rows": [], "pooled": []}
    total = sum(
        len(ei.headline_folds(ctx, target)) * (1 + len(ctx.learners()) * len(config["e4"]["sets"]))
        for target in config["e4"]["targets"]
    )
    with scoring.Progress("e4 folds", total) as progress:
        for target in config["e4"]["targets"]:
            part = logo_target(ctx, run_dir, planned, target, progress)
            for key in found:
                found[key] += part[key]
    result = tables(found, ctx, False)
    result["pool_file"] = pd.concat(found["pool_rows"], ignore_index=True)[POOL_COLUMNS]
    return result


def e4_output_check(ctx: ei.Context, given: str | None) -> dict:
    folder = ctx.paths.out_dir / PACKAGE
    checksums = ctx.config["outputs"]["checksums"]
    listing = folder / checksums
    if given is None or not ec.SHA256.match(str(given)):
        raise OutputCopyError("e4_oot needs --e4-sha256 with the sha256 printed by the e4 run")
    if not listing.is_file():
        raise OutputCopyError(f"{listing} is missing; copy the finished e4 folder first")
    found = primary_module.file_sha256(listing)
    if found != given:
        raise OutputCopyError(
            f"{listing} sha256 {found[:12]} differs from --e4-sha256 {given[:12]}"
        )
    needed = [ctx.config["e4"]["pool_file"], ctx.config["outputs"]["provenance"]]
    checked = eg.assert_checksums(folder, checksums, needed)
    return {"sha256": found, "files": checked["files"]}


def read_pool(ctx: ei.Context) -> pd.DataFrame:
    path = ctx.paths.out_dir / PACKAGE / ctx.config["e4"]["pool_file"]
    rules = ctx.runner()["forbidden_inputs"]
    with eg.ExtensionReadGuard(ctx.config, rules, ctx.paths.repo_root):
        return pd.read_parquet(path, columns=POOL_COLUMNS)


def e4_oot_tables(ctx: ei.Context) -> dict[str, pd.DataFrame]:
    config, seeds = ctx.config, ctx.seeds()
    pool = read_pool(ctx)
    rows_all = eo.scenario_rows(ctx, OUT_OF_TIME_PACKAGE)
    found = {"coverage": [], "pools": [], "pooled": []}
    steps = len(config["e4"]["targets"]) * len(ctx.learners()) * len(config["e4"]["sets"])
    with scoring.Progress("e4 out-of-time units", steps) as progress:
        for target in config["e4"]["targets"]:
            rows = eo.target_rows(rows_all, target)
            for learner in ctx.learners():
                for name in config["e4"]["sets"]:
                    labels = {"target": target, "learner": learner, "feature_set": name}
                    chosen = pool[
                        (pool["target"] == target)
                        & (pool["learner"] == learner)
                        & (pool["feature_set"] == name)
                    ]
                    pools = {}
                    for seed in seeds:
                        part = chosen[chosen[rm.SEED] == seed]
                        pools[seed] = calibration(
                            part[rm.PREDICTION], part[SCORE], levels(config), config["e4"]["bins"]
                        )
                        counts = part[ROW_INDEX].value_counts()
                        record = pool_record(labels, seed, pools[seed], config)
                        record["pool_distinct_rows"] = int(len(counts))
                        record["pool_row_repeat_max"] = int(counts.max()) if len(counts) else 0
                        found["pools"].append(record)
                    wide = eo.unit_predictions(
                        ctx, OUT_OF_TIME_PACKAGE, target, learner, name, rows
                    )
                    pieces: dict = {}
                    for group, part in rows.groupby(GROUP, sort=True):
                        intervals = interval_rows(
                            part[OBSERVED], wide.loc[part.index], pools, config
                        )
                        found["coverage"] += group_records(
                            intervals, {**labels, GROUP: group}, len(part)
                        )
                        for key, value in intervals.items():
                            pieces.setdefault(key, []).append(value)
                    for (level, method), parts in pieces.items():
                        found["pooled"].append(pooled_record(labels, level, method, parts))
                    progress.step()
    result = tables(found, ctx, True)
    for frame in result.values():
        frame["scenario"] = config["e4"]["out_of_time"]["scenario"]
        frame["pool"] = config["e4"]["out_of_time"]["pool"]
    return result
