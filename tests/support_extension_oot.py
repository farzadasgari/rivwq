from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.matching import primary as primary_module
from rivwq.validation import ext_check as ech
from rivwq.validation import ext_e4 as e4
from rivwq.validation import oot_job as oj
from rivwq.validation import runner_models as rm
from rivwq.validation import splits as sp
from rivwq.validation.runner_jobs import json_bytes
from tests import support_extension as sx

SEED = 20261126
GROUPS = {
    "kansas": ["06887500", "06888990"],
    "ohio": ["03216070", "03612600"],
    "taku": ["15041200"],
}
ROWS_PER_STATION = {"06887500": 30, "06888990": 25, "03216070": 20, "03612600": 22, "15041200": 12}
NOISE = {"Full": 0.15, "R": 0.35}
RUN_MODE = "out-of-time run"


def observed_values(rng: np.random.Generator, target: str, size: int) -> np.ndarray:
    if target == "turbidity":
        return 10.0 ** rng.uniform(0.0, 3.0, size)
    return rng.uniform(2.0, 12.0, size)


def oot_test_rows(targets: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows, number = [], 0
    for target in targets:
        for group, stations in GROUPS.items():
            for site in stations:
                for day in range(ROWS_PER_STATION[site]):
                    raw = float(observed_values(rng, target, 1)[0])
                    rows.append(
                        {
                            sp.ROW_INDEX: number,
                            sp.SITE: site,
                            sp.DATE: pd.Timestamp(2025, 1, 1) + pd.Timedelta(days=3 * day),
                            "system_index": f"S2_{site}_{day}",
                            sp.TARGET: target,
                            sp.CV_GROUP: group,
                            sp.YEAR: 2025,
                            "approval": "approved" if day % 3 else "provisional",
                            "spacecraft": "S2C",
                            "observed_raw": raw,
                            "observed": np.log10(raw) if target == "turbidity" else raw,
                        }
                    )
                    number += 1
    return pd.DataFrame(rows)


def unit_frame(
    rows: pd.DataFrame, target: str, feature_set: str, seeds: list[int], rng
) -> pd.DataFrame:
    chosen = rows[rows[sp.TARGET] == target]
    scale = sx.inputs()["settings"]["targets"][target]["scale"]
    parts = []
    for seed in seeds:
        part = chosen[
            [sp.ROW_INDEX, sp.SITE, sp.DATE, "system_index", sp.TARGET, sp.CV_GROUP]
        ].copy()
        part[rm.FOLD] = "oot"
        part[rm.SEED] = pd.array([seed] * len(part), dtype="Int64")
        noise = rng.normal(0.0, NOISE[feature_set], len(part))
        part[rm.PREDICTION] = chosen["observed"].to_numpy() + noise
        part[rm.TARGET_SCALE] = scale
        part["run_mode"] = RUN_MODE
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def rating_frame(rows: pd.DataFrame, rng) -> pd.DataFrame:
    parts = []
    for option in ("A", "B"):
        part = rows[[sp.ROW_INDEX, sp.TARGET, sp.SITE]].copy()
        part["option"] = option
        part["rating_status"] = "rated"
        part["prediction"] = rows["observed"].to_numpy() + rng.normal(0.0, 0.5, len(rows))
        part["extrapolated"] = pd.array([False] * len(rows), dtype="boolean")
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def oot_files(targets: list[str] | None = None) -> dict[str, bytes]:
    config, values, runner = sx.config(), sx.real_values(), sx.runner()
    targets = targets or list(config["common"]["targets"])
    rng = np.random.default_rng(SEED + 1)
    rows = oot_test_rows(targets)
    files = {
        values["out_of_time"]["test_rows"]: rm.parquet_bytes(rows),
        values["out_of_time"]["rating_predictions"]: rm.parquet_bytes(rating_frame(rows, rng)),
    }
    seeds = sx.inputs()["settings"]["learners"]["seeds"]
    units_dir, name = runner["files"]["units_dir"], values["out_of_time"]["unit_predictions"]
    for target in targets:
        for learner in config["common"]["learners"]:
            for feature_set in ("R", "Full"):
                unit_id = oj.unit_id(target, learner, feature_set)
                frame = unit_frame(rows, target, feature_set, seeds, rng)
                files[f"{units_dir}/{unit_id}/{name}"] = rm.parquet_bytes(frame)
    files["counts.json"] = json_bytes({"synthetic": True})
    return files


def write_run(synthetic: sx.Synthetic, files: dict[str, bytes] | None = None) -> dict:
    paths = synthetic.paths
    if paths.oot_run_dir.exists():
        shutil.rmtree(paths.oot_run_dir)
    return sx.write_oot_run(paths.oot_run_dir, paths.oot_ledger, files or oot_files())


def pool_frame(rows: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 2)
    config = sx.config()
    parts = []
    for target in config["e4"]["targets"]:
        for learner in config["common"]["learners"]:
            for feature_set in config["e4"]["sets"]:
                for seed in sx.inputs()["settings"]["learners"]["seeds"]:
                    prediction = rng.normal(1.0, 0.5, rows)
                    parts.append(
                        pd.DataFrame(
                            {
                                "target": target,
                                "learner": learner,
                                "feature_set": feature_set,
                                e4.OUTER_FOLD: "kansas",
                                "inner_fold": "ohio",
                                sp.CV_GROUP: "ohio",
                                sp.ROW_INDEX: np.arange(rows, dtype="int64"),
                                rm.SEED: seed,
                                rm.PREDICTION: prediction,
                                e4.SCORE: np.abs(rng.normal(0.0, NOISE[feature_set], rows)),
                            }
                        )
                    )
    return pd.concat(parts, ignore_index=True)[e4.POOL_COLUMNS]


def write_e4_output(out_dir: Path, pool: pd.DataFrame | None = None) -> str:
    config = sx.config()
    folder = out_dir / e4.PACKAGE
    folder.mkdir(parents=True)
    (folder / config["e4"]["pool_file"]).write_bytes(
        rm.parquet_bytes(pool if pool is not None else pool_frame())
    )
    (folder / config["outputs"]["provenance"]).write_bytes(
        json_bytes({"package": "e4", "synthetic": True})
    )
    names = [config["e4"]["pool_file"], config["outputs"]["provenance"]]
    sx.write_checksum_list_named(folder, names, config["outputs"]["checksums"])
    return primary_module.file_sha256(folder / config["outputs"]["checksums"])


def needed_names() -> list[str]:
    return ech.oot_needed_files(sx.config(), sx.real_values(), sx.runner())
