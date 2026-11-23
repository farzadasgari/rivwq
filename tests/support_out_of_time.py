from __future__ import annotations

import copy
import functools
import hashlib
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import yaml

from rivwq.validation import oot_config as oc
from rivwq.validation import oot_job as oj
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_run as orun
from rivwq.validation import rating_baseline as rb
from rivwq.validation import rating_baseline_run as rbr
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_model_data as md
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from tests import support_ladder_rung as slr
from tests import support_oot_inputs as soi
from tests import support_rating_baseline as srb
from tests import support_runner as support
from tests import support_runner_models as sm

REPO_ROOT = support.REPO_ROOT
ENTRY = REPO_ROOT / "pipeline" / "out_of_time.py"
TARGETS = ["turbidity", "dissolved_oxygen", "fchl"]
SPACECRAFT = ["S2A", "S2B", "S2C"]
BASE_VALUES = {"turbidity": 10.0, "dissolved_oxygen": 8.0, "fchl": 2.0}
STEP_VALUES = {"turbidity": 1.0, "dissolved_oxygen": 0.1, "fchl": 0.2}
LABELS_TEXT = "target,label\nturbidity,clear_gain\ndissolved_oxygen,unclear\n"
WORKERS = 3
REPO_CONFIGS = [oc.CONFIG_NAME, oc.SCENARIOS_NAME, oc.RATING_NAME]


@functools.cache
def config() -> dict:
    return oc.load_config()


def fresh_config() -> dict:
    return copy.deepcopy(config())


def inputs() -> dict:
    return support.inputs()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sealed_table() -> pd.DataFrame:
    sites = inputs()["sites"]
    rows = []
    for site_no in soi.SITES:
        info = sites[site_no]
        for position, day in enumerate(soi.SCENE_DAYS[site_no]):
            for target in TARGETS:
                rows.append(
                    {
                        "site_no": site_no,
                        "target": target,
                        "utc_date": pd.Timestamp(day),
                        "system_index": soi.scene_id(site_no, day),
                        "site_layer": info["layer"],
                        "cv_group": info["cv_group"],
                        "qc_level": inputs()["settings"]["scope"]["qc_level"],
                        "time_utc": pd.Timestamp(day, tz="UTC")
                        + pd.Timedelta(hours=soi.SCENE_HOUR),
                        "approval": "provisional" if position % 3 == 0 else "approved",
                        "spacecraft": SPACECRAFT[position % 3],
                        "value": BASE_VALUES[target] + STEP_VALUES[target] * position,
                    }
                )
    return pd.DataFrame(rows)


def write_sealed_inputs(root: Path, table: pd.DataFrame | None = None) -> dict:
    table_path = root / "matched" / "matched_overpass_sealed_2025_plus.parquet"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    (sealed_table() if table is None else table).to_parquet(table_path, index=False)
    bands = soi.write_band_files(root)
    usgs = soi.write_usgs_files(root)
    allowed = [
        {
            "name": "overpass_table",
            "path": "matched/" + table_path.name,
            "sha256": sha256(table_path),
        }
    ]
    for path in bands:
        site_no, year = path.parent.name, path.stem[-4:]
        allowed.append(
            {
                "name": f"gee_{site_no}_{year}",
                "path": str(path.relative_to(root)),
                "sha256": sha256(path),
            }
        )
    for site_no, paths in usgs.items():
        for path in paths:
            year = path.stem[-4:]
            if int(year) >= 2025:
                allowed.append(
                    {
                        "name": f"usgs_{site_no}_{year}",
                        "path": str(path.relative_to(root)),
                        "sha256": sha256(path),
                    }
                )
    return {"table": table_path, "bands": bands, "usgs": usgs, "allowed": allowed}


def with_approval(table: pd.DataFrame) -> pd.DataFrame:
    frame = table.copy()
    frame["approval"] = ["provisional" if k % 4 == 0 else "approved" for k in range(len(frame))]
    frame["spacecraft"] = [SPACECRAFT[k % 2] for k in range(len(frame))]
    frame["time_utc"] = pd.to_datetime(frame["utc_date"]).dt.tz_localize("UTC") + pd.Timedelta(
        hours=17
    )
    return frame


def training_sources(root: Path) -> rd.Sources:
    sources = srb.synthetic_sources(root / "train")
    frame = with_approval(pd.read_parquet(sources.modelling_table))
    return sm.copied_sources(sources, root / "train_copy", frame)


def frozen_rows(sources: rd.Sources) -> dict[str, int]:
    rows = {}
    for target in TARGETS:
        unit = orun.otr.rehearsal_unit(inputs(), target)
        rows[target] = int(len(md.load_unit_data(unit, sources, inputs()).rows))
    return rows


def write_models_run(run_dir: Path, rows: dict[str, int]) -> None:
    runner = support.settings()
    files = runner["files"]
    for unit in ol.frozen_units(inputs(), config()):
        best = {runner["bo_best_key"]: slr.BEST_PARAMS[unit.learner]}
        summary = {"rows_used": rows[unit.target], "kind": "bo"}
        content = {
            files["bo_best_hyperparameters"]: json_bytes(best),
            files["bo_trial_log"]: b'{"number": 0}\n',
            files["summary"]: json_bytes(summary),
        }
        slr.write_unit(engine.unit_directory(run_dir, runner, unit.unit_id), unit.unit_id, content)


def write_ratings(root: Path, sources: rd.Sources) -> dict[str, Path]:
    folders = {}
    for mode in (oc.FINAL, oc.REHEARSAL):
        folder = root / f"rating_{mode}"
        rbr.run(sources, inputs(), rb.load_config(), rbr.REHEARSAL, folder, False)
        folders[mode] = folder
    return folders


def rating_sha256(folder: Path) -> dict[str, str]:
    return {name: sha256(folder / name) for name in [*oc.RATING_FILES, "provenance.json"]}


@dataclass(frozen=True)
class Synthetic:
    root: Path
    paths: ol.RunPaths
    sources: rd.Sources
    expected: dict
    sealed: dict


def write_repo(repo: Path, allowed: list[dict]) -> Path:
    sm.clean_repo(repo)
    for name in REPO_CONFIGS:
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, target)
    (repo / "allow.yaml").write_text(yaml.safe_dump({"allowed": allowed}, sort_keys=False), "utf-8")
    (repo / ".gitignore").write_text("data/\n", encoding="utf-8")
    support.git(repo, "add", ".")
    support.git(repo, "commit", "--quiet", "-m", "add out-of-time configs")
    return repo


def build(root: Path) -> Synthetic:
    sealed = write_sealed_inputs(root)
    sources = training_sources(root)
    rows = frozen_rows(sources)
    write_models_run(root / "models_v1", rows)
    ratings = write_ratings(root, sources)
    labels = root / "labels" / "labels.csv"
    labels.parent.mkdir(parents=True)
    labels.write_text(LABELS_TEXT, encoding="utf-8")
    sibling = root / "matched" / "matched_overpass_2018_2024.parquet"
    pd.read_parquet(sources.modelling_table).to_parquet(sibling, index=False)
    repo = write_repo(root / "repo", sealed["allowed"])
    paths = ol.RunPaths(
        repo,
        repo / oc.CONFIG_NAME,
        repo / "allow.yaml",
        root,
        repo / oc.SCENARIOS_NAME,
        repo / oc.RATING_NAME,
        root / "usgs" / "tidy",
        root / "models_v1",
        ratings[oc.FINAL],
        ratings[oc.REHEARSAL],
        labels,
        root / "ledgers",
        root / "out" / "oot_v1",
        sibling,
    )
    expected = {
        "rows_used": rows,
        "rating": {mode: rating_sha256(folder) for mode, folder in ratings.items()},
        "labels_sha256": sha256(labels),
    }
    return Synthetic(root, paths, sources, expected, sealed)


def context(synthetic: Synthetic, **values) -> orun.Context:
    base = orun.Context(
        synthetic.paths,
        synthetic.sources,
        inputs(),
        config(),
        False,
        oc.workers(config(), WORKERS),
        show_progress=False,
        expected=synthetic.expected,
    )
    return replace(base, **values)


def current_values(synthetic: Synthetic) -> dict:
    ctx = context(synthetic)
    frozen = ol.frozen_bo_check(
        synthetic.paths, inputs(), config(), synthetic.expected["rows_used"]
    )
    rating = ol.rating_hashes(synthetic.paths, synthetic.expected, oc.FINAL)
    allowed = ol.check_allowed_hashes(ctx.paths)
    return ol.current_values(ctx.paths, config(), allowed[oc.SEALED_NAME], frozen["digest"], rating)


def tag(synthetic: Synthetic, values: dict | None = None, annotated: bool = True) -> None:
    lines = ol.tag_message_lines(config(), values or current_values(synthetic))
    name = config()["release"]["tag"]
    repo = synthetic.paths.repo_root
    if annotated:
        support.git(repo, "tag", "-a", name, "-m", "\n".join(["out-of-time test", "", *lines]))
    else:
        support.git(repo, "tag", name)


def with_out_dir(synthetic: Synthetic, out_dir: Path) -> Synthetic:
    return replace(synthetic, paths=replace(synthetic.paths, out_dir=out_dir))


def copied(synthetic: Synthetic, root: Path) -> Synthetic:
    shutil.copytree(synthetic.root, root, symlinks=True, dirs_exist_ok=True)
    old, new = str(synthetic.root), str(root)
    fields = {
        name: Path(str(value).replace(old, new)) for name, value in vars(synthetic.paths).items()
    }
    paths = ol.RunPaths(**fields)
    sources = replace(
        synthetic.sources,
        modelling_table=Path(str(synthetic.sources.modelling_table).replace(old, new)),
        covariates_table=Path(str(synthetic.sources.covariates_table).replace(old, new)),
        tidy_dir=Path(str(synthetic.sources.tidy_dir).replace(old, new)),
        splits_dir=Path(str(synthetic.sources.splits_dir).replace(old, new)),
    )
    return Synthetic(root, paths, sources, synthetic.expected, synthetic.sealed)


def unit_files(out_dir: Path) -> list[Path]:
    return sorted(
        (out_dir / support.settings()["files"]["units_dir"]).glob("*/predictions.parquet")
    )


def listing(folder: Path) -> dict[str, str]:
    skipped = {"progress.json", "run.lock", "run_manifest.json", "sha256sums.txt", "plan.csv"}
    return {
        path.relative_to(folder).as_posix(): sha256(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
        and path.name not in skipped
        and path.name not in ("summary.json", "_done.json")
    }


def model_units() -> list:
    units, _, _ = oj.plan_units(inputs(), config())
    return units


def cli(*args: str, timeout: float = 300, entry: Path = ENTRY) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(entry), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )


def ledger_sha256(synthetic: Synthetic) -> str:
    return sha256_bytes(ol.ledger_path(synthetic.paths, config()).read_bytes())
