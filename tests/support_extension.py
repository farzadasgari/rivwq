from __future__ import annotations

import copy
import functools
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_inputs as ei
from rivwq.validation import ext_refit as er
from rivwq.validation import metrics, scoring
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from rivwq.validation.runner_unit import BO
from tests import support_ladder_rung as rs
from tests import support_runner as support

REPO_ROOT = support.REPO_ROOT
ENTRY = REPO_ROOT / "pipeline" / "extension.py"
SYNTHETIC_SEED = 20261125
SET_NOISE = {"Full": 0.3, "O": 0.45, "R": 0.6, "S": 0.8, "S_H": 0.7, "O_S": 0.4}
LABELS_BYTES = b"target,label\nturbidity,clear_gain\ndissolved_oxygen,unclear\n"
BEST_OBJECTIVE = 0.25
FOLD_SCORE_PAIRS = [("Full", "R"), ("R", "S"), ("O", "R"), ("S_H", "S")]
OOT_LEDGER_BYTES = b'{"tag": "synthetic out-of-time tag"}\n'
BUILT: dict = {}
TARGET_DRAWS = {
    "turbidity": lambda rng, size: 10.0 ** rng.uniform(0.0, 3.0, size),
    "dissolved_oxygen": lambda rng, size: rng.uniform(2.0, 12.0, size),
}


@functools.cache
def config() -> dict:
    return ec.load_config()


def fresh_config() -> dict:
    return copy.deepcopy(config())


def inputs() -> dict:
    return support.inputs()


def runner() -> dict:
    return inputs()["runner"]


@functools.cache
def real_values() -> dict:
    return ec.assert_config(config())


@functools.cache
def plan_units() -> tuple:
    return tuple(support.plan().units)


def groups() -> dict:
    return ech.needed_units(list(plan_units()), config())


def unit_dir(run_dir: Path, unit_id: str) -> Path:
    return engine.unit_directory(run_dir, runner(), unit_id)


class FoldCache:
    def __init__(self, sources: rd.Sources):
        self.sources = sources
        self.data: dict = {}

    def get(self, unit) -> md.UnitData:
        key = (unit.kind == BO, unit.scenario, unit.target, unit.fold)
        if key not in self.data:
            source = replace(unit, feature_set="Full")
            self.data[key] = md.load_unit_data(source, self.sources, inputs())
        return self.data[key]


def refit_predictions(unit, data: md.UnitData, rng: np.random.Generator) -> pd.DataFrame:
    (fold,) = data.folds
    center = data.values.loc[fold.test].to_numpy()
    scale = SET_NOISE[unit.feature_set]
    parts = [
        rm.prediction_frame(unit, data, fold.test, seed, center + rng.normal(0, scale, len(center)))
        for seed in scoring.seeds(inputs()["settings"])
    ]
    return pd.concat(parts, ignore_index=True)


def refit_files(unit, data: md.UnitData, rng: np.random.Generator) -> dict[str, bytes]:
    (fold,) = data.folds
    summary = {
        "unit_id": unit.unit_id,
        "kind": unit.kind,
        "train_rows": int(len(fold.train)),
        "test_rows": int(len(fold.test)),
        "seeds": scoring.seeds(inputs()["settings"]),
        "hyperparameters_from": unit.depends_on,
    }
    return {
        runner()["models_job"]["predictions_file"]: rm.parquet_bytes(
            refit_predictions(unit, data, rng)
        ),
        runner()["files"]["summary"]: json_bytes(summary),
    }


def bo_files(unit, data: md.UnitData) -> dict[str, bytes]:
    files = runner()["files"]
    best = {
        runner()["bo_best_key"]: rs.BEST_PARAMS[unit.learner],
        "best_objective": BEST_OBJECTIVE,
        "best_trial_number": 0,
        "unit_id": unit.unit_id,
    }
    summary = {
        "unit_id": unit.unit_id,
        "kind": unit.kind,
        "rows_used": int(len(data.rows)),
        "inner_folds": len(data.folds),
        "inner_fold_rows": [rm.fold_counts(fold) for fold in data.folds],
    }
    return {
        files["bo_best_hyperparameters"]: json_bytes(best),
        files["bo_trial_log"]: b'{"number": 0}\n',
        files["summary"]: json_bytes(summary),
    }


def status_files(run_dir: Path) -> None:
    files = runner()["files"]
    units = list(plan_units())
    rp.plan_frame(units).to_csv(run_dir / files["plan"], index=False)
    progress = {
        "status": engine.FINISHED,
        "units_done": len(units),
        "units_total": len(units),
        "units_failed": 0,
        "units_blocked": 0,
    }
    (run_dir / files["progress"]).write_bytes(json_bytes(progress))
    manifest = {
        "run_id": real_values()["models_run"]["run_id"],
        "plan_hash": rp.plan_hash(units),
        "status": engine.FINISHED,
        "config_sha256": engine.config_hashes(REPO_ROOT),
        "sessions": [{"git": {"head": "synthetic", "dirty": False}}],
    }
    (run_dir / files["manifest"]).write_bytes(json_bytes(manifest))


def write_checksum_list(folder: Path, names: list[str]) -> None:
    lines = [f"{sha256_bytes((folder / name).read_bytes())}  {name}" for name in sorted(names)]
    (folder / "sha256sums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_complete_case(folder: Path, cache: FoldCache, settings: dict) -> dict[str, int]:
    folder.mkdir(parents=True)
    rows = {}
    keys = list(settings["scope"]["join_keys"])
    names = ech.complete_case_names(config())
    for target, name in names.items():
        unit = next(u for u in groups()[ech.HEADLINE_REFIT] if u.target == target)
        data = cache.get(unit)
        frame = data.ids.loc[data.rows].copy()
        frame.insert(0, sp.ROW_INDEX, data.rows)
        frame[[sp.ROW_INDEX, *keys]].to_parquet(folder / name, index=False)
        rows[target] = int(len(data.rows))
    write_checksum_list(folder, list(names.values()))
    return rows


def held_out_rows_by_target(cache: FoldCache) -> dict[str, int]:
    totals: dict[str, int] = {}
    first = config()["common"]["learners"][0]
    for unit in groups()[ech.HEADLINE_REFIT]:
        if unit.learner == first and unit.feature_set == "R":
            (fold,) = cache.get(unit).folds
            totals[unit.target] = totals.get(unit.target, 0) + int(len(fold.test))
    return totals


def fold_scores_frame(cache: FoldCache, rng: np.random.Generator) -> pd.DataFrame:
    settings, amendments = inputs()["settings"], inputs()["amendments"]
    minimum = metrics.min_rows(settings, amendments)
    rows = []
    first = config()["common"]["learners"][0]
    for unit in groups()[ech.HEADLINE_REFIT]:
        if unit.learner != first or unit.feature_set != "R":
            continue
        (fold,) = cache.get(unit).folds
        for learner in config()["common"]["learners"]:
            for model, reference in FOLD_SCORE_PAIRS:
                mse_model, mse_reference = rng.uniform(0.05, 1.0, 2)
                rows.append(
                    {
                        sp.CV_GROUP: unit.fold,
                        "test_rows": int(len(fold.test)),
                        "mse_model": float(mse_model),
                        "mse_reference": float(mse_reference),
                        "skill": float(metrics.skill(mse_model, mse_reference)),
                        "delta": float(metrics.log_mse_difference(mse_model, mse_reference)),
                        "included": bool(len(fold.test) >= minimum),
                        "flag_below_min_rows": bool(len(fold.test) < minimum),
                        "model": model,
                        "reference": reference,
                        "target": unit.target,
                        "learner": learner,
                    }
                )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Synthetic:
    root: Path
    repo: Path
    sources: rd.Sources
    paths: ec.ExtensionPaths
    values: dict

    def context(self, **changes) -> ech.Context:
        fields = {
            "paths": self.paths,
            "inputs": inputs(),
            "config": config(),
            "values": self.values,
            "run_real": False,
            "machine": None,
        }
        fields.update(changes)
        return ech.Context(**fields)


def synthetic_paths(root: Path, repo: Path, sources: rd.Sources) -> ec.ExtensionPaths:
    return ec.ExtensionPaths(
        repo,
        repo / ec.CONFIG_NAME,
        root / "runs" / "models_v1",
        sources.splits_dir,
        root / "features",
        root / "gate_b_scoring" / "fold_scores.csv",
        root / "gate_b_scoring" / "labels.csv",
        REPO_ROOT / config()["inputs"]["gauges"],
        root / "out_of_time" / "oot_v1",
        root / "out_of_time" / "ledgers" / "prereg-oot-v1.json",
        root / "extension" / "ext_v1",
        root / "extension" / "ledgers",
    )


def synthetic_values(test_rows: dict[str, int], labels: Path) -> dict:
    values = copy.deepcopy(real_values())
    values["headline_rows"]["expected_test_rows"] = dict(test_rows)
    values["out_of_time"]["labels_sha256"] = sha256_bytes(labels.read_bytes())
    return values


def git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return support.git(repo, *args)


def plain_repo(repo: Path) -> Path:
    repo.mkdir(parents=True, exist_ok=True)
    git(repo, "init", "--quiet")
    names = [name for name in config()["release"]["files"] if (REPO_ROOT / name).is_file()]
    for name in names:
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, target)
    git(repo, "add", *names)
    git(repo, "commit", "--quiet", "-m", "add extension release files")
    return repo


def tag_message(values: dict, lines: list[str] | None = None) -> str:
    found = eg.tag_message_lines(config(), values) if lines is None else lines
    return "\n".join([config()["release"]["title_line"], "", *found]) + "\n"


def tag(repo: Path, values: dict, annotated: bool = True, lines: list[str] | None = None) -> None:
    name = config()["release"]["tag"]
    if annotated:
        git(repo, "tag", "-a", name, "-m", tag_message(values, lines))
    else:
        git(repo, "tag", name)


def commit_after_tag(repo: Path) -> None:
    (repo / "later.txt").write_text("later\n", encoding="utf-8")
    git(repo, "add", "later.txt")
    git(repo, "commit", "--quiet", "-m", "later commit")


def write_oot_run(
    run_dir: Path, ledger: Path, files: dict[str, bytes] | None = None, mode: str = "final"
) -> dict:
    values = real_values()
    names = ech.oot_needed_files(config(), values, runner())
    manifest_name = runner()["files"]["manifest"]
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_bytes(OOT_LEDGER_BYTES)
    contents = dict(files or {})
    run_dir.mkdir(parents=True)
    for name in names:
        if name == manifest_name:
            continue
        path = run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents.get(name, f"synthetic {name}\n".encode()))
    session = {"out_of_time": {"mode": mode, "ledger_sha256": sha256_bytes(OOT_LEDGER_BYTES)}}
    manifest = {"status": engine.FINISHED, "sessions": [{**session, "units_failed": []}]}
    (run_dir / manifest_name).write_bytes(json_bytes(manifest))
    listed = sorted(
        path.relative_to(run_dir).as_posix() for path in run_dir.rglob("*") if path.is_file()
    )
    write_checksum_list_named(run_dir, listed, values["out_of_time"]["checksums"])
    return {"names": names, "checksums": run_dir / values["out_of_time"]["checksums"]}


def write_checksum_list_named(folder: Path, names: list[str], file_name: str) -> None:
    lines = [f"{sha256_bytes((folder / name).read_bytes())}  {name}" for name in names]
    (folder / file_name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def realistic(tables: dict) -> dict:
    rng = np.random.default_rng(SYNTHETIC_SEED + 1)
    modelling = tables["modelling"]
    for target, draw in TARGET_DRAWS.items():
        chosen = modelling["target"] == target
        modelling.loc[chosen, "value"] = draw(rng, int(chosen.sum()))
    return tables


def build(root: Path, with_out_of_time: bool = True) -> Synthetic:
    rng = np.random.default_rng(SYNTHETIC_SEED)
    sources = support.write_synthetic_sources(
        root / "sources", realistic(support.synthetic_tables())
    )
    split_files = sorted(path.name for path in sources.splits_dir.glob("*.parquet"))
    write_checksum_list(sources.splits_dir, split_files)
    repo = plain_repo(root / "repo")
    labels = root / "gate_b_scoring" / "labels.csv"
    labels.parent.mkdir(parents=True)
    labels.write_bytes(LABELS_BYTES)
    paths = synthetic_paths(root, repo, sources)
    cache = FoldCache(sources)
    run_dir = paths.models_run_dir
    run_dir.mkdir(parents=True)
    found = groups()
    for unit in [*found[ech.HEADLINE_REFIT], *found[ech.LEAVE_YEAR_OUT]]:
        rs.write_unit(
            unit_dir(run_dir, unit.unit_id), unit.unit_id, refit_files(unit, cache.get(unit), rng)
        )
    for unit in found[ech.HEADLINE_BO]:
        rs.write_unit(
            unit_dir(run_dir, unit.unit_id), unit.unit_id, bo_files(unit, cache.get(unit))
        )
    status_files(run_dir)
    write_complete_case(paths.features_dir, cache, inputs()["settings"])
    fold_scores_frame(cache, rng).to_csv(paths.fold_scores, index=False)
    if with_out_of_time:
        write_oot_run(paths.oot_run_dir, paths.oot_ledger)
    values = synthetic_values(held_out_rows_by_target(cache), labels)
    return Synthetic(root, repo, sources, paths, values)


def shared(tmp_path_factory, with_out_of_time: bool = True) -> Synthetic:
    key = with_out_of_time
    if key not in BUILT:
        BUILT[key] = build(tmp_path_factory.mktemp("extension_synthetic"), with_out_of_time)
    return BUILT[key]


def copied(synthetic: Synthetic, root: Path) -> Synthetic:
    shutil.copytree(synthetic.root, root, symlinks=True)
    sources = replace(
        synthetic.sources,
        modelling_table=root / synthetic.sources.modelling_table.relative_to(synthetic.root),
        covariates_table=root / synthetic.sources.covariates_table.relative_to(synthetic.root),
        tidy_dir=root / synthetic.sources.tidy_dir.relative_to(synthetic.root),
        splits_dir=root / synthetic.sources.splits_dir.relative_to(synthetic.root),
    )
    paths = synthetic_paths(root, root / "repo", sources)
    return Synthetic(root, root / "repo", sources, paths, copy.deepcopy(synthetic.values))


def with_paths(synthetic: Synthetic, **changes) -> Synthetic:
    return replace(synthetic, paths=replace(synthetic.paths, **changes))


def listing(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): sha256_bytes(path.read_bytes())
        for path in sorted(Path(folder).rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(folder).parts
    }


def check_values(synthetic: Synthetic) -> dict:
    return ech.inputs_check(synthetic.context())["values"]


def flip_last_byte(path: Path) -> None:
    os.chmod(path, 0o644)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))


def cli(*args: str, timeout: float = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ENTRY), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT)])},
    )


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def package_context(synthetic: Synthetic) -> ei.Context:
    return ei.Context(
        synthetic.paths, synthetic.sources, inputs(), config(), synthetic.values, plan_units()
    )


def run_refits(ctx: ei.Context, run_dir: Path, units: list, job, workers: int, resume=False):
    run_dir.mkdir(parents=True, exist_ok=True)
    session = er.Session(
        ctx.paths.repo_root, run_dir, run_dir.name, runner(), workers, resume, {"package": "test"}
    )
    return er.execute(session, units, job, ctx.seeds())


def tagged_copy(synthetic: Synthetic, root: Path, with_out_of_time: bool = True) -> Synthetic:
    from tests import support_extension_oot as soo

    own = copied(synthetic, root)
    if with_out_of_time:
        soo.write_run(own)
    else:
        shutil.rmtree(own.paths.oot_run_dir)
    values = ech.check_only(own.context())["values"]
    if not with_out_of_time:
        values = {**values, "oot_checksums": "a" * 64, "oot_ledger": "b" * 64}
    tag(own.repo, values)
    return own


def run_context(own: Synthetic, package: str, machine: str | None, **changes):
    from rivwq.validation import ext_run

    fields = {
        "paths": own.paths,
        "sources": own.sources,
        "inputs": inputs(),
        "config": config(),
        "values": own.values,
        "package": package,
        "run_real": False,
        "machine": machine,
        "workers": 3,
        "show_progress": False,
    }
    fields.update(changes)
    return ext_run.RunContext(**fields)


def package_context_at(paths: ec.ExtensionPaths, values: dict) -> ei.Context:
    sources = rd.real_sources(paths.repo_root, paths.splits_dir, inputs())
    return ei.Context(paths, sources, inputs(), config(), values, plan_units())
