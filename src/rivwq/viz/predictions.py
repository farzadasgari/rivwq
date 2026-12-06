from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rivwq.validation import metrics, scoring
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_plan as rp
from rivwq.validation import scoring_inputs as sinp
from rivwq.viz import inputs, settings

ROW_INDEX = "row_index"
SITE = "site_no"
GROUP = "cv_group"
SEED = "seed"
PREDICTION = "prediction"
TARGET = "target"
SCALE = "target_scale"
OBSERVED = "observed"


class PredictionInputError(ValueError):
    pass


def spec(config: dict) -> dict:
    return config["predictions"]


def runner_config(config: dict) -> dict:
    path = settings.REPO_ROOT / spec(config)["runner_config"]
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def run_inputs() -> dict:
    return rp.load_inputs(settings.REPO_ROOT)


def unit_id(config: dict, target: str, learner: str, set_name: str, group: str) -> str:
    return spec(config)["unit_pattern"].format(
        target=target, learner=learner, set=set_name, group=group
    )


def relative_text(path: Path, repo_root: Path) -> str:
    return inputs.relative_text(path, repo_root)


def assert_allowed(path: Path, config: dict, repo_root: Path) -> None:
    rules = spec(config)
    text = relative_text(path, repo_root)
    if not text.startswith(rules["allowed_folder"]):
        raise PredictionInputError(f"refused to open {text}: outside {rules['allowed_folder']}")
    if Path(text).name != rules["file"]:
        raise PredictionInputError(f"refused to open {text}: not a {rules['file']} file")
    lowered = text.lower()
    for marker in rules["refused_markers"]:
        if str(marker).lower() in lowered:
            raise PredictionInputError(f"refused to open {text}: marker {marker}")


def verified_predictions(guard, config: dict, unit: str) -> tuple[pd.DataFrame, dict]:
    rules = spec(config)
    runner = runner_config(config)
    run_dir = Path(guard.repo_root) / rules["run_dir"]
    unit_dir = engine.unit_directory(run_dir, runner, unit)
    path = unit_dir / rules["file"]
    assert_allowed(path, config, Path(guard.repo_root))
    summary = engine.verify_unit(unit_dir, runner)
    if summary is None:
        raise PredictionInputError(f"{unit}: the done marker does not verify")
    marker = json.loads((unit_dir / runner["files"]["done_marker"]).read_text(encoding="utf-8"))
    expected = marker["files"][rules["file"]]
    content = path.read_bytes()
    inputs.check_digest(f"{rules['source']}/{unit}", content, expected)
    guard.checked[(rules["source"], f"{unit}/{rules['file']}")] = expected
    return pd.read_parquet(io.BytesIO(content)), summary


def seed_tuple(values) -> tuple[int, ...]:
    return tuple(sorted(int(value) for value in values))


def mean_over_seeds(frame: pd.DataFrame, seeds: list[int], unit: str) -> pd.DataFrame:
    seed_sets = frame.groupby(ROW_INDEX)[SEED].agg(seed_tuple)
    wrong = int((seed_sets != tuple(seeds)).sum())
    if wrong:
        raise PredictionInputError(f"{unit}: {wrong} rows do not carry the five learner seeds")
    grouped = frame.groupby(ROW_INDEX, sort=True)
    means = grouped[PREDICTION].mean()
    first = grouped[[SITE, GROUP, TARGET, SCALE]].first()
    return first.assign(**{PREDICTION: means}).reset_index()


def unit_rows(guard, config, target, learner, set_name, group, seeds, scale) -> pd.DataFrame:
    unit = unit_id(config, target, learner, set_name, group)
    frame, summary = verified_predictions(guard, config, unit)
    rows = mean_over_seeds(frame, seeds, unit)
    problems = {
        "rows differ from the summary": len(rows) != int(summary["test_rows"]),
        "another target": bool((rows[TARGET] != target).any()),
        "another group": bool((rows[GROUP].astype(str) != group).any()),
        "another scale": bool((rows[SCALE] != scale).any()),
        "non-finite prediction": bool((~np.isfinite(rows[PREDICTION])).any()),
    }
    found = [name for name, flag in problems.items() if flag]
    if found:
        raise PredictionInputError(f"{unit}: {found}")
    return rows.assign(set_name=set_name, learner=learner)


def checked_table_path(guard, config: dict) -> Path:
    rules = spec(config)["modelling_table"]
    audit_path = Path(guard.repo_root) / rules["path_file"]
    audit = yaml.safe_load(audit_path.read_text(encoding="utf-8"))
    path = Path(guard.repo_root) / audit[rules["path_pointer"]]
    content = path.read_bytes()
    digest = inputs.sha256_bytes(content)
    provenance = json.loads(
        guard.verified_bytes(rules["provenance_source"], rules["provenance_file"])
    )
    recorded = [
        value for key, value in provenance["inputs_sha256"].items() if Path(key).name == path.name
    ]
    if recorded != [rules["sha256"]]:
        raise PredictionInputError("the modelling table hash in the provenance differs from config")
    if digest != rules["sha256"] or not digest.startswith(str(audit[rules["prefix_pointer"]])):
        raise PredictionInputError("the modelling table differs from its recorded hash")
    guard.checked[("modelling_table", path.name)] = digest
    return path


def table_sources(path: Path) -> rd.Sources:
    return rd.Sources(path, path, path.parent, path.parent, {}, None, None)


def observed_raw(path: Path, run: dict) -> pd.Series:
    return sinp.target_values(table_sources(path), run)


def with_observed(rows: pd.DataFrame, raw: pd.Series, target: str, run: dict) -> pd.DataFrame:
    missing = int((~rows[ROW_INDEX].isin(raw.index)).sum())
    if missing:
        raise PredictionInputError(f"{missing} prediction rows have no observed value")
    values = raw.loc[rows[ROW_INDEX].to_numpy()].to_numpy(dtype=float)
    return rows.assign(**{OBSERVED: metrics.to_model_scale(values, target, run["settings"])})


def target_rows(guard, config, target, learner, sets, groups, run) -> pd.DataFrame:
    seeds = scoring.seeds(run["settings"])
    scale = run["settings"]["targets"][target]["scale"]
    frames = [
        unit_rows(guard, config, target, learner, set_name, group, seeds, scale)
        for set_name in sets
        for group in groups
    ]
    combined = pd.concat(frames, ignore_index=True)
    keys = {
        frozenset(combined.loc[combined["set_name"] == set_name, ROW_INDEX]) for set_name in sets
    }
    if len(keys) != 1:
        raise PredictionInputError(f"{target}: the sets were not scored on identical rows")
    return combined


def station_counts(rows: pd.DataFrame, set_name: str) -> pd.Series:
    chosen = rows[rows["set_name"] == set_name]
    return chosen.groupby(SITE)[ROW_INDEX].nunique().sort_index()


def headline_units(guard, config: dict) -> list[str]:
    learner = config["learners"]["primary"]
    folds = guard.csv("headline", "fold_scores.csv")
    units = []
    for target in config["targets"]["order"]:
        groups = sorted(
            folds.loc[
                (folds["model"] == "Full")
                & (folds["reference"] == "R")
                & (folds["target"] == target)
                & (folds["learner"] == learner),
                GROUP,
            ]
        )
        for set_name in ("R", "Full"):
            units += [unit_id(config, target, learner, set_name, group) for group in groups]
    return units


def check_lines(guard, config: dict) -> list[str]:
    lines = []
    try:
        checked_table_path(guard, config)
        lines.append("PASS modelling table")
    except (PredictionInputError, inputs.InputHashError, FileNotFoundError) as error:
        lines.append(f"FAIL modelling table: {type(error).__name__}")
    for unit in headline_units(guard, config):
        try:
            verified_predictions(guard, config, unit)
            lines.append(f"PASS {spec(config)['source']}/{unit}")
        except (PredictionInputError, inputs.InputHashError, FileNotFoundError) as error:
            lines.append(f"FAIL {spec(config)['source']}/{unit}: {type(error).__name__}")
    return lines
