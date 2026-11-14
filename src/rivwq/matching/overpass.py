from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import yaml

from rivwq.matching import primary as primary_module
from rivwq.matching import readings

UNIT_PATH = readings.REPO_ROOT / "config" / "overpass_unit.yaml"
DATATAKE = "datatake"
OVERPASS_SCENES = "overpass_scenes"
IS_COLLAPSED = "is_collapsed"
KEPT_SYSTEM_INDEX = "kept_system_index"
SORT = ["site_no", "time_utc", "system_index", "target"]
ROW_IDENTITY = ["site_no", "system_index", "roi", "target"]


def load_unit_config(path: Path = UNIT_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def datatake_token(system_index: pd.Series, unit: dict) -> pd.Series:
    parts = system_index.str.split(unit["unit"]["datatake_separator"])
    return parts.str[unit["unit"]["datatake_position"]]


def collapse(rows: pd.DataFrame, key: list[str], unit: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = rows.copy()
    work[DATATAKE] = datatake_token(work["system_index"], unit)
    order = unit["unit"]["order"]
    ordered = work.sort_values(
        [item["column"] for item in order],
        ascending=[item["ascending"] for item in order],
        kind="stable",
    )
    grouped = ordered.groupby(key, sort=False)
    ordered[OVERPASS_SCENES] = grouped["system_index"].transform("size").astype("int64")
    ordered["_position"] = grouped.cumcount()
    kept = ordered[ordered["_position"] == 0]
    dropped = ordered[ordered["_position"] > 0]
    winners = kept[[*key, "system_index"]].rename(columns={"system_index": KEPT_SYSTEM_INDEX})
    dropped = dropped.merge(winners, on=key, how="left", validate="many_to_one")
    kept = kept.assign(**{IS_COLLAPSED: kept[OVERPASS_SCENES] > 1})
    columns = [*rows.columns, OVERPASS_SCENES]
    kept = kept[[*columns, IS_COLLAPSED]].sort_values(SORT, kind="stable").reset_index(drop=True)
    dropped = dropped[[*columns, KEPT_SYSTEM_INDEX]]
    dropped = dropped.sort_values(SORT, kind="stable").reset_index(drop=True)
    return kept, dropped


def different_scene_overpasses(kept: pd.DataFrame) -> int:
    per_target = kept.groupby(["site_no", "utc_date"])["system_index"].nunique()
    return int((per_target > 1).sum())


def not_in_reference(part: pd.DataFrame, reference: pd.DataFrame) -> int:
    columns = list(reference.columns)
    combined = pd.concat([reference, part[columns]], ignore_index=True)
    return int(len(combined.drop_duplicates()) - len(reference.drop_duplicates()))


def best_row_violations(kept: pd.DataFrame, original: pd.DataFrame, key: list[str]) -> int:
    frame = original.copy()
    group = frame.groupby(key)
    frame["_top"] = group["valid_count"].transform("max")
    top = frame[frame["valid_count"] == frame["_top"]].copy()
    top["_tile"] = top.groupby(key)["mgrs_tile"].transform("min")
    top = top[top["mgrs_tile"] == top["_tile"]]
    top["_scene"] = top.groupby(key)["system_index"].transform("min")
    expected = top[top["system_index"] == top["_scene"]][[*key, "system_index"]]
    merged = kept[[*key, "system_index"]].merge(
        expected, on=key, how="outer", suffixes=("_kept", "_expected"), indicator=True
    )
    mismatch = (merged["_merge"] != "both") | (
        merged["system_index_kept"] != merged["system_index_expected"]
    )
    return int(mismatch.sum())


def partition_violations(
    original: pd.DataFrame, kept: pd.DataFrame, dropped: pd.DataFrame
) -> dict[str, int]:
    columns = list(original.columns)
    overlap = kept[ROW_IDENTITY].merge(dropped[ROW_IDENTITY], on=ROW_IDENTITY)
    return {
        "kept_rows_not_in_original": not_in_reference(kept, original),
        "dropped_rows_not_in_original": not_in_reference(dropped, original),
        "rows_unaccounted": abs(len(original) - len(kept) - len(dropped)),
        "rows_both_kept_and_dropped": len(overlap),
        "original_rows_missing": len(original)
        - len(pd.concat([kept[columns], dropped[columns]]).drop_duplicates()),
    }


def duplicate_only_violations(
    original: pd.DataFrame, kept: pd.DataFrame, dropped: pd.DataFrame, key: list[str]
) -> dict[str, int]:
    sizes = original.groupby(key).size()
    expected_dropped = int((sizes - 1).sum())
    singles = sizes[sizes == 1].index
    dropped_keys = pd.MultiIndex.from_frame(dropped[key])
    in_singles = int(dropped_keys.isin(singles).sum())
    kept_keys = pd.MultiIndex.from_frame(kept[key])
    orphan = int((~dropped_keys.isin(kept_keys)).sum())
    return {
        "dropped_count_differs_from_duplicates": abs(len(dropped) - expected_dropped),
        "dropped_rows_from_single_row_groups": in_singles,
        "dropped_rows_without_kept_row": orphan,
        "kept_groups_differ_from_original_groups": abs(len(kept) - len(sizes)),
    }


def integrity_checks(
    originals: dict[str, pd.DataFrame],
    kept: dict[str, pd.DataFrame],
    dropped: dict[str, pd.DataFrame],
    key: list[str],
    primary: dict,
    rule: dict,
) -> dict[str, int]:
    checks: dict[str, int] = {}
    for name in ("gate", "sealed"):
        checks[f"duplicate_keys_{name}"] = int(kept[name].duplicated(key).sum())
        for check, count in partition_violations(
            originals[name], kept[name], dropped[name]
        ).items():
            checks[f"{check}_{name}"] = count
        duplicates = duplicate_only_violations(originals[name], kept[name], dropped[name], key)
        for check, count in duplicates.items():
            checks[f"{check}_{name}"] = count
        checks[f"kept_row_is_not_the_selected_one_{name}"] = best_row_violations(
            kept[name], originals[name], key
        )
    both = pd.concat([kept["gate"], kept["sealed"]], ignore_index=True)
    checks["configuration_violations"] = primary_module.configuration_violations(
        both, primary, primary["valid_fraction"]
    )
    checks.update(primary_module.period_violations(kept["gate"], kept["sealed"], rule))
    straddling = kept["gate"][key].merge(kept["sealed"][key], on=key)
    checks["overpass_groups_in_both_files"] = len(straddling)
    original_straddle = originals["gate"][key].merge(originals["sealed"][key], on=key)
    checks["original_groups_in_both_files"] = len(original_straddle)
    return checks


def count_table(rows: pd.DataFrame) -> list[dict]:
    return primary_module.count_table(rows)


def config_hashes(repo_root: Path, names: list[str]) -> dict:
    return {name: primary_module.file_sha256(repo_root / "config" / name) for name in names}


def verified_inputs(input_dir: Path, full: dict, repo_root: Path) -> tuple[dict, dict]:
    manifest = json.loads((input_dir / full["paths"]["manifest_file"]).read_text(encoding="utf-8"))
    frames = {}
    for name in ("gate", "sealed"):
        entry = manifest["outputs"][name]
        path = repo_root / entry["path"]
        if primary_module.file_sha256(path) != entry["sha256"]:
            raise primary_module.IntegrityError(f"{name} file does not match the manifest")
        frames[name] = pd.read_parquet(path)
    return manifest, frames


def write_table(frame: pd.DataFrame, path: Path, read_only: bool) -> None:
    if path.exists():
        path.chmod(0o644)
    frame.to_parquet(path, index=False)
    if read_only:
        path.chmod(0o444)


def build(
    full: dict,
    rule: dict,
    unit: dict,
    gee_run_id: str,
    out_dir: Path,
    repo_root: Path,
) -> dict:
    paths = unit["paths"]
    input_dir = repo_root / paths["input_root"] / gee_run_id
    old_manifest, originals = verified_inputs(input_dir, full, repo_root)
    key = unit["unit"]["key"]
    kept, dropped = {}, {}
    for name, frame in originals.items():
        kept[name], dropped[name] = collapse(frame, key, unit)
    checks = integrity_checks(originals, kept, dropped, key, rule["primary"], rule)
    failed = {name: count for name, count in checks.items() if count}
    if failed:
        raise primary_module.IntegrityError(f"integrity checks failed: {failed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "gate": (paths["gate_file"], kept["gate"], False),
        "sealed": (paths["sealed_file"], kept["sealed"], True),
        "dropped_gate": (paths["dropped_gate_file"], dropped["gate"], False),
        "dropped_sealed": (paths["dropped_sealed_file"], dropped["sealed"], True),
    }
    outputs = {}
    for name, (file_name, frame, read_only) in files.items():
        path = out_dir / file_name
        write_table(frame, path, read_only)
        outputs[name] = {
            "path": primary_module.recorded_path(path, repo_root),
            "sha256": primary_module.file_sha256(path),
            "rows": len(frame),
            "by_layer_target": count_table(frame),
        }
    manifest = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gee_run_id": gee_run_id,
        "unit": unit["unit"],
        "primary_configuration": rule["primary"],
        "git": primary_module.git_state(repo_root),
        "configs_sha256": config_hashes(repo_root, unit["config_files"]),
        "inputs": {
            "primary_manifest_sha256": primary_module.file_sha256(
                input_dir / full["paths"]["manifest_file"]
            ),
            "gate": old_manifest["outputs"]["gate"],
            "sealed": old_manifest["outputs"]["sealed"],
        },
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "checks": checks,
        "different_scene_overpasses": {
            name: different_scene_overpasses(kept[name]) for name in ("gate", "sealed")
        },
        "outputs": outputs,
    }
    (out_dir / paths["manifest_file"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
