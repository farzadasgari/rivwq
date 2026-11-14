from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import sklearn
import yaml
from sklearn.model_selection import KFold

from rivwq.matching import primary as primary_module
from rivwq.matching import table
from rivwq.validation import gate_table_audit as audit

REPO_ROOT = audit.REPO_ROOT
CONFIG_PATH = REPO_ROOT / "config" / "validation.yaml"
RAW_DATA_DIR = REPO_ROOT / "data" / "raw"
ROW_INDEX = "row_index"
YEAR = "year"
SITE = "site_no"
TARGET = "target"
DATE = "utc_date"
LAYER = "site_layer"
CV_GROUP = "cv_group"
QC_LEVEL = "qc_level"
STRUCTURE_COLUMNS = [LAYER, CV_GROUP, QC_LEVEL]
GROUPING_FIELDS = {"river_only": "river_group", "basin_only": "basin_group"}
TRAIN = "train"
TEST = "test"
MANIFEST_FILE = "manifest_splits.json"
CHECKSUM_FILE = "sha256sums.txt"
INNER_RULE = "D11: leave-one-cv_group-out inside each headline outer fold; not in the config"


class RowIdError(RuntimeError):
    pass


class GroupCountError(RuntimeError):
    pass


class FoldCountError(RuntimeError):
    pass


class StationSetError(RuntimeError):
    pass


class MissingSiteField(RuntimeError):
    pass


class LeakageError(RuntimeError):
    pass


class SchemeError(RuntimeError):
    pass


class OutDirError(RuntimeError):
    pass


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray
    test: np.ndarray
    outer: str | None = None


@dataclass(frozen=True)
class Split:
    splitter: str
    target: str
    seed: int | None
    folds: list[Fold]
    rows: np.ndarray
    group_column: str | None
    nested: bool = False


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def metadata_columns(settings: dict) -> list[str]:
    keys = list(settings["scope"]["join_keys"])
    return keys + [column for column in STRUCTURE_COLUMNS if column not in keys]


def training_years(settings: dict) -> list[int]:
    scope = settings["scope"]
    return list(range(scope["training_first_year"], scope["training_last_year"] + 1))


def row_ids(frame: pd.DataFrame) -> np.ndarray:
    return np.sort(frame[ROW_INDEX].to_numpy(dtype="int64"))


def prepare_metadata(frame: pd.DataFrame, settings: dict) -> pd.DataFrame:
    keys = settings["scope"]["join_keys"]
    duplicated = int(frame.duplicated(keys).sum())
    if duplicated:
        raise RowIdError(f"{duplicated} rows share the row ID {keys}")
    if not frame[DATE].equals(frame[DATE].dt.normalize()):
        raise RowIdError(f"{DATE} holds times of day, not dates")
    years = frame[DATE].dt.year
    allowed = training_years(settings)
    outside = sorted(set(years.unique()) - set(allowed))
    if outside:
        raise audit.DateRangeError(f"years {outside} are outside {allowed[0]} to {allowed[-1]}")
    prepared = frame.copy()
    prepared[YEAR] = years.astype("int64")
    return prepared


def read_metadata(path: Path, settings: dict) -> pd.DataFrame:
    frame = pd.read_parquet(path, columns=metadata_columns(settings))
    frame.insert(0, ROW_INDEX, np.arange(len(frame), dtype="int64"))
    return prepare_metadata(frame, settings)


def assert_cv_groups_match_sites(frame: pd.DataFrame, sites: dict[str, dict]) -> None:
    pairs = frame[[SITE, CV_GROUP]].drop_duplicates()
    wrong = [
        site_no
        for site_no, group in pairs.itertuples(index=False)
        if sites.get(site_no, {}).get(CV_GROUP) != group
    ]
    if wrong or pairs[SITE].duplicated().any():
        raise StationSetError(f"cv_group in the table differs from sites.yaml for {sorted(wrong)}")


def scope_rows(frame: pd.DataFrame, settings: dict) -> pd.DataFrame:
    scope = settings["scope"]
    return frame[(frame[LAYER] == scope["layer"]) & (frame[QC_LEVEL] == scope["qc_level"])]


def headline_targets(settings: dict) -> list[str]:
    return [name for name, target in settings["targets"].items() if "cv_groups" in target]


def station_targets(settings: dict) -> list[str]:
    return [name for name, target in settings["targets"].items() if "stations" in target]


def assert_targets_present(frame: pd.DataFrame, settings: dict) -> None:
    missing = sorted(set(settings["targets"]) - set(frame[TARGET].unique()))
    if missing:
        raise StationSetError(f"targets {missing} have no rows in the modelling table")


def target_stations(sites: dict[str, dict], settings: dict, target: str) -> list[str]:
    rule = settings["targets"][target]
    layer = settings["scope"]["layer"]
    excluded = {str(site) for site in rule["excluded_stations"]}
    stations = sorted(
        site_no
        for site_no, info in sites.items()
        if info["layer"] == layer and info["targets"].get(target) and site_no not in excluded
    )
    if len(stations) != rule["station_count"]:
        expected = rule["station_count"]
        raise StationSetError(f"{target}: {len(stations)} stations, config says {expected}")
    groups = sorted({sites[site_no][CV_GROUP] for site_no in stations})
    if len(groups) != 1 or rule["stations"] != f"{layer}_{groups[0]}":
        raise StationSetError(f"{target}: stations {stations} do not match {rule['stations']}")
    return stations


def station_universe(core: pd.DataFrame, stations: list[str], target: str) -> pd.DataFrame:
    rows = core[core[TARGET] == target]
    others = sorted(set(rows[SITE]) - set(stations))
    if others:
        raise StationSetError(f"{target}: core rows at stations outside the set: {others}")
    return rows


def group_row_counts(universe: pd.DataFrame, column: str = CV_GROUP) -> pd.DataFrame:
    counts = universe.groupby(column).agg(rows=(ROW_INDEX, "size"), stations=(SITE, "nunique"))
    return counts.reset_index()


def assert_group_count(universe: pd.DataFrame, expected: int, target: str) -> None:
    counts = group_row_counts(universe)
    if len(counts) != expected:
        listing = dict(zip(counts[CV_GROUP], counts["rows"], strict=True))
        found = len(counts)
        raise GroupCountError(f"{target}: {found} cv_groups, config says {expected}: {listing}")


def leave_one_out(frame: pd.DataFrame, column: str, outer: str | None = None) -> list[Fold]:
    folds = []
    for label in sorted(frame[column].unique()):
        is_test = frame[column] == label
        folds.append(Fold(str(label), row_ids(frame[~is_test]), row_ids(frame[is_test]), outer))
    return folds


def random_k_fold(frame: pd.DataFrame, n_folds: int, seed: int, key: list[str]) -> list[Fold]:
    ordered = frame.sort_values(key).reset_index(drop=True)
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for number, (train, test) in enumerate(splitter.split(ordered)):
        folds.append(
            Fold(f"fold_{number}", row_ids(ordered.iloc[train]), row_ids(ordered.iloc[test]))
        )
    return folds


def exclude_same_date(frame: pd.DataFrame, folds: list[Fold]) -> list[Fold]:
    dates = frame.set_index(ROW_INDEX)[DATE]
    result = []
    for fold in folds:
        test_dates = dates.loc[fold.test].unique()
        keep = ~dates.loc[fold.train].isin(test_dates).to_numpy()
        result.append(Fold(fold.name, fold.train[keep], fold.test, fold.outer))
    return result


def inner_folds(frame: pd.DataFrame, outer_folds: list[Fold], column: str) -> list[Fold]:
    result = []
    for outer in outer_folds:
        training = frame[frame[ROW_INDEX].isin(outer.train)]
        result.extend(leave_one_out(training, column, outer.name))
    return result


def with_site_field(frame: pd.DataFrame, sites: dict[str, dict], field: str) -> pd.DataFrame:
    values = {}
    missing = []
    for site_no in sorted(frame[SITE].unique()):
        value = sites.get(site_no, {}).get(field)
        if value is None:
            missing.append(site_no)
        values[site_no] = str(value)
    if missing:
        raise MissingSiteField(f"sites.yaml has no {field} for {missing}")
    result = frame.copy()
    result[field] = result[SITE].map(values)
    return result


def without_values(frame: pd.DataFrame, column: str, values: list[str]) -> pd.DataFrame:
    return frame[~frame[column].isin([str(value) for value in values])]


def with_stations(
    universe: pd.DataFrame, frame: pd.DataFrame, stations: list[str], settings: dict, target: str
) -> pd.DataFrame:
    wanted = [str(station) for station in stations]
    qc_level = settings["scope"]["qc_level"]
    added = frame[
        frame[SITE].isin(wanted) & (frame[TARGET] == target) & (frame[QC_LEVEL] == qc_level)
    ]
    added = added[~added[ROW_INDEX].isin(universe[ROW_INDEX])]
    return pd.concat([universe, added]).sort_values(ROW_INDEX)


def assert_fold_count(split: Split, expected: int) -> None:
    if len(split.folds) != expected:
        raise FoldCountError(
            f"{split.splitter} {split.target}: {len(split.folds)} folds, expected {expected}"
        )


def assert_disjoint_rows(split: Split) -> None:
    for fold in split.folds:
        if np.intersect1d(fold.train, fold.test).size:
            raise LeakageError(f"{split.splitter} {fold.name}: a row is in train and test")


def assert_rows_allowed(split: Split) -> None:
    for fold in split.folds:
        used = np.concatenate([fold.train, fold.test])
        if not np.isin(used, split.rows).all():
            raise LeakageError(f"{split.splitter} {fold.name}: a row outside the allowed set")


def assert_disjoint_groups(frame: pd.DataFrame, split: Split) -> None:
    labels = frame.set_index(ROW_INDEX)[split.group_column]
    for fold in split.folds:
        shared = set(labels.loc[fold.train]) & set(labels.loc[fold.test])
        if shared:
            raise LeakageError(f"{split.splitter} {fold.name}: groups {sorted(shared)} in both")


def assert_no_shared_dates(frame: pd.DataFrame, split: Split) -> None:
    dates = frame.set_index(ROW_INDEX)[DATE]
    for fold in split.folds:
        if dates.loc[fold.train].isin(dates.loc[fold.test].unique()).any():
            raise LeakageError(f"{split.splitter} {fold.name}: a train row shares a test date")


def assert_test_partition(split: Split) -> None:
    tests = np.concatenate([fold.test for fold in split.folds])
    if len(tests) != len(split.rows) or not np.array_equal(np.sort(tests), np.sort(split.rows)):
        raise LeakageError(f"{split.splitter} {split.target}: test folds do not partition the rows")


def assert_inner_within_outer(outer: Split, inner: Split) -> None:
    for outer_fold in outer.folds:
        members = [fold for fold in inner.folds if fold.outer == outer_fold.name]
        if not members:
            raise LeakageError(f"{inner.splitter} {outer_fold.name}: no inner folds")
        for fold in members:
            used = np.concatenate([fold.train, fold.test])
            label = f"{inner.splitter} {outer_fold.name}/{fold.name}"
            if not np.isin(used, outer_fold.train).all():
                raise LeakageError(f"{label}: a row outside the outer train rows")
            if np.isin(used, outer_fold.test).any():
                raise LeakageError(f"{label}: an outer test row")
        tests = np.sort(np.concatenate([fold.test for fold in members]))
        if not np.array_equal(tests, outer_fold.train):
            raise LeakageError(f"{inner.splitter} {outer_fold.name}: inner tests miss train rows")


def check_split(frame: pd.DataFrame, split: Split, covers_rows: bool = True) -> None:
    assert_disjoint_rows(split)
    assert_rows_allowed(split)
    if split.group_column is not None:
        assert_disjoint_groups(frame, split)
    if covers_rows:
        assert_test_partition(split)


def logo_split(universe: pd.DataFrame, splitter: str, target: str, column: str) -> Split:
    folds = leave_one_out(universe, column)
    return Split(splitter, target, None, folds, row_ids(universe), column)


def headline_splits(
    frame: pd.DataFrame, universe: pd.DataFrame, settings: dict, target: str
) -> list[Split]:
    splits = settings["splits"]
    expected = settings["targets"][target]["cv_groups"]
    assert_group_count(universe, expected, target)
    headline = logo_split(universe, f"headline_{splits['headline']['scheme']}", target, CV_GROUP)
    assert_fold_count(headline, expected)
    check_split(frame, headline)
    inner = Split(
        f"inner_{splits['inner']['scheme']}",
        target,
        None,
        inner_folds(universe, headline.folds, CV_GROUP),
        headline.rows,
        CV_GROUP,
        nested=True,
    )
    assert_fold_count(inner, expected * (expected - 1))
    assert_disjoint_rows(inner)
    assert_disjoint_groups(frame, inner)
    assert_inner_within_outer(headline, inner)
    same_date = Split(
        "sensitivity_same_date_exclusion",
        target,
        None,
        exclude_same_date(universe, headline.folds),
        headline.rows,
        CV_GROUP,
    )
    assert_fold_count(same_date, expected)
    check_split(frame, same_date)
    assert_no_shared_dates(frame, same_date)
    return [headline, inner, same_date]


def ladder_splits(
    frame: pd.DataFrame, universe: pd.DataFrame, settings: dict, target: str
) -> list[Split]:
    ladder = settings["splits"]["leakage_ladder"]
    key = settings["scope"]["join_keys"]
    result = []
    for scheme in ladder["schemes"]:
        name = f"leakage_ladder_{scheme}"
        if scheme == "leave_year_out":
            split = logo_split(universe, name, target, YEAR)
            assert_fold_count(split, len(training_years(settings)))
            check_split(frame, split)
            result.append(split)
            continue
        if scheme != f"random_{ladder['random_folds']}_fold":
            raise SchemeError(f"unknown ladder scheme {scheme}")
        for seed in ladder["seeds"]:
            folds = random_k_fold(universe, ladder["random_folds"], seed, key)
            split = Split(name, target, seed, folds, row_ids(universe), None)
            assert_fold_count(split, ladder["random_folds"])
            check_split(frame, split)
            result.append(split)
    return result


def sensitivity_splits(
    frame: pd.DataFrame,
    universe: pd.DataFrame,
    sites: dict[str, dict],
    settings: dict,
    target: str,
) -> list[Split]:
    rules = settings["splits"]["sensitivities"]
    variants = []
    for group in rules["without_cv_groups"]:
        variants.append((f"without_cv_groups_{group}", without_values(universe, CV_GROUP, [group])))
    for station in rules["with_stations"]:
        added = with_stations(universe, frame, [station], settings, target)
        variants.append((f"with_stations_{station}", added))
    for station in rules["without_stations"]:
        variants.append((f"without_stations_{station}", without_values(universe, SITE, [station])))
    result = []
    for name, rows in variants:
        split = logo_split(rows, f"sensitivity_{name}", target, CV_GROUP)
        check_split(frame, split)
        result.append(split)
    unknown = sorted(set(rules["groupings"]) - set(GROUPING_FIELDS))
    if unknown:
        raise SchemeError(f"unknown groupings {unknown}")
    for grouping in rules["groupings"]:
        field = GROUPING_FIELDS[grouping]
        grouped = with_site_field(universe, sites, field)
        split = logo_split(grouped, f"sensitivity_grouping_{grouping}", target, field)
        check_split(grouped, split)
        result.append(split)
    return result


def station_target_splits(
    frame: pd.DataFrame, universe: pd.DataFrame, settings: dict, target: str
) -> list[Split]:
    rules = settings["splits"][target]
    columns = {"leave_one_station_out": SITE, "leave_year_out": YEAR}
    expected = {
        "leave_one_station_out": rules["station_folds"],
        "leave_year_out": len(training_years(settings)),
    }
    unknown = sorted(set(rules["schemes"]) - set(columns))
    if unknown:
        raise SchemeError(f"{target}: unknown schemes {unknown}")
    result = []
    for scheme in rules["schemes"]:
        split = logo_split(universe, f"{target}_{scheme}", target, columns[scheme])
        assert_fold_count(split, expected[scheme])
        check_split(frame, split)
        result.append(split)
    return result


def build_splits(
    frame: pd.DataFrame, settings: dict, sites: dict[str, dict]
) -> tuple[list[Split], dict[str, pd.DataFrame]]:
    assert_targets_present(frame, settings)
    assert_cv_groups_match_sites(frame, sites)
    core = scope_rows(frame, settings)
    result, universes = [], {}
    for target in headline_targets(settings):
        universe = core[core[TARGET] == target]
        universes[target] = universe
        result += headline_splits(frame, universe, settings, target)
        result += ladder_splits(frame, universe, settings, target)
        result += sensitivity_splits(frame, universe, sites, settings, target)
    for target in station_targets(settings):
        universe = station_universe(core, target_stations(sites, settings, target), target)
        universes[target] = universe
        result += station_target_splits(frame, universe, settings, target)
    return result, universes


def split_file_name(split: Split) -> str:
    seed = "" if split.seed is None else f"__seed{split.seed}"
    return f"{split.splitter}__{split.target}{seed}.parquet"


def split_table(split: Split, frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    indexed = frame.set_index(ROW_INDEX)[keys]
    parts = []
    for fold in split.folds:
        for role, rows in ((TRAIN, fold.train), (TEST, fold.test)):
            part = indexed.loc[rows].reset_index()
            part.insert(0, "role", role)
            part.insert(0, "fold", fold.name)
            part.insert(0, "outer_fold", fold.outer)
            parts.append(part)
    result = pd.concat(parts, ignore_index=True)
    result["outer_fold"] = result["outer_fold"].astype("string")
    return result


def fold_counts(split: Split) -> list[dict]:
    return [
        {
            "outer_fold": fold.outer,
            "fold": fold.name,
            "train_rows": int(len(fold.train)),
            "test_rows": int(len(fold.test)),
        }
        for fold in split.folds
    ]


def assert_out_dir_allowed(out_dir: Path) -> None:
    if out_dir.resolve().is_relative_to(RAW_DATA_DIR.resolve()):
        raise OutDirError(f"{out_dir} is inside {RAW_DATA_DIR}")


def write_splits(
    splits: list[Split], frame: pd.DataFrame, settings: dict, out_dir: Path
) -> list[dict]:
    keys = settings["scope"]["join_keys"]
    entries = []
    for split in splits:
        path = out_dir / split_file_name(split)
        split_table(split, frame, keys).to_parquet(path, index=False)
        entries.append(
            {
                "file": path.name,
                "sha256": primary_module.file_sha256(path),
                "splitter": split.splitter,
                "target": split.target,
                "seed": split.seed,
                "group_column": split.group_column,
                "folds": len(split.folds),
                "rows": int(len(split.rows)),
                "fold_rows": fold_counts(split),
            }
        )
    return entries


def group_counts_dict(universes: dict[str, pd.DataFrame]) -> dict:
    result = {}
    for target, universe in universes.items():
        counts = group_row_counts(universe)
        result[target] = {
            row.cv_group: {"rows": int(row.rows), "stations": int(row.stations)}
            for row in counts.itertuples(index=False)
        }
    return result


def manifest_dict(
    entries: list[dict],
    universes: dict[str, pd.DataFrame],
    table_path: Path,
    table_digest: str,
    frame: pd.DataFrame,
    settings: dict,
    repo_root: Path,
) -> dict:
    return {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": primary_module.git_state(repo_root),
        "validation_config_sha256": primary_module.file_sha256(CONFIG_PATH),
        "configs_sha256": {
            path.name: primary_module.file_sha256(path)
            for path in (CONFIG_PATH, audit.SITES_PATH, audit.CONFIG_PATH)
        },
        "inputs": [
            {
                "path": str(table_path.resolve().relative_to(repo_root.resolve())),
                "sha256": table_digest,
                "rows": int(len(frame)),
                "columns_read": metadata_columns(settings),
            }
        ],
        "row_id": settings["scope"]["join_keys"],
        "row_index": "position of the row in the input table",
        "unregistered_rules": [INNER_RULE],
        "group_counts": group_counts_dict(universes),
        "splits": entries,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


def table_path(settings: dict, audit_settings: dict, repo_root: Path) -> Path:
    path = repo_root / audit_settings["table_path"]
    if path.stem != settings["scope"]["modelling_table"]:
        raise StationSetError(f"{path.name} is not {settings['scope']['modelling_table']}")
    return path


def load_inputs(repo_root: Path = REPO_ROOT) -> dict:
    settings = load_config()
    audit_settings = audit.load_config()
    path = table_path(settings, audit_settings, repo_root)
    digest = audit.verify_table(path, audit_settings["expected_sha256_prefix"])
    frame = read_metadata(path, settings)
    if len(frame) != audit_settings["expected_overpass_rows"]:
        raise audit.JoinError(f"modelling table has {len(frame)} rows")
    sites = table.site_layers(table.read_yaml(audit.SITES_PATH))
    return {"settings": settings, "frame": frame, "sites": sites, "path": path, "digest": digest}


def run(out_dir: Path, repo_root: Path = REPO_ROOT) -> dict:
    assert_out_dir_allowed(out_dir)
    inputs = load_inputs(repo_root)
    frame, settings = inputs["frame"], inputs["settings"]
    splits, universes = build_splits(frame, settings, inputs["sites"])
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = write_splits(splits, frame, settings, out_dir)
    if primary_module.file_sha256(inputs["path"]) != inputs["digest"]:
        raise audit.TableHashError("the modelling table changed during the run")
    manifest = manifest_dict(
        entries, universes, inputs["path"], inputs["digest"], frame, settings, repo_root
    )
    manifest_path = out_dir / MANIFEST_FILE
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    lines = [f"{entry['sha256']}  {entry['file']}" for entry in entries]
    checksum_path = out_dir / CHECKSUM_FILE
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "frame": frame,
        "settings": settings,
        "sites": inputs["sites"],
        "splits": splits,
        "universes": universes,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "checksum_path": checksum_path,
    }
