from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from rivwq.matching import table
from rivwq.validation import splits as sp

CONFIG_NAME = "config/out_of_time_scenarios.yaml"
CONFIG_PATH = sp.REPO_ROOT / CONFIG_NAME
EVERY_ROW = "every_row"
APPROVED_ONLY = "approval_equals_approved"
WITHOUT_STATIONS = "station_not_in_list"


class ScenarioConfigError(ValueError):
    pass


class ApprovalValueError(ValueError):
    pass


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def config_problems(config: dict, repo_root: Path = sp.REPO_ROOT) -> list[str]:
    validation = read_yaml(repo_root / "config" / "validation.yaml")
    gate_a = read_yaml(repo_root / "config" / "gate_a.yaml")
    approval = config["approval"]
    checks = {
        "scenario names": (list(config["scenarios"]), validation["out_of_time_scenarios"]),
        "four stations in validation.yaml": (
            config["excluded_stations"],
            validation["high_provisional"]["stations"],
        ),
        "four stations in gate_a.yaml": (
            config["excluded_stations"],
            gate_a["out_of_time"]["scenario_c_excluded_sites"],
        ),
        "approved value": (approval["approved"], table.APPROVAL_APPROVED),
        "provisional value": (approval["provisional"], table.APPROVAL_PROVISIONAL),
        "rules": (
            sorted(entry["rule"] for entry in config["scenarios"].values()),
            sorted([EVERY_ROW, APPROVED_ONLY, WITHOUT_STATIONS]),
        ),
        "test rows only": (config["out_of_time_scenarios"]["acts_on"], "test_rows_only"),
    }
    return [
        f"{name}: config {found!r}, frozen settings {expected!r}"
        for name, (found, expected) in checks.items()
        if found != expected
    ]


def assert_config(config: dict, repo_root: Path = sp.REPO_ROOT) -> None:
    problems = config_problems(config, repo_root)
    if problems:
        raise ScenarioConfigError("; ".join(problems))


def code_names(config: dict) -> dict[str, str]:
    return {name: entry["code_name"] for name, entry in config["scenarios"].items()}


def missing_approval(rows: pd.DataFrame, config: dict) -> pd.Series:
    return rows[config["approval"]["column"]].isna()


def assert_approval_values(rows: pd.DataFrame, config: dict) -> None:
    approval = config["approval"]
    column = approval["column"]
    allowed = {approval["approved"], approval["provisional"]}
    other = rows[column].notna() & ~rows[column].isin(allowed)
    if other.any():
        values = sorted(str(value) for value in rows.loc[other, column].unique())
        raise ApprovalValueError(
            f"{int(other.sum())} test rows have another {column} value {values}; allowed "
            f"{sorted(allowed)} or missing (no reading in the window); no row is dropped silently"
        )


def filter_rows(rows: pd.DataFrame, scenario: str, config: dict) -> pd.DataFrame:
    if scenario not in config["scenarios"]:
        raise ScenarioConfigError(f"unknown scenario {scenario!r}")
    rule = config["scenarios"][scenario]["rule"]
    if rule == EVERY_ROW:
        return rows
    if rule == APPROVED_ONLY:
        assert_approval_values(rows, config)
        return rows[rows[config["approval"]["column"]] == config["approval"]["approved"]]
    if rule == WITHOUT_STATIONS:
        stations = rows[config["station_column"]].astype(str)
        return rows[~stations.isin(config["excluded_stations"])]
    raise ScenarioConfigError(f"unknown rule {rule!r} of {scenario}")


def scenario_rows(rows: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    assert_approval_values(rows, config)
    return {name: filter_rows(rows, name, config) for name in config["scenarios"]}


def scenario_counts(rows: pd.DataFrame, config: dict) -> dict[str, int]:
    return {name: int(len(part)) for name, part in scenario_rows(rows, config).items()}


def missing_approval_counts(rows: pd.DataFrame, config: dict) -> dict[str, int]:
    return {
        name: int(missing_approval(part, config).sum())
        for name, part in scenario_rows(rows, config).items()
    }
