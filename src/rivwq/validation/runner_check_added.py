from __future__ import annotations

import numpy as np

from rivwq.validation import features as ft
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_guards as guards
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import Unit

WITH_STATIONS = "with_stations"


def with_stations_scenarios(units: list[Unit]) -> list[tuple[str, str]]:
    return sorted({(unit.target, unit.scenario) for unit in units if unit.rule == WITH_STATIONS})


def added_rows(split, universe) -> np.ndarray:
    split_rows = np.unique(split[sp.ROW_INDEX].to_numpy(dtype="int64"))
    return np.setdiff1d(split_rows, universe[sp.ROW_INDEX].to_numpy(dtype="int64"))


def entry_for(target: str, scenario: str, name: str, rows, inputs: dict, patterns: dict) -> dict:
    settings, amendments = inputs["settings"], inputs["amendments"]
    features, _ = ft.feature_table(rows, settings, amendments, patterns)
    common = ft.common_rows(features, list(inputs["registry"].values()), settings)
    return {
        "target": target,
        "scenario": scenario,
        "file": name,
        "stations": sorted(rows[sp.SITE].unique()),
        "added_rows": int(len(rows)),
        "complete_case_rows": {rule: int(len(index)) for rule, index in common.items()},
        "missing_per_feature": {key: int(value) for key, value in features.isna().sum().items()},
    }


def added_station_counts(units: list[Unit], sources: rd.Sources, inputs: dict) -> dict:
    settings, runner = inputs["settings"], inputs["runner"]
    patterns = sources.band["column_patterns"]
    with guards.ReadGuard(
        runner["forbidden_inputs"], runner["target_value_columns"], allow_target_values=False
    ) as guard:
        splits = {}
        for target, scenario in with_stations_scenarios(units):
            name = rd.split_name(scenario, target, settings)
            splits[(target, scenario, name)] = ft.read_split(sources.splits_dir / name, settings)
        extra = np.unique(
            np.concatenate(
                [split[sp.ROW_INDEX].to_numpy(dtype="int64") for split in splits.values()]
                or [np.array([], dtype="int64")]
            )
        )
        tables = rd.load_tables(sources, inputs, extra_rows=extra)
        entries = []
        for (target, scenario, name), split in splits.items():
            ids = added_rows(split, tables["universes"][target])
            rows = tables["joined"].loc[ids]
            entries.append(entry_for(target, scenario, name, rows, inputs, patterns))
    target_columns = set(runner["target_value_columns"])
    return {
        "entries": entries,
        "reads": guard.reads,
        "target_value_columns_read": sorted(
            {column for read in guard.reads for column in read["columns"]} & target_columns
        ),
    }


def summary_lines(result: dict) -> list[str]:
    lines = []
    for entry in result["entries"]:
        missing = {name: n for name, n in entry["missing_per_feature"].items() if n}
        full = entry["complete_case_rows"][ft.FULL_RULE]
        lines.append(
            f"{entry['target']} {entry['scenario']}: {entry['added_rows']} added-station rows "
            f"({', '.join(entry['stations'])}), {full} complete-case on {ft.FULL_RULE}"
        )
        lines.append(f"  missing values per feature on added rows (non-zero): {missing}")
    return lines
