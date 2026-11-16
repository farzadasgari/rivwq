from __future__ import annotations

from pathlib import Path

import yaml

from rivwq.validation import gate_table_audit as audit

AMENDMENTS_PATH = audit.REPO_ROOT / "config" / "validation_amendments.yaml"
LEAF = None
SCHEMA = {
    "amends": LEAF,
    "decision": LEAF,
    "min_rows_rule": {
        "row_count": LEAF,
        "included_when_rows_at_least": LEAF,
        "applies_to": LEAF,
        "excluded_groups_shown_and_flagged": LEAF,
        "wins_denominator": LEAF,
        "jackknife_drops": LEAF,
        "worst_group_over": LEAF,
        "worst_group_dropped": LEAF,
        "worst_group_flagged_if_below_min_rows": LEAF,
        "label_states_excluded_groups": LEAF,
    },
    "no_gain": {
        "full_worse_when": LEAF,
    },
    "sign_flip": {
        "alternative": LEAF,
        "ties_count_as_extreme": LEAF,
        "enumeration": LEAF,
    },
    "block_bootstrap": {
        "sensitivity_blocks": LEAF,
        "sensitivity_block_month_lists": LEAF,
        "stations_of_group_together": LEAF,
    },
}


class AmendmentKeyError(ValueError):
    pass


class UnsupportedSettingError(ValueError):
    pass


def key_paths(mapping: dict, prefix: str = "") -> set[str]:
    paths = set()
    for key, value in mapping.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            paths |= key_paths(value, f"{path}.")
        else:
            paths.add(path)
    return paths


def check_keys(amendments: dict) -> None:
    if not isinstance(amendments, dict):
        raise AmendmentKeyError("the amendments file is not a mapping")
    found = key_paths(amendments)
    expected = key_paths(SCHEMA)
    unknown = sorted(found - expected)
    missing = sorted(expected - found)
    if unknown or missing:
        raise AmendmentKeyError(f"unknown keys {unknown}, missing keys {missing}")


def load_amendments(path: Path = AMENDMENTS_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        amendments = yaml.safe_load(handle)
    check_keys(amendments)
    return amendments


def require(value: object, supported: object, name: str) -> None:
    if value != supported:
        raise UnsupportedSettingError(f"{name} = {value!r}; this code supports {supported!r}")
