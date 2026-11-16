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
    "d14_decision": LEAF,
    "raw_scale_bias": {
        "definition": LEAF,
        "negative_means": LEAF,
        "caption_states_definition": LEAF,
        "never_called": LEAF,
    },
    "fchl_block_bootstrap": {
        "schemes": LEAF,
        "statistic": LEAF,
        "block_unit": LEAF,
        "stations_of_group_together": LEAF,
        "settings_section": LEAF,
        "per_station_deltas": LEAF,
        "label_assigned": LEAF,
        "min_rows_rule": LEAF,
        "equals_two_level_bootstrap_with_one_group": LEAF,
        "reported_as": LEAF,
    },
    "out_of_time": {
        "statistic": LEAF,
        "bootstrap": LEAF,
        "block_unit": LEAF,
        "blocks_resampled_within_each_included_group": LEAF,
        "groups_resampled": LEAF,
        "settings_section": LEAF,
        "gain": LEAF,
        "reported_per_scenario": LEAF,
        "fchl_statistic": LEAF,
        "pooled_delta": {
            "role": LEAF,
            "rows": LEAF,
            "includes_groups_below_min_rows": LEAF,
            "interval": LEAF,
            "used_for_tag_or_label": LEAF,
        },
    },
    "agreement_tag": {
        "reporting_only": LEAF,
        "changes_label": LEAF,
        "replaces_disagreements_rule": LEAF,
        "numbers_shown_with_tag": LEAF,
        "confirmed": LEAF,
        "not_confirmed": LEAF,
        "not_applicable": LEAF,
        "clear_gain_confirmed_when": LEAF,
        "clear_gain_threshold": LEAF,
        "no_gain_confirmed_when": LEAF,
        "no_gain_not_confirmed_when": LEAF,
        "unclear": LEAF,
        "without_label": LEAF,
    },
    "n_eff_settings": {
        "file": LEAF,
        "keys": LEAF,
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


def resolve(mapping: dict, pointer: str) -> object:
    value = mapping
    for key in pointer.split("."):
        value = value[key]
    return value


def pointed_values(pointer_section: dict, root: Path = audit.REPO_ROOT) -> dict:
    with open(root / pointer_section["file"], encoding="utf-8") as handle:
        source = yaml.safe_load(handle)
    return {pointer.split(".")[-1]: resolve(source, pointer) for pointer in pointer_section["keys"]}


def n_eff_settings(amendments: dict) -> dict:
    return pointed_values(amendments["n_eff_settings"])
