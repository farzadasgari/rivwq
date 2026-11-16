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
    "d15_decision": LEAF,
    "band_source": {
        "files": {"file": LEAF, "names": {"tidy_dir": LEAF, "file_pattern": LEAF}},
        "variant": {
            "file": LEAF,
            "names": {"roi": LEAF, "erosion_px": LEAF, "cloud_variant": LEAF},
        },
        "years": {"file": LEAF, "names": {"first_year": LEAF, "last_year": LEAF}},
        "year_taken_from": LEAF,
        "column_patterns": {"median": LEAF, "mean": LEAF},
        "join_keys": LEAF,
        "offset_check_column": LEAF,
        "target_value_read": LEAF,
    },
    "reflectance_offset": {
        "applied_in_stored_dn": LEAF,
        "offset_subtracted": LEAF,
        "evidence": LEAF,
        "stated_in_repo_file": LEAF,
        "check": {
            "split_baseline": LEAF,
            "bands": LEAF,
            "statistic": LEAF,
            "quantiles": LEAF,
            "stop_quantiles": LEAF,
            "stop_if_newer_higher_by_dn_at_least": LEAF,
            "scenes": LEAF,
        },
    },
    "dn_flag": {
        "statistic": LEAF,
        "same_rows_in_every_sensitivity": LEAF,
        "comparison_rule": {
            "file": LEAF,
            "names": {"bands": LEAF, "reducers": LEAF, "threshold_dn": LEAF},
        },
    },
    "added_feature_sensitivities": {
        "base_set": LEAF,
        "mean_variant_indices_from": LEAF,
        "rows": LEAF,
        "missing_value_on_rows": LEAF,
        "rows_shrunk": LEAF,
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


def named_values(pointer_section: dict, root: Path = audit.REPO_ROOT) -> dict:
    with open(root / pointer_section["file"], encoding="utf-8") as handle:
        source = yaml.safe_load(handle)
    return {name: resolve(source, pointer) for name, pointer in pointer_section["names"].items()}


def band_source_settings(amendments: dict, root: Path = audit.REPO_ROOT) -> dict:
    section = amendments["band_source"]
    return {
        **named_values(section["files"], root),
        **named_values(section["years"], root),
        "variant": named_values(section["variant"], root),
        "column_patterns": dict(section["column_patterns"]),
        "join_keys": list(section["join_keys"]),
        "offset_check_column": section["offset_check_column"],
    }


def dn_comparison_rule(amendments: dict, root: Path = audit.REPO_ROOT) -> dict:
    return named_values(amendments["dn_flag"]["comparison_rule"], root)
