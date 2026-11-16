import copy
from pathlib import Path

import pytest
import yaml

from rivwq.validation import amendments as am
from rivwq.validation import splits

EXPECTED = {
    "amends": "config/validation.yaml",
    "decision": "D13",
    "min_rows_rule": {
        "row_count": "held_out_test_rows_per_comparison",
        "included_when_rows_at_least": "metrics.min_rows_for_macro_average",
        "applies_to": [
            "macro_skill",
            "median_group_skill",
            "mean_delta",
            "gain",
            "wins",
            "jackknife",
            "sign_flip",
            "group_bootstrap",
            "month_block_bootstrap",
        ],
        "excluded_groups_shown_and_flagged": True,
        "wins_denominator": "included_groups",
        "jackknife_drops": "one_included_group_at_a_time",
        "worst_group_over": "all_groups",
        "worst_group_dropped": False,
        "worst_group_flagged_if_below_min_rows": True,
        "label_states_excluded_groups": True,
    },
    "no_gain": {"full_worse_when": "mean_delta_above_zero"},
    "sign_flip": {
        "alternative": "two_sided",
        "ties_count_as_extreme": True,
        "enumeration": "exact_over_included_groups",
    },
    "block_bootstrap": {
        "sensitivity_blocks": "calendar_quarters",
        "sensitivity_block_month_lists": [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]],
        "stations_of_group_together": True,
    },
}
D14_EXPECTED = {
    "d14_decision": "D14",
    "raw_scale_bias": {
        "definition": "mean(predicted - observed)",
        "negative_means": "under_prediction",
        "caption_states_definition": True,
        "never_called": "PBIAS",
    },
    "fchl_block_bootstrap": {
        "schemes": ["leave_one_station_out", "leave_year_out"],
        "statistic": "pooled_delta_over_all_held_out_rows",
        "block_unit": ["year", "month"],
        "stations_of_group_together": True,
        "settings_section": "bootstrap",
        "per_station_deltas": "point_estimates_without_intervals",
        "label_assigned": False,
        "min_rows_rule": "same_as_d13",
        "equals_two_level_bootstrap_with_one_group": True,
        "reported_as": "within_river_exploratory",
    },
    "out_of_time": {
        "statistic": "mean_of_included_group_deltas",
        "bootstrap": "two_level_month_block",
        "block_unit": ["group", "year", "month"],
        "blocks_resampled_within_each_included_group": True,
        "groups_resampled": False,
        "settings_section": "bootstrap",
        "gain": "1 - exp(mean_delta)",
        "reported_per_scenario": True,
        "fchl_statistic": "fchl_block_bootstrap",
        "pooled_delta": {
            "role": "secondary",
            "rows": "every_held_out_row_of_scenario",
            "includes_groups_below_min_rows": True,
            "interval": False,
            "used_for_tag_or_label": False,
        },
    },
    "agreement_tag": {
        "reporting_only": True,
        "changes_label": False,
        "replaces_disagreements_rule": False,
        "numbers_shown_with_tag": True,
        "confirmed": "confirmed",
        "not_confirmed": "not_confirmed",
        "not_applicable": "not_applicable",
        "clear_gain_confirmed_when": "upper_below_zero_and_gain_at_least_threshold",
        "clear_gain_threshold": "label.gain_threshold",
        "no_gain_confirmed_when": "interval_includes_zero_or_lies_above_zero",
        "no_gain_not_confirmed_when": "upper_below_zero",
        "unclear": "not_applicable",
        "without_label": "no_tag",
    },
    "n_eff_settings": {
        "file": "config/matching.yaml",
        "keys": ["gate_a.autocorrelation_max_gap_days", "gate_a.autocorrelation_clip"],
    },
}


def write_yaml(tmp_path: Path, content: dict) -> Path:
    path = tmp_path / "amendments.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_amendments_file_has_exactly_the_schema_keys():
    loaded = am.load_amendments()
    assert am.key_paths(loaded) == am.key_paths(am.SCHEMA)


def test_amendments_values_are_the_d13_and_d14_answers():
    assert am.load_amendments() == {**EXPECTED, **D14_EXPECTED}


def test_n_eff_pointer_resolves_to_the_frozen_gate_a_values():
    assert am.n_eff_settings(am.load_amendments()) == {
        "autocorrelation_max_gap_days": 6.0,
        "autocorrelation_clip": 0.99,
    }


def test_n_eff_pointer_copies_no_value():
    section = am.load_amendments()["n_eff_settings"]
    assert all(isinstance(pointer, str) for pointer in section["keys"])


def test_n_eff_pointer_to_a_missing_key_stops():
    section = {"file": "config/matching.yaml", "keys": ["gate_a.no_such_key"]}
    with pytest.raises(KeyError):
        am.pointed_values(section)


def test_tag_threshold_pointer_resolves_to_the_frozen_gain_threshold():
    pointer = am.load_amendments()["agreement_tag"]["clear_gain_threshold"]
    assert am.resolve(splits.load_config(), pointer) == 0.05


def test_d14_sections_agree_with_the_frozen_config():
    settings = splits.load_config()
    loaded = am.load_amendments()
    assert loaded["fchl_block_bootstrap"]["schemes"] == settings["splits"]["fchl"]["schemes"]
    assert loaded["out_of_time"]["block_unit"] == settings["bootstrap"]["blocks"]["unit"]
    assert (
        loaded["fchl_block_bootstrap"]["block_unit"] == settings["bootstrap"]["blocks"]["unit"][1:]
    )
    assert loaded["out_of_time"]["gain"] == settings["inference"]["gain"]
    assert loaded["fchl_block_bootstrap"]["reported_as"] == settings["label"]["fchl_reported_as"]
    for section in ["fchl_block_bootstrap", "out_of_time"]:
        assert loaded[section]["settings_section"] in settings


def test_min_rows_pointer_resolves_to_the_frozen_value():
    settings = splits.load_config()
    section, key = EXPECTED["min_rows_rule"]["included_when_rows_at_least"].split(".")
    assert settings[section][key] == 30


def test_quarter_months_partition_the_year_in_blocks_of_the_frozen_length():
    settings = splits.load_config()
    blocks = am.load_amendments()["block_bootstrap"]["sensitivity_block_month_lists"]
    months = [month for block in blocks for month in block]
    assert sorted(months) == list(range(1, 13))
    assert all(
        len(block) == settings["bootstrap"]["blocks"]["sensitivity_block_months"]
        for block in blocks
    )
    assert all(block == sorted(block) for block in blocks)


def test_loader_rejects_an_unknown_top_level_key(tmp_path):
    content = {**copy.deepcopy(EXPECTED), **copy.deepcopy(D14_EXPECTED)}
    content["extra"] = 1
    with pytest.raises(am.AmendmentKeyError, match="extra"):
        am.load_amendments(write_yaml(tmp_path, content))


def test_loader_rejects_an_unknown_nested_key(tmp_path):
    content = {**copy.deepcopy(EXPECTED), **copy.deepcopy(D14_EXPECTED)}
    content["sign_flip"]["one_sided"] = True
    with pytest.raises(am.AmendmentKeyError, match="sign_flip.one_sided"):
        am.load_amendments(write_yaml(tmp_path, content))


def test_loader_rejects_a_missing_key(tmp_path):
    content = {**copy.deepcopy(EXPECTED), **copy.deepcopy(D14_EXPECTED)}
    del content["no_gain"]["full_worse_when"]
    with pytest.raises(am.AmendmentKeyError, match="no_gain"):
        am.load_amendments(write_yaml(tmp_path, content))


@pytest.mark.parametrize(
    "section", ["raw_scale_bias", "fchl_block_bootstrap", "out_of_time", "agreement_tag"]
)
def test_loader_rejects_an_unknown_key_in_a_d14_section(tmp_path, section):
    content = {**copy.deepcopy(EXPECTED), **copy.deepcopy(D14_EXPECTED)}
    content[section]["extra"] = True
    with pytest.raises(am.AmendmentKeyError, match=f"{section}.extra"):
        am.load_amendments(write_yaml(tmp_path, content))


@pytest.mark.parametrize(
    "path",
    [
        ("d14_decision",),
        ("raw_scale_bias", "definition"),
        ("out_of_time", "pooled_delta", "interval"),
        ("agreement_tag", "without_label"),
        ("n_eff_settings", "keys"),
    ],
)
def test_loader_rejects_a_missing_d14_key(tmp_path, path):
    content = {**copy.deepcopy(EXPECTED), **copy.deepcopy(D14_EXPECTED)}
    parent = content
    for key in path[:-1]:
        parent = parent[key]
    del parent[path[-1]]
    with pytest.raises(am.AmendmentKeyError, match=path[-1]):
        am.load_amendments(write_yaml(tmp_path, content))


def test_loader_rejects_a_non_mapping(tmp_path):
    path = tmp_path / "amendments.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(am.AmendmentKeyError):
        am.load_amendments(path)


def test_amendments_file_has_no_comment_character():
    assert "#" not in am.AMENDMENTS_PATH.read_text(encoding="utf-8")


def test_require_rejects_an_unsupported_value():
    with pytest.raises(am.UnsupportedSettingError):
        am.require("one_sided", "two_sided", "sign_flip.alternative")
