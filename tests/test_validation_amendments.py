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


def write_yaml(tmp_path: Path, content: dict) -> Path:
    path = tmp_path / "amendments.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_amendments_file_has_exactly_the_schema_keys():
    loaded = am.load_amendments()
    assert am.key_paths(loaded) == am.key_paths(am.SCHEMA)


def test_amendments_values_are_the_d13_answers():
    assert am.load_amendments() == EXPECTED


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
    content = copy.deepcopy(EXPECTED)
    content["extra"] = 1
    with pytest.raises(am.AmendmentKeyError, match="extra"):
        am.load_amendments(write_yaml(tmp_path, content))


def test_loader_rejects_an_unknown_nested_key(tmp_path):
    content = copy.deepcopy(EXPECTED)
    content["sign_flip"]["one_sided"] = True
    with pytest.raises(am.AmendmentKeyError, match="sign_flip.one_sided"):
        am.load_amendments(write_yaml(tmp_path, content))


def test_loader_rejects_a_missing_key(tmp_path):
    content = copy.deepcopy(EXPECTED)
    del content["no_gain"]["full_worse_when"]
    with pytest.raises(am.AmendmentKeyError, match="no_gain"):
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
