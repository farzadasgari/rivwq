import pandas as pd
import pytest

from rivwq.matching import gate_rule, overpass, overpass_report
from tests.test_overpass import KEY, RULE, UNIT, make_row, table

SITES = {
    "01": {"layer": "core", "cv_group": "a", "targets": {"turbidity": True}},
    "02": {"layer": "core", "cv_group": "b", "targets": {"turbidity": True}},
}


def verdict(configuration, target, label, consequences=""):
    return {
        "configuration": configuration,
        "target": target,
        "verdict": label,
        "consequences": consequences,
    }


def governing(row, new):
    frame = pd.DataFrame(
        [
            verdict(overpass_report.ROW_UNIT, "turbidity", row[0], row[1]),
            verdict(overpass_report.OVERPASS_UNIT, "turbidity", new[0], new[1]),
        ]
    )
    return overpass_report.governing_verdicts(frame, UNIT).iloc[0]


def test_the_less_favourable_verdict_governs():
    result = governing((gate_rule.GO, ""), (gate_rule.CAVEAT, "weights"))
    assert result["governing_verdict"] == gate_rule.CAVEAT
    assert result["overpass_less_favourable"]


def test_a_more_favourable_overpass_verdict_never_upgrades_the_registered_one():
    result = governing((gate_rule.CAVEAT, "weights"), (gate_rule.GO, ""))
    assert result["governing_verdict"] == gate_rule.CAVEAT
    assert not result["overpass_less_favourable"]


def test_a_consequence_triggered_under_either_unit_is_applied():
    result = governing((gate_rule.CAVEAT, "weights"), (gate_rule.CAVEAT, "excluded"))
    assert result["applied_consequences"] == "excluded|weights"


def test_no_go_is_the_least_favourable_label():
    result = governing((gate_rule.CAVEAT, ""), (gate_rule.NO_GO, ""))
    assert result["governing_verdict"] == gate_rule.NO_GO


def test_exploratory_ranks_like_a_caveat_and_below_go():
    result = governing((gate_rule.GO, ""), (gate_rule.EXPLORATORY, ""))
    assert result["governing_verdict"] == gate_rule.EXPLORATORY


def test_missing_consequences_are_treated_as_none():
    assert overpass_report.split_consequences(float("nan")) == set()
    assert overpass_report.split_consequences("a|b") == {"a", "b"}


def doubled_rows():
    rows = []
    for site in ("01", "02"):
        for day in range(1, 4):
            date = f"2024-03-0{day} 16:00:0"
            rows.append(make_row(site, f"{site}a{day}", "14SQJ", date + "1", 500))
            rows.append(make_row(site, f"{site}b{day}", "14SQH", date + "7", 400))
    frame = table(rows)
    frame["cv_group"] = frame["site_no"].map(
        {site: info["cv_group"] for site, info in SITES.items()}
    )
    return frame


def test_rows_per_target_equal_distinct_station_days_after_the_collapse():
    kept, _ = overpass.collapse(doubled_rows(), KEY, UNIT)
    result = overpass_report.rows_per_target(kept, kept.iloc[0:0])
    gate = result[result["file"] == "gate"].iloc[0]
    assert gate["rows"] == gate["station_days"] == 6
    assert bool(gate["rows_equal_station_days"])


def test_rows_per_target_exceed_station_days_before_the_collapse():
    frame = doubled_rows()
    result = overpass_report.rows_per_target(frame, frame.iloc[0:0])
    gate = result[result["file"] == "gate"].iloc[0]
    assert gate["rows"] == 12
    assert gate["station_days"] == 6
    assert not bool(gate["rows_equal_station_days"])


def test_unit_counts_report_both_periods_and_the_largest_group_share():
    frame = doubled_rows()
    kept, _ = overpass.collapse(frame, KEY, UNIT)
    result = overpass_report.unit_counts("overpass_unit", kept, kept.iloc[0:0], RULE).iloc[0]
    assert result["rows_gate"] == 6
    assert result["rows_sealed"] == 0
    assert result["largest_group_share"] == pytest.approx(0.5)


def test_station_target_counts_add_dropped_rows():
    frame = doubled_rows()
    kept, dropped = overpass.collapse(frame, KEY, UNIT)
    empty = kept.iloc[0:0]
    result = overpass_report.station_target_counts(kept, empty, dropped, empty)
    assert result["rows_gate"].sum() == 6
    assert result["dropped_gate"].sum() == 6


def test_verdict_table_adds_the_without_site_rows_for_both_units():
    kept, _ = overpass.collapse(doubled_rows(), KEY, UNIT)
    frames = {
        overpass_report.ROW_UNIT: doubled_rows(),
        overpass_report.OVERPASS_UNIT: kept,
    }
    table_ = overpass_report.verdict_table(frames, SITES, RULE, "02")
    labels = set(table_["configuration"])
    assert labels == {
        "row_unit_registered",
        "row_unit_registered_without_02",
        "overpass_unit",
        "overpass_unit_without_02",
    }


def test_verdict_counts_rows_not_station_days():
    kept, _ = overpass.collapse(doubled_rows(), KEY, UNIT)
    frames = {
        overpass_report.ROW_UNIT: doubled_rows(),
        overpass_report.OVERPASS_UNIT: kept,
    }
    result = overpass_report.verdict_table(frames, SITES, RULE, "02")
    pooled = result[(result["target"] == "turbidity") & result["kind"].eq("core")]
    by_label = pooled.set_index("configuration")["pooled_rows"]
    assert by_label["row_unit_registered"] == 12
    assert by_label["overpass_unit"] == 6
