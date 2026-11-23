import sys

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import amendments as am
from rivwq.validation import metrics, scoring
from rivwq.validation import out_of_time as oot
from rivwq.validation import out_of_time_scenarios as scen
from rivwq.validation import out_of_time_scoring as ots
from rivwq.validation import splits as sp
from tests import support_out_of_time as sot

CONFIG = sot.config()
SETTINGS = sot.inputs()["settings"]
AMENDMENTS = sot.inputs()["amendments"]
GROUP_SIZES = {"alpha": 60, "beta": 48, "gamma": 12}
NO_RATING_STATION = "beta_2"
STATUS = {"status_line": CONFIG["out_of_time"]["status_line"], "run_mode": "out-of-time run"}
SET_ERROR = {"S": 1.0, "S_H": 0.8, "R": 0.6, "O": 0.5, "O_S": 0.4, "Full": 0.2}


def meta_rows(target: str) -> pd.DataFrame:
    rows = []
    for group, size in GROUP_SIZES.items():
        for k in range(size):
            day = pd.Timestamp("2025-01-03") + pd.Timedelta(days=11 * k)
            rows.append(
                {
                    sp.SITE: f"{group}_{k % 2 + 1}",
                    sp.DATE: day,
                    sp.CV_GROUP: group,
                    sp.YEAR: day.year,
                    "approval": "provisional" if k % 4 == 0 else "approved",
                    "spacecraft": sot.SPACECRAFT[k % 3],
                }
            )
    frame = pd.DataFrame(rows)
    frame.index = pd.Index(np.arange(len(frame), dtype="int64") + 100, name=sp.ROW_INDEX)
    return frame


def scoring_item(target: str, seed: int = 7) -> ots.ScoringInput:
    rng = np.random.default_rng(seed)
    meta = meta_rows(target)
    observed = pd.Series(rng.normal(1.0, 0.3, len(meta)), index=meta.index)
    raw = 10**observed if target == metrics.TURBIDITY else observed
    rows = meta[[sp.SITE, sp.DATE, sp.CV_GROUP]].copy()
    rows[ots.OBSERVED] = observed
    rows[ots.OBSERVED_RAW] = raw
    models = {}
    for learner in CONFIG["learners"]:
        for name, error in SET_ERROR.items():
            columns = {
                s: observed + rng.normal(0, error, len(meta)) for s in CONFIG["learner_seeds"]
            }
            models[(learner, name)] = pd.DataFrame(columns, index=meta.index)
    floors = {name: observed + rng.normal(0, 1.5, len(meta)) for name in CONFIG["floors"]}
    data = scoring.TargetPredictions(target, rows, models, floors)
    ratings = []
    for option in CONFIG["rating"]["options"]:
        values = observed + rng.normal(0, 0.9, len(meta))
        rated = meta[sp.SITE] != NO_RATING_STATION
        ratings.append(
            pd.DataFrame(
                {
                    sp.ROW_INDEX: meta.index,
                    sp.TARGET: target,
                    sp.SITE: meta[sp.SITE].to_numpy(),
                    "option": option,
                    "rating_status": np.where(rated, "rated", "no rating"),
                    "prediction": np.where(rated, values, np.nan),
                    "extrapolated": pd.array(
                        np.where(rated, np.arange(len(meta)) % 5 == 0, False), dtype="boolean"
                    ),
                }
            )
        )
    return ots.ScoringInput(target, data, meta, pd.concat(ratings, ignore_index=True))


def context(labels: dict) -> dict:
    return {
        "settings": SETTINGS,
        "amendments": AMENDMENTS,
        "config": CONFIG,
        "scenarios_config": scen.load_config(),
        "gate_settings": am.pointed_values(AMENDMENTS["n_eff_settings"], sot.REPO_ROOT),
        "labels": labels,
        "spacecraft": "spacecraft",
        "status": STATUS,
    }


@pytest.fixture(scope="module")
def tables():
    items = [scoring_item("turbidity"), scoring_item("dissolved_oxygen", 8)]
    labels = {"turbidity": "clear_gain", "dissolved_oxygen": "unclear"}
    return ots.score_all(items, context(labels))


def frame_of(item: ots.ScoringInput, learner: str) -> pd.DataFrame:
    return ots.learner_frames(item, SETTINGS, list(CONFIG["rating"]["options"]))[learner]


def test_generic_comparison_equals_the_frozen_out_of_time_result():
    frame = frame_of(scoring_item("turbidity"), "random_forest")
    ours = ots.two_level_comparison(frame, "Full", "R", SETTINGS, AMENDMENTS)
    frozen = oot.out_of_time_result(frame, SETTINGS, AMENDMENTS)
    for key in ("mean_delta", "gain", "interval_lower", "interval_upper", "pooled_delta_secondary"):
        assert ours[key] == frozen[key], key
    assert ours["included_groups"] == frozen["included_groups"] == ["alpha", "beta"]
    assert ours["excluded_groups"] == ["gamma"]


def test_results_cover_both_learners_and_three_scenarios_with_a_leading(tables):
    results = tables["results"]
    turbidity = results[results["target"] == "turbidity"]
    assert len(turbidity) == 6
    assert set(turbidity["scenario"]) == set(CONFIG["scenarios"])
    lead = turbidity[turbidity["leads_the_text"]]
    assert set(lead["scenario"]) == {"all_data_with_provisional_labels"}
    assert (turbidity["mean_delta"] < 0).all()
    assert results["status_line"].eq(CONFIG["out_of_time"]["status_line"]).all()


def test_agreement_uses_random_forest_and_the_words(tables):
    agreement = tables["agreement"]
    assert set(agreement["learner"]) == {"random_forest"}
    turbidity = agreement[agreement["target"] == "turbidity"]
    assert set(turbidity["tag"]) == {"confirmed"}
    do = agreement[agreement["target"] == "dissolved_oxygen"]
    assert set(do["tag"]) == {"not applicable"}
    assert agreement["interval_upper"].notna().all()


def test_no_gain_label_with_a_clear_gain_is_not_confirmed():
    item = scoring_item("turbidity")
    result = ots.score_all([item], context({"turbidity": "no_gain"}))
    assert set(result["agreement"]["tag"]) == {"not confirmed"}


def test_fchl_gets_no_tag_and_the_fchl_statistic():
    meta = meta_rows("fchl")
    meta[sp.CV_GROUP] = "kansas"
    item = scoring_item("fchl")
    item.data.rows[sp.CV_GROUP] = "kansas"
    item = ots.ScoringInput("fchl", item.data, meta, item.ratings)
    result = ots.score_all([item], context({}))
    assert set(result["agreement"]["tag"]) == {"no tag"}
    assert set(result["results"]["reported_as"]) == {SETTINGS["label"]["fchl_reported_as"]}


def test_group_below_30_rows_is_excluded_and_counted(tables):
    counts = tables["counts"]
    row = counts[(counts["target"] == "turbidity") & (counts["scenario"] == "approved_only")].iloc[
        0
    ]
    assert row["groups_below_min_rows"] == "gamma"
    assert row["groups_included"] == 2
    assert row["rows"] == sum(1 for size in GROUP_SIZES.values() for k in range(size) if k % 4)


def test_rating_comparisons_use_only_rated_rows_and_carry_no_tag(tables):
    rating = tables["rating"]
    chosen = rating[
        (rating["target"] == "turbidity")
        & (rating["scenario"] == "all_data_with_provisional_labels")
    ]
    lost = int((meta_rows("turbidity")[sp.SITE] == NO_RATING_STATION).sum())
    assert set(chosen["rows_without_rating"]) == {lost}
    assert set(chosen["rows_with_rating"]) == {sum(GROUP_SIZES.values()) - lost}
    assert set(chosen["comparison_name"]) == {"Full_vs_rating", "R_vs_rating"}
    assert set(chosen["tag"]) == {"no tag"}
    assert set(chosen["rating_wording"]) == {CONFIG["rating"]["wording"]}
    assert set(chosen["option_role"]) == {"main", "supplement"}


def test_rating_rows_report_extrapolated_shares_per_station(tables):
    rows = tables["rating_rows"]
    station = rows[(rows["target"] == "turbidity") & (rows[sp.SITE] == NO_RATING_STATION)]
    assert set(station["rows_with_rating"]) == {0}
    total = rows[
        (rows["target"] == "turbidity") & (rows[sp.SITE] == "all") & (rows["option"] == "A")
    ]
    assert len(total) == 3


def test_spacecraft_delta_equals_the_pooled_delta_of_the_subset(tables):
    item = scoring_item("turbidity")
    frame = frame_of(item, "random_forest")
    chosen = frame[item.meta["spacecraft"] == "S2C"]
    expected = oot.pooled_delta(chosen, "Full", "R")
    craft = tables["spacecraft"]
    row = craft[
        (craft["target"] == "turbidity")
        & (craft["learner"] == "random_forest")
        & (craft["scenario"] == "all_data_with_provisional_labels")
        & (craft["spacecraft"] == "S2C")
    ].iloc[0]
    assert row["pooled_delta"] == expected
    assert row["rows"] == len(chosen)


def test_spacecraft_training_note_is_neutral_and_only_for_s2c(tables):
    craft = tables["spacecraft"]
    notes = dict(zip(craft["spacecraft"], craft["training_note"], strict=False))
    assert notes == {"S2A": "", "S2B": "", "S2C": "few or no training rows"}
    assert not any(character.isdigit() for character in "".join(notes.values()))
    assert CONFIG["scoring"]["spacecraft_notes"] == {"S2C": "few or no training rows"}


def test_secondary_comparisons_carry_no_tag(tables):
    secondary = tables["secondary"]
    assert set(secondary["comparison"]) == {"R_vs_S_H", "S_H_vs_S"}
    assert set(secondary["tag"]) == {"no tag"}


def test_raw_scale_turbidity_only_and_noted(tables):
    raw = tables["raw_scale_turbidity"]
    assert set(raw["target"]) == {"turbidity"}
    assert raw["note"].str.contains("biased low").all()


def test_every_table_carries_the_status_and_the_index_lists_every_table(tables):
    for name, frame in tables.items():
        assert not frame.empty, name
        assert frame["status_line"].eq(CONFIG["out_of_time"]["status_line"]).all(), name
    index = ots.index_table(CONFIG, STATUS)
    outputs = CONFIG["scoring"]["outputs"]
    assert set(index["file"]) == {outputs[name] for name in tables}
    assert index["reading_order"].tolist() == list(range(1, len(index) + 1))


def test_labels_are_read_by_target_and_missing_labels_give_none():
    labels = pd.DataFrame({"target": ["turbidity", "fchl"], "label": ["clear_gain", ""]})
    assert ots.labels_by_target(labels, CONFIG) == {"turbidity": "clear_gain", "fchl": None}


def test_rating_comparisons_equal_an_independent_comparison_on_rated_rows(tables):
    item = scoring_item("turbidity")
    rating = tables["rating"]
    for learner in CONFIG["learners"]:
        frame = frame_of(item, learner)
        for option in CONFIG["rating"]["options"]:
            column = ots.rating_column(option)
            rated = frame[frame[column].notna()]
            for model in ("Full", "R"):
                expected = ots.two_level_comparison(rated, model, column, SETTINGS, AMENDMENTS)
                row = rating[
                    (rating["target"] == "turbidity")
                    & (rating["learner"] == learner)
                    & (rating["option"] == option)
                    & (rating["comparison_name"] == f"{model}_vs_rating")
                    & (rating["scenario"] == "all_data_with_provisional_labels")
                ].iloc[0]
                for key in ("mean_delta", "interval_lower", "interval_upper"):
                    assert row[key] == expected[key], (learner, option, model, key)


def test_extrapolated_shares_per_station_and_total_equal_known_values(tables):
    rows = tables["rating_rows"]
    chosen = rows[
        (rows["target"] == "turbidity")
        & (rows["option"] == "A")
        & (rows["scenario"] == "all_data_with_provisional_labels")
    ].set_index(sp.SITE)
    meta = meta_rows("turbidity")
    flags = pd.Series(np.arange(len(meta)) % 5 == 0, index=meta.index)
    rated = meta[sp.SITE] != NO_RATING_STATION
    for site_no, part in meta[rated].groupby(sp.SITE):
        assert chosen.loc[site_no, "extrapolated_share"] == flags.loc[part.index].mean()
        assert chosen.loc[site_no, "extrapolated_rows"] == int(flags.loc[part.index].sum())
    assert chosen.loc["all", "extrapolated_share"] == flags[rated].mean()
    assert np.isnan(chosen.loc[NO_RATING_STATION, "extrapolated_share"])


def test_missing_or_empty_label_stops_except_for_fchl():
    item = scoring_item("dissolved_oxygen", 8)
    for labels in ({}, {"dissolved_oxygen": None}, {"dissolved_oxygen": ""}):
        with pytest.raises(ots.MissingLabelError, match="dissolved_oxygen"):
            ots.score_all([item], context(labels))


def test_spacecraft_rows_without_a_value_are_kept_and_counted():
    item = scoring_item("turbidity")
    item.meta["spacecraft"] = item.meta["spacecraft"].astype(object)
    item.meta.iloc[:4, item.meta.columns.get_loc("spacecraft")] = None
    result = ots.score_all([item], context({"turbidity": "clear_gain"}))
    craft = result["spacecraft"]
    chosen = craft[
        (craft["learner"] == "random_forest")
        & (craft["scenario"] == "all_data_with_provisional_labels")
    ]
    assert int(chosen["rows"].sum()) == sum(GROUP_SIZES.values())
    assert int(chosen.loc[chosen["spacecraft"].isna(), "rows"].iloc[0]) == 4


def test_merged_skill_records_refuse_overlapping_keys():
    assert ots.merged({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
    with pytest.raises(ots.KeyOverlapError, match="'a'"):
        ots.merged({"a": 1}, {"a": 2})


@pytest.mark.parametrize("size", [1, 2, 3])
def test_groups_of_one_to_three_rows_pass_n_eff_and_raw_scale(size, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "GROUP_SIZES", {"alpha": size, "beta": 40})
    item = scoring_item("turbidity")
    gate = context({})["gate_settings"]
    n_eff = scoring.n_eff_table(item.data, SETTINGS, gate)
    assert set(n_eff[sp.CV_GROUP]) == {"alpha", "beta"}
    with np.errstate(all="ignore"):
        raw = scoring.raw_scale_table(item.data, SETTINGS, AMENDMENTS)
    alpha = raw[raw[sp.CV_GROUP] == "alpha"]
    assert set(alpha["test_rows"]) == {size}
    assert np.isfinite(alpha["rmse"]).all()


EMPTY_TABLES = [
    "results",
    "agreement",
    "skill",
    "floors",
    "secondary",
    "rating_rows",
    "rating",
    "per_station",
    "n_eff",
    "spacecraft",
    "counts",
]
FOUR = ["01438500", "03378500", "01463500", "01184000"]


def fchl_item() -> ots.ScoringInput:
    item = scoring_item("fchl")
    item.data.rows[sp.CV_GROUP] = "kansas"
    item.meta[sp.CV_GROUP] = "kansas"
    return item


def with_empty(item: ots.ScoringInput, scenario: str) -> ots.ScoringInput:
    if scenario == "approved_only":
        item.meta["approval"] = "provisional"
        return item
    groups = sorted(GROUP_SIZES)
    sites = {site: FOUR[groups.index(site.split("_")[0])] for site in item.meta[sp.SITE].unique()}
    item.meta[sp.SITE] = item.meta[sp.SITE].map(sites)
    item.data.rows[sp.SITE] = item.data.rows[sp.SITE].map(sites)
    item.ratings[sp.SITE] = item.ratings[sp.SITE].map(sites)
    return item


def fchl_parts() -> dict:
    item = fchl_item()
    frame = frame_of(item, "random_forest")
    indexes = ots.scenario_index(item.meta, scen.load_config())
    return {name: frame.loc[index] for name, index in indexes.items()}


def test_direct_fchl_path_equals_the_frozen_path_on_non_empty_scenarios():
    parts = fchl_parts()
    assert all(not part.empty for part in parts.values())
    direct = ots.fchl_by_scenario(parts, SETTINGS, AMENDMENTS)
    frozen = oot.out_of_time_by_scenario(parts, "fchl", SETTINGS, AMENDMENTS)
    assert list(direct) == list(frozen)
    for scenario in frozen:
        assert set(direct[scenario]) == set(frozen[scenario])
        assert "pooled_delta_secondary" not in frozen[scenario]
        for key, value in frozen[scenario].items():
            if isinstance(value, pd.DataFrame):
                pd.testing.assert_frame_equal(direct[scenario][key], value)
            elif isinstance(value, float) and np.isnan(value):
                assert np.isnan(direct[scenario][key]), key
            else:
                assert direct[scenario][key] == value, key
        for key in ("mean_delta", "gain", "interval_lower", "interval_upper", "reported_as"):
            assert direct[scenario][key] == frozen[scenario][key]


def test_frozen_path_is_kept_when_every_scenario_has_rows(monkeypatch):
    parts = fchl_parts()
    called = []
    monkeypatch.setattr(ots, "fchl_by_scenario", lambda *args: called.append(args))
    result = ots.results_by_scenario(parts, "fchl", SETTINGS, AMENDMENTS)
    assert called == []
    assert set(result) == set(parts)


@pytest.mark.parametrize("target", ["turbidity", "fchl"])
@pytest.mark.parametrize("empty", ["approved_only", "without_high_provisional_stations"])
def test_empty_scenario_is_shown_in_every_table(target, empty):
    item = with_empty(fchl_item() if target == "fchl" else scoring_item(target), empty)
    labels = {"turbidity": "clear_gain"} if target == "turbidity" else {}
    result = ots.score_all([item], context(labels))
    for name in EMPTY_TABLES:
        frame = result[name]
        chosen = frame[frame["scenario"] == empty]
        assert len(chosen), name
        assert set(chosen["note"]) == {ots.EMPTY_SCENARIO}, name
        others = frame[frame["scenario"] != empty]
        assert len(others), name
        if "learner" in chosen:
            expected = set(CONFIG["learners"])
            if name == "agreement":
                expected = {"random_forest"}
            if name == "n_eff":
                expected = {"none", *CONFIG["learners"]}
            assert set(chosen["learner"]) == expected, name
    results = result["results"][result["results"]["scenario"] == empty]
    assert results[["mean_delta", "gain", "interval_lower", "interval_upper"]].isna().all().all()
    assert set(results["test_rows"]) == {0}
    agreement = result["agreement"][result["agreement"]["scenario"] == empty]
    assert set(agreement["tag"]) == {"no tag"}
    counts = result["counts"][result["counts"]["scenario"] == empty]
    assert counts["rows"].tolist() == [0]
    lead = result["results"][result["results"]["scenario"] == "all_data_with_provisional_labels"]
    assert lead["mean_delta"].notna().all()


def test_tables_without_an_empty_scenario_have_no_note_column(tables):
    for name in ("results", "counts", "rating_rows", "skill", "secondary", "spacecraft"):
        assert "note" not in tables[name].columns, name


SETTINGS_COLUMNS = {"confidence_level", "min_rows"}
DERIVED_FLAGS = {"flag_below_min_rows": True, "included": False}
ROW_LABELS = {"leads_the_text", "tag_learner"}


def fchl_with_b_and_c_empty() -> ots.ScoringInput:
    return with_empty(with_empty(fchl_item(), "approved_only"), "without_high_provisional_stations")


def test_fchl_with_b_and_c_empty_shows_both_in_every_table():
    result = ots.score_all([fchl_with_b_and_c_empty()], context({}))
    empty = ["approved_only", "without_high_provisional_stations"]
    for name in EMPTY_TABLES:
        frame = result[name]
        for scenario in empty:
            chosen = frame[frame["scenario"] == scenario]
            assert len(chosen), (name, scenario)
            assert set(chosen["note"]) == {ots.EMPTY_SCENARIO}, (name, scenario)
        lead = frame[frame["scenario"] == "all_data_with_provisional_labels"]
        assert len(lead), name
    results = result["results"]
    lead = results[results["scenario"] == "all_data_with_provisional_labels"]
    assert lead[["mean_delta", "gain", "interval_lower", "interval_upper"]].notna().all().all()
    assert (lead["test_rows"] == sum(GROUP_SIZES.values())).all()


def test_empty_fchl_result_copies_no_number_from_scenario_a():
    result = ots.score_all([fchl_with_b_and_c_empty()], context({}))
    results = result["results"]
    for learner in CONFIG["learners"]:
        rows = results[results["learner"] == learner].set_index("scenario")
        lead = rows.loc["all_data_with_provisional_labels"]
        numeric = [
            column
            for column in rows.columns
            if pd.api.types.is_numeric_dtype(rows[column])
            or pd.api.types.is_bool_dtype(rows[column])
        ]
        assert set(numeric) == {
            "mean_delta",
            "gain",
            "interval_lower",
            "interval_upper",
            "blocks",
            "test_rows",
            *SETTINGS_COLUMNS,
            *DERIVED_FLAGS,
            *ROW_LABELS,
        }
        for scenario in ("approved_only", "without_high_provisional_stations"):
            row = rows.loc[scenario]
            for column in numeric:
                value = row[column]
                if column in ROW_LABELS:
                    continue
                if column in SETTINGS_COLUMNS:
                    assert value == lead[column], column
                    continue
                if column in DERIVED_FLAGS:
                    assert bool(value) is DERIVED_FLAGS[column], column
                    assert bool(value) is not bool(lead[column]), column
                    continue
                assert pd.isna(value) or value == 0, (scenario, column, value)
            assert pd.isna(row["group"]) or row["group"] in ("", None)
            assert row["reported_as"] == lead["reported_as"]
            assert row["statistic"] == lead["statistic"]
            assert row["comparison"] == lead["comparison"]
