import math

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from rivwq.viz import fig_s_ext, fig_s_oot, fig_s_sens, output, panels, settings, style, text
from tests import support_viz as sv

CONFIG = settings.load()
LEARNERS = CONFIG["learners"]["order"]
TARGETS = CONFIG["supplement"]["targets"]
MAIN = CONFIG["supplement"]["main_code"]
CODES = [MAIN, "b_approved_only", "c_without_four_sites"]


def written(spec, tmp_path):
    target = tmp_path / "out"
    target.mkdir()
    output.write_figure(spec, target, CONFIG)
    assert spec.status == text.figure_status(spec.name.split("_")[0], CONFIG)
    for line in spec.status:
        assert line in spec.legend


def spacecraft_frame() -> pd.DataFrame:
    rows = []
    for code in CODES:
        for target_index, target in enumerate(TARGETS):
            for craft_index, craft in enumerate(CONFIG["s13"]["spacecraft_names"]):
                for learner_index, learner in enumerate(LEARNERS):
                    empty = craft_index == 2 and target_index == 2
                    rows.append(
                        {
                            "code_name": code,
                            "target": target,
                            "spacecraft": craft,
                            "learner": learner,
                            "rows": 0 if empty else 50 + 10 * craft_index,
                            "pooled_delta": np.nan
                            if empty
                            else -0.3 - 0.2 * craft_index - 0.05 * learner_index,
                        }
                    )
    return pd.DataFrame(rows)


def test_s13_plots_the_main_scenario_and_skips_empty_spacecraft(tmp_path):
    frame = spacecraft_frame()
    spec = fig_s_oot.draw_s13(fig_s_oot.main_rows(frame, CONFIG), CONFIG)
    plotted = spec.source.dropna(subset=["pooled_delta"])
    main = frame[(frame["code_name"] == MAIN)].dropna(subset=["pooled_delta"])
    assert len(plotted) == len(main)
    assert np.allclose(sorted(plotted["pooled_delta"]), sorted(main["pooled_delta"]))
    assert spec.figure.axes[0].get_xlabel() == CONFIG["s13"]["axis"]
    drawn = sorted(
        float(line.get_xdata()[0])
        for line in spec.figure.axes[0].get_lines()
        if line.get_marker() == "o"
    )
    assert np.allclose(drawn, sorted(main["pooled_delta"]))
    assert CONFIG["s13"]["no_rows"] in [item.get_text() for item in spec.figure.axes[0].texts]
    written(spec, tmp_path)


def per_station_frame() -> pd.DataFrame:
    rows = []
    for code_index, code in enumerate(CODES):
        for target_index, target in enumerate(TARGETS):
            for site_index in range(3 if target == "fchl" else 5):
                for learner in LEARNERS:
                    rows.append(
                        {
                            "site_no": f"0{target_index}{site_index:06d}",
                            "target": target,
                            "code_name": code,
                            "learner": learner,
                            "test_rows": 40 + site_index,
                            "delta": -1.0 + 0.3 * site_index - 0.1 * code_index,
                        }
                    )
    return pd.DataFrame(rows)


def test_s14_draws_every_station_of_every_scenario(tmp_path):
    frame = per_station_frame()
    spec = fig_s_oot.draw_s14(frame, CONFIG)
    assert len(spec.source) == len(frame)
    assert np.allclose(spec.source["ratio"], np.exp(spec.source["delta"]))
    assert "00000000 (40)" in [
        label.get_text() for ax in spec.figure.axes for label in ax.get_yticklabels()
    ]
    written(spec, tmp_path)


def rating_frame() -> pd.DataFrame:
    rows = []
    for target_index, target in enumerate(TARGETS):
        for index, comparison in enumerate(CONFIG["s15"]["comparisons"]):
            for learner in LEARNERS:
                delta = -0.5 + 0.4 * index - 0.1 * target_index
                rows.append(
                    {
                        "code_name": MAIN,
                        "target": target,
                        "comparison": comparison,
                        "learner": learner,
                        "mean_delta": delta,
                        "interval_lower": delta - 0.2,
                        "interval_upper": delta + 0.2,
                        "confidence_level": 0.95,
                    }
                )
    return pd.DataFrame(rows)


def test_s15_forest_values_equal_the_file(tmp_path):
    frame = rating_frame()
    spec = fig_s_oot.draw_s15(frame, CONFIG)
    summary = spec.source[spec.source["row_kind"] == "summary"]
    assert sorted(summary["delta"]) == sorted(frame["mean_delta"])
    assert "95% two-level month-block interval" in spec.legend
    written(spec, tmp_path)


def event_tables(undefined: bool) -> dict:
    events, scores = [], []
    groups = {50: ["kansas", "ohio", "taku"], 200: ["kansas"]}
    for row_set in ("scenario_rows", "rows_with_rating"):
        for threshold, chosen in groups.items():
            for group in ["broad", *chosen]:
                events.append(
                    {
                        "row_set": row_set,
                        "target": "turbidity",
                        "threshold": threshold,
                        "cv_group": group,
                        "evaluable": group != "broad",
                    }
                )
            for index, group in enumerate(chosen):
                models = [("Full", learner) for learner in LEARNERS]
                models += [("R", learner) for learner in LEARNERS]
                if row_set == "rows_with_rating":
                    models.append(("rating_A", "none"))
                for model, learner in models:
                    missing = undefined and model == "R" and threshold == 200
                    scores.append(
                        {
                            "row_set": row_set,
                            "target": "turbidity",
                            "threshold": threshold,
                            "model": model,
                            "learner": learner,
                            "cv_group": group,
                            "hit_rate": 0.2 + 0.2 * index + 0.3 * (model == "Full"),
                            "false_alarm_ratio": np.nan if missing else 0.1 + 0.1 * index,
                        }
                    )
    return {"events": pd.DataFrame(events), "scores": pd.DataFrame(scores)}


@pytest.mark.parametrize("undefined", [False, True])
def test_s19_uses_scenario_rows_for_models_and_rating_rows_for_rating_a(tmp_path, undefined):
    spec = fig_s_oot.draw_s19(event_tables(undefined), CONFIG)
    sets = spec.source.groupby("model")["row_set"].agg(set).to_dict()
    assert sets == {
        "Full": {"scenario_rows"},
        "R": {"scenario_rows"},
        "rating_A": {"rows_with_rating"},
    }
    labels = [label.get_text() for label in spec.figure.axes[1].get_xticklabels()]
    assert (CONFIG["s19"]["undefined_label"] in labels) == undefined
    note = "n.d. (not defined): no seed predicted" if undefined else CONFIG["s19"]["undefined_none"]
    assert note in spec.legend
    assert "broad" not in set(spec.source["cv_group"])
    written(spec, tmp_path)


def test_s21_draws_group_points_and_one_pooled_arrow_per_panel(tmp_path):
    tables = sv.e4_tables()
    data = {"coverage": tables["ext_e4_coverage.csv"], "e4_summary": tables["ext_e4_summary.csv"]}
    spec = fig_s_oot.draw_s21(data, CONFIG)
    arrows = {
        patch.get_gid(): patch._posA_posB
        for ax in spec.figure.axes
        for patch in ax.patches
        if isinstance(patch, FancyArrowPatch)
    }
    assert sorted(arrows) == [f"arrow:{letter}:pooled" for letter in "abcd"]
    coverage = data["coverage"]
    summary = data["e4_summary"]
    pairs = [(target, learner) for target in CONFIG["targets"]["order"] for learner in LEARNERS]
    for letter, ax, (target, learner) in zip("abcd", spec.figure.axes, pairs, strict=True):
        chosen = coverage[
            (coverage["target"] == target)
            & (coverage["learner"] == learner)
            & (coverage["level"] == CONFIG["m9"]["level_b"])
        ]
        points = {
            point
            for line in ax.get_lines()
            for point in zip(line.get_xdata(), line.get_ydata(), strict=True)
        }
        assert set(zip(chosen["mean_width"], chosen["coverage"], strict=True)) <= points
        pooled = summary[
            (summary["target"] == target)
            & (summary["learner"] == learner)
            & (summary["level"] == CONFIG["m9"]["level_b"])
        ].set_index("feature_set")
        start, end = arrows[f"arrow:{letter}:pooled"]
        assert start == (pooled.loc["R", "pooled_mean_width"], pooled.loc["R", "pooled_coverage"])
        assert end == (
            pooled.loc["Full", "pooled_mean_width"],
            pooled.loc["Full", "pooled_coverage"],
        )
    written(spec, tmp_path)


def distance_data() -> dict:
    points, spearman = [], []
    groups = {
        "turbidity": ["broad", "kansas", "klamath", "taku"],
        "dissolved_oxygen": ["kansas", "ohio", "taku"],
    }
    for target, chosen in groups.items():
        for index, group in enumerate(chosen):
            for learner_index, learner in enumerate(LEARNERS):
                points.append(
                    {
                        "target": target,
                        "learner": learner,
                        "cv_group": group,
                        "distance_km": 80 * 3**index,
                        "delta_full_vs_r": -1.2 + 0.4 * index + 0.05 * learner_index,
                        "skill_r_vs_s": 0.1 * index - 0.05 * learner_index,
                    }
                )
        for statistic in ("delta_full_vs_r", "skill_r_vs_s"):
            for learner_index, learner in enumerate(LEARNERS):
                for excluded, n in ((np.nan, len(chosen)), ("taku", len(chosen) - 1)):
                    spearman.append(
                        {
                            "target": target,
                            "learner": learner,
                            "statistic": statistic,
                            "excluded_groups": excluded,
                            "n": n,
                            "spearman": -0.125 + 0.5 * learner_index,
                        }
                    )
    return {"points": pd.DataFrame(points), "spearman": pd.DataFrame(spearman)}


def test_s12_prints_spearman_values_from_the_file_with_two_decimals(tmp_path):
    spec = fig_s_ext.draw_s12(distance_data(), CONFIG)
    assert "turbidity −0.12 (random forest) and 0.38 (gradient boosting), 4 groups" in spec.legend
    assert "without Taku −0.12 and 0.38, 3 groups" in spec.legend
    assert "p value" not in spec.legend.replace("without p values", "")
    written(spec, tmp_path)


def classic_tables() -> dict:
    found = {}
    for scheme in CONFIG["s18"]["schemes"]:
        rows = []
        for index, group in enumerate(sv.GROUPS["turbidity"]):
            for form_index, form in enumerate(CONFIG["m8"]["forms"]):
                for model_index, model in enumerate(CONFIG["s18"]["models"]):
                    for learner in LEARNERS:
                        rows.append(
                            {
                                "cv_group": group,
                                "model": model,
                                "reference": form,
                                "learner": learner,
                                "delta": -1.5 + 0.6 * model_index + 0.1 * index - 0.05 * form_index,
                            }
                        )
        found[scheme] = pd.DataFrame(rows)
    return found


def test_s18_draws_every_group_form_model_and_learner(tmp_path):
    tables = classic_tables()
    spec = fig_s_ext.draw_s18(tables, CONFIG)
    assert len(spec.source) == sum(len(frame) for frame in tables.values())
    assert set(spec.source["scheme"]) == set(CONFIG["s18"]["schemes"])
    written(spec, tmp_path)


def test_s18_draws_o_as_purple_diamonds_filled_for_random_forest_and_open_otherwise():
    spec = fig_s_ext.draw_s18(classic_tables(), CONFIG)
    purple = style.set_spec(CONFIG, "O")["colour"]
    diamonds = [
        line for ax in spec.figure.axes for line in ax.get_lines() if line.get_marker() == "D"
    ]
    faces = {to_hex(line.get_markerfacecolor()) for line in diamonds}
    assert faces == {purple, CONFIG["palette"]["surface"]}
    assert all(to_hex(line.get_markeredgecolor()) == purple for line in diamonds)
    open_ones = [line for line in diamonds if to_hex(line.get_markerfacecolor()) != purple]
    assert all(line.get_markeredgewidth() == CONFIG["markers_pt"]["edge"] for line in open_ones)
    plus = [
        line
        for ax in spec.figure.axes
        for line in ax.get_lines()
        if line.get_marker() == style.set_spec(CONFIG, "O")["marker"]
    ]
    assert plus == []
    key = [
        line
        for line in spec.figure.findobj(Line2D)
        if line.axes is None and line.get_marker() == "D"
    ]
    assert len(key) == 1


def test_s20_draws_both_methods_and_levels(tmp_path):
    coverage = sv.e4_tables()["ext_e4_coverage.csv"]
    unbinned = coverage.assign(method="unbinned", coverage=coverage["coverage"] - 0.05)
    frame = pd.concat([coverage, unbinned], ignore_index=True)
    spec = fig_s_ext.draw_s20(frame, CONFIG)
    assert len(spec.source) == len(frame)
    assert set(zip(spec.source["method"], spec.source["level"], strict=True)) == {
        tuple(item) for item in CONFIG["s20"]["columns"]
    }
    written(spec, tmp_path)


def fchl_data() -> dict:
    results, stations, skill = [], [], []
    for scheme_index, scheme in enumerate(CONFIG["s16"]["schemes"]):
        for learner in LEARNERS:
            pooled = -0.6 - 0.2 * scheme_index
            results.append(
                {
                    "scheme": scheme,
                    "learner": learner,
                    "mean_delta": pooled,
                    "interval_lower": pooled - 0.2,
                    "interval_upper": pooled + 0.2,
                    "confidence_level": 0.95,
                }
            )
            for index in range(4):
                stations.append(
                    {
                        "site_no": f"0688{index:04d}",
                        "scheme": scheme,
                        "learner": learner,
                        "delta": pooled + 0.15 * (index - 1.5),
                    }
                )
            for model_index, model in enumerate(CONFIG["s16"]["skill_models"]):
                skill.append(
                    {
                        "scheme": scheme,
                        "learner": learner,
                        "model": model,
                        "reference": "R",
                        "macro_skill": -0.8 + 0.2 * model_index,
                    }
                )
    return {
        "results": pd.DataFrame(results),
        "stations": pd.DataFrame(stations),
        "skill": pd.DataFrame(skill),
    }


def test_s16_pooled_and_station_values_equal_the_files(tmp_path):
    data = fchl_data()
    spec = fig_s_sens.draw_s16(data, CONFIG)
    pooled = spec.source[(spec.source["panel"] == "a") & (spec.source["site_no"] == "pooled")]
    assert sorted(pooled["delta"]) == sorted(data["results"]["mean_delta"])
    assert "the 4 stations" in spec.legend
    written(spec, tmp_path)


def ladder_data() -> dict:
    skill, inflation = [], []
    for target in CONFIG["targets"]["order"]:
        for learner in LEARNERS:
            for index, design in enumerate(CONFIG["s17"]["designs"]):
                seeds = range(5) if design == "random_5_fold" else [np.nan]
                for seed in seeds:
                    for model, reference in (("Full", "R"), ("R", "S")):
                        skill.append(
                            {
                                "target": target,
                                "learner": learner,
                                "scheme": design,
                                "split_seed": seed,
                                "role": "main",
                                "model": model,
                                "reference": reference,
                                "macro_skill": 0.05 * index
                                + 0.01 * (0 if np.isnan(seed) else seed),
                                "gain": 0.5 + 0.02 * index,
                            }
                        )
            for decomposition in ("random_5_fold", "leave_year_out"):
                for component in ("tuning", "split", "total"):
                    summary = (
                        "mean"
                        if decomposition == "random_5_fold" and component != "tuning"
                        else "single_split"
                    )
                    value = {"tuning": -0.01, "split": 0.03, "total": 0.02}[component]
                    inflation.append(
                        {
                            "target": target,
                            "learner": learner,
                            "statistic": "gain_inflation",
                            "model": "Full",
                            "reference": "R",
                            "role": "main",
                            "decomposition": decomposition,
                            "component": component,
                            "split_seed_summary": summary,
                            "value": value,
                            "interval_lower": value - 0.02,
                            "interval_upper": value + 0.02,
                        }
                    )
    return {"skill": pd.DataFrame(skill), "inflation": pd.DataFrame(inflation)}


def test_s17_draws_designs_seeds_and_the_decomposition(tmp_path):
    data = ladder_data()
    spec = fig_s_sens.draw_s17(data, CONFIG)
    seeds = spec.source[(spec.source["panel"] == "a") & spec.source["split_seed"].notna()]
    assert len(seeds) == 5 * len(LEARNERS) * len(CONFIG["targets"]["order"])
    components = spec.source[spec.source["panel"] == "c"]
    assert len(components) == len(CONFIG["s17"]["components"]) * len(LEARNERS) * 2
    written(spec, tmp_path)


def test_s17_refuses_tuning_parts_that_differ_between_decompositions():
    data = ladder_data()
    inflation = data["inflation"]
    changed = (inflation["component"] == "tuning") & (
        inflation["decomposition"] == "leave_year_out"
    )
    data["inflation"] = inflation.assign(value=np.where(changed, 0.5, inflation["value"]))
    with pytest.raises(Exception, match="tuning part differs"):
        fig_s_sens.draw_s17(data, CONFIG)


def test_padded_ratio_limits_hold_every_ratio_with_room_for_markers():
    low, high = fig_s_oot.padded_ratio_limits([math.log(0.5), math.log(2.0)], 1.7)
    assert low == pytest.approx(0.5 / 1.7) and high == pytest.approx(2.0 * 1.7)


def test_a_random_forest_marker_overlapping_another_group_is_raised():
    fig = style.new_figure(CONFIG, "single", 60)
    ax = style.axes_mm(fig, 18, 14, 50, 36)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    tag = {"linestyle": "none", "marker": "o", "markersize": 5, "zorder": 3}
    (alone,) = ax.plot(0.1, 0.1, label="group:a", gid="label_target", **tag)
    (covered,) = ax.plot(0.5, 0.5, label="group:b", gid="label_target", **tag)
    (other,) = ax.plot(0.501, 0.5, label="group:c", **tag)
    fig.canvas.draw()
    panels.raise_overlapped_targets(ax, 4)
    assert covered.get_zorder() == 4
    assert alone.get_zorder() == 3
    assert other.get_zorder() == 3


def test_s12_keeps_its_distance_ticks_and_states_the_leader_sentence():
    spec = fig_s_ext.draw_s12(distance_data(), CONFIG)
    assert (
        "Each name is joined by a line to the group's random-forest marker; the open marker "
        "at the same distance belongs to the same group."
    ) in spec.legend
    for ax in spec.figure.axes[:4]:
        assert ax.get_xlim()[0] == CONFIG["s12"]["x_min_km"]
