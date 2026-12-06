import copy
import hashlib

import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text
from shapely.geometry import box

from rivwq.viz import checks, fig_s_overpass, fig_s_roi, fig_s_sample, frames, inputs, settings
from rivwq.viz import figure_inputs as fi

CONFIG = settings.load()
RULES = {
    "turbidity_do": {
        "go_pooled_min_rows": 500,
        "go_groups_floor": 8,
        "go_groups_share_of_core_groups": 0.75,
        "max_group_share": 0.25,
        "no_go_pooled_below_rows": 200,
        "no_go_groups_below": 8,
    },
    "fchl": {"go_pooled_min_rows": 150, "go_min_stations": 3},
}


def digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def input_world(tmp_path, corrupt: str = "", drop: str = ""):
    folder = tmp_path / "data" / "interim" / "figure_inputs"
    (folder / "audit").mkdir(parents=True)
    files = {"audit/one.csv": b"site_no,value\n01,1\n", "audit/two.csv": b"site_no,value\n02,2\n"}
    hashes = {name: digest(content) for name, content in files.items()}
    for name, content in files.items():
        if name != drop:
            (folder / name).write_bytes(content + (b"x" if name == corrupt else b""))
    manifest = "".join(f"{value}  {name}\n" for name, value in hashes.items()).encode()
    (folder / "sha256sums.txt").write_bytes(manifest)
    config = copy.deepcopy(CONFIG)
    config["inputs"] = {
        fi.SOURCE: {
            "dir": "data/interim/figure_inputs",
            "manifest": "sha256sums.txt",
            "manifest_sha256": digest(manifest),
            "files_sha256": hashes,
        }
    }
    return config, inputs.GuardedInputs(config, tmp_path)


def test_figure_inputs_are_parsed_after_the_hash_check(tmp_path):
    _, guard = input_world(tmp_path)
    frame = fi.audit(guard, "one.csv")
    assert list(frame["site_no"]) == ["01"]


def test_figure_inputs_refuse_a_wrong_hash(tmp_path):
    _, guard = input_world(tmp_path, corrupt="audit/two.csv")
    with pytest.raises(inputs.InputHashError, match="two.csv"):
        fi.audit(guard, "two.csv")


def test_figure_inputs_refuse_a_missing_file(tmp_path):
    _, guard = input_world(tmp_path, drop="audit/one.csv")
    with pytest.raises(inputs.MissingInputError):
        fi.audit(guard, "one.csv")


def test_figure_inputs_refuse_a_manifest_that_differs_from_the_config(tmp_path):
    config, _ = input_world(tmp_path)
    config["inputs"][fi.SOURCE]["files_sha256"]["audit/one.csv"] = "0" * 64
    guard = inputs.GuardedInputs(config, tmp_path)
    with pytest.raises(inputs.InputHashError, match="manifest"):
        fi.audit(guard, "two.csv")


def test_the_configured_figure_inputs_have_one_hash_each():
    source = CONFIG["inputs"][fi.SOURCE]
    assert source["manifest"] == "sha256sums.txt"
    assert all(len(value) == 64 for value in source["files_sha256"].values())
    assert sum(name.startswith("roi_geometries/") for name in source["files_sha256"]) == 24


def roi_stations(count: int) -> pd.DataFrame:
    statuses = ["valid", "broken", "leakage"]
    records = []
    for index in range(count):
        half = 200.0 + 40.0 * index
        records.append(
            {
                "site_no": f"0{index:07d}",
                "cv_group": "kansas",
                "river": "Kansas",
                "status": statuses[index % 3],
                "rois": 3 if index % 3 == 0 else 2,
                "reach_km2": 0.5 + index,
                "water": box(-half, -4000.0, half, 4000.0),
            }
        )
    return pd.DataFrame(records)


def test_s1_draws_every_panel_at_one_scale_and_crop_with_one_tag_per_station():
    stations = roi_stations(8)
    spec = fig_s_roi.draw_s1({"stations": stations}, CONFIG)
    maps = [ax for ax in spec.figure.axes if ax.get_aspect() == 1.0]
    assert len(maps) == len(stations)
    half = CONFIG["s1"]["half_width_km"] * 1000
    for ax in maps:
        assert ax.get_xlim() == pytest.approx((-half, half))
        assert ax.get_ylim() == pytest.approx((-half, half))
    widths = {round(ax.get_position().width, 9) for ax in maps}
    heights = {round(ax.get_position().height, 9) for ax in maps}
    assert len(widths) == 1 and len(heights) == 1
    words = CONFIG["s1"]["status_words"]
    tags = [
        " ".join(artist.get_text().split())
        for artist in spec.figure.findobj(Text)
        if artist.get_text().startswith("20 km")
    ]
    assert sorted(tags) == sorted(f"20 km: {words[status]}" for status in stations["status"])


def test_s1_status_follows_the_flag_reasons():
    flags = {
        "extended_invalid": {
            "01": {"reasons": ["broken", "tiny_extended"]},
            "02": {"reasons": ["leakage"]},
        }
    }
    assert fig_s_roi.roi_status("01", flags) == "broken"
    assert fig_s_roi.roi_status("02", flags) == "leakage"
    assert fig_s_roi.roi_status("03", flags) == "valid"


def test_s1_refuses_an_roi_beyond_its_circle():
    inside = {"reach": box(-1000, -1000, 1000, 1000)}
    fig_s_roi.assert_inside_circles("01", inside, CONFIG)
    outside = {"near_gauge": box(-3000, -100, 3000, 100)}
    with pytest.raises(frames.FrameError, match="beyond"):
        fig_s_roi.assert_inside_circles("01", outside, CONFIG)


def funnel_world(loss_shift: int = 0) -> dict:
    funnel = pd.DataFrame(
        [
            {
                "site_no": "01",
                "site_layer": "core",
                "period": "gate",
                "target": "turbidity",
                "scenes_extraction": 100,
                "scenes_valid": 60,
                "scenes_with_reading": 50,
                "scenes_valid_target": 48,
            }
        ]
    )
    reasons = pd.DataFrame(
        [
            ("01", "core", "gate", "all", "scene_mask", "no_water_pixels", 25 + loss_shift),
            ("01", "core", "gate", "all", "scene_mask", "no_valid_pixels", 10),
            ("01", "core", "gate", "all", "scene_mask", "below_minimum_valid_share", 5),
            ("01", "core", "gate", "turbidity", "reading_in_window", "no_reading_in_window", 10),
            ("01", "core", "gate", "turbidity", "qc", "unreliable_qualifier", 2),
        ],
        columns=["site_no", "site_layer", "period", "target", "step", "reason", "scenes"],
    )
    overpass = pd.DataFrame(
        [
            {
                "site_no": "01",
                "site_layer": "core",
                "target": "turbidity",
                "rows_gate": 30,
                "dropped_gate": 18,
            }
        ]
    )
    features = {"turbidity": {"complete_case_rows": {"Full": 27}}}
    return {"funnel": funnel, "reasons": reasons, "overpass": overpass, "features": features}


def test_s2_kept_plus_losses_equal_the_step_before():
    steps = fig_s_sample.funnel_steps(funnel_world(), "turbidity", CONFIG)
    for previous, current in zip(steps, steps[1:], strict=False):
        assert current["kept"] + sum(current["losses"].values()) == previous["kept"]
    assert [item["kept"] for item in steps] == [100, 60, 50, 48, 30, 27]


def test_s2_refuses_losses_that_do_not_add_up():
    with pytest.raises(frames.FrameError, match="differ from the step before"):
        fig_s_sample.funnel_steps(funnel_world(loss_shift=3), "turbidity", CONFIG)


def test_s6_clips_r_to_the_configured_range_and_uses_the_ratio_formula():
    low, high = CONFIG["s6"]["clip"]
    clipped = fi.clipped_correlation([-0.2, 0.5, 0.995], low, high)
    assert clipped == pytest.approx([0.0, 0.5, 0.99])
    assert fi.effective_ratio(clipped) == pytest.approx([1.0, 1 / 3, 0.01 / 1.99])
    frame = pd.DataFrame({"lag1_correlation": [-0.2, 0.5, 0.995]})
    marked = fig_s_overpass.autocorrelation_rows(frame, CONFIG)
    assert list(marked["clipped"]) == [True, False, True]


@pytest.mark.parametrize(
    ("rows", "outcome"), [(199, fi.NOT_MET), (200, fi.WEAK), (499, fi.WEAK), (500, fi.MET)]
)
def test_s8_pooled_rows_map_to_three_outcomes(rows, outcome):
    assert fi.pooled_rows_outcome(rows, RULES["turbidity_do"]) == outcome


def test_s8_group_rules_and_overall_outcome():
    rules = RULES["turbidity_do"]
    assert fi.required_groups(13, rules) == 10
    assert fi.required_groups(11, rules) == 9
    assert fi.groups_outcome(7, 10, rules) == fi.NOT_MET
    assert fi.groups_outcome(9, 10, rules) == fi.WEAK
    assert fi.groups_outcome(10, 10, rules) == fi.MET
    assert fi.largest_share_outcome(0.25, rules) == fi.MET
    assert fi.largest_share_outcome(0.26, rules) == fi.WEAK
    assert fi.fchl_rows_outcome(149, RULES["fchl"]) == fi.NOT_MET
    assert fi.fchl_stations_outcome(3, RULES["fchl"]) == fi.MET
    assert fi.overall_outcome([fi.MET, fi.WEAK, fi.MET]) == fi.WEAK
    assert fi.overall_outcome([fi.MET, fi.WEAK, fi.NOT_MET]) == fi.NOT_MET
    assert fi.overall_outcome([fi.MET, fi.MET]) == fi.MET


def test_s8_verdict_words_map_to_outcomes():
    assert fi.verdict_outcome("GO", CONFIG) == fi.MET
    assert fi.verdict_outcome("GO-WITH-CAVEAT", CONFIG) == fi.WEAK
    assert fi.verdict_outcome("NO-GO", CONFIG) == fi.NOT_MET
    with pytest.raises(frames.FrameError):
        fi.verdict_outcome("MAYBE", CONFIG)


def test_s11_shares_lie_between_zero_and_one():
    frame = pd.DataFrame(
        {
            "site_no": ["01", "01", "02"],
            "decile": [1, 2, 1],
            "scenes": [10, 8, 5],
            "scenes_valid": [3, 8, 0],
            "scenes_zero_valid_pixels": [7, 0, 5],
        }
    )
    shares = fig_s_sample.decile_shares(frame, CONFIG)
    assert len(shares) == 2 * len(frame)
    assert np.all((shares["share"] >= 0) & (shares["share"] <= 1))


def test_a_share_outside_zero_to_one_is_refused():
    with pytest.raises(frames.FrameError):
        fi.share(11, 10)
    with pytest.raises(frames.FrameError):
        fi.share(1, 0)


@pytest.mark.parametrize(
    ("form", "definition"),
    [
        ("ROI", "regions of interest (ROI)"),
        ("DN", "digital numbers (DN)"),
        ("UTC", "Coordinated Universal Time (UTC)"),
    ],
)
def test_the_registry_holds_roi_dn_and_utc_and_needs_their_definition(form, definition):
    assert form in CONFIG["abbreviations"]["short_forms"]
    found = checks.abbreviation_problems("s1", [f"{form} label"], "A legend.", CONFIG)
    assert f"{form} is not defined in the legend" in found
    legend = f"A legend with {definition} defined."
    assert checks.abbreviation_problems("s1", [f"{form} label"], legend, CONFIG) == []


def window_world(stations: int = 22) -> dict:
    targets = fi.targets(CONFIG)
    summary = pd.DataFrame(
        [
            {"level": level, "target": target, "rows_gate": 1000 + 10 * index}
            for index, level in enumerate(CONFIG["s4"]["variants"])
            for target in targets
        ]
    )
    records = []
    for target in targets:
        for level in list(CONFIG["s4"]["variants"])[1:]:
            for station in range(stations):
                value = 0.0 if station % 3 == 0 else 0.01 * station
                records.append(
                    {
                        "site_no": f"{station:08d}",
                        "target": target,
                        "window": level,
                        "median_abs_difference": value,
                    }
                )
    return {"summary": summary, "differences": pd.DataFrame(records)}


def data_radius(ax, line) -> float:
    pixels = line.get_markersize() / 2 * ax.figure.dpi / 72
    low, high = sorted(ax.get_ylim())
    return pixels * (high - low) / ax.get_window_extent().height


def test_s4_spread_markers_and_median_bars_stay_inside_their_row_band():
    spec = fig_s_sample.draw_s4(window_world(), CONFIG)
    band = CONFIG["s4"]["row_band"]
    checked = 0
    for ax in spec.figure.axes:
        centres = np.asarray(ax.get_yticks(), dtype=float)
        for line in ax.get_lines():
            if line.get_gid() not in (fig_s_sample.SPREAD_GID, fig_s_sample.MEDIAN_GID):
                continue
            ys = np.asarray(line.get_ydata(), dtype=float)
            row = centres[np.argmin(np.abs(centres - ys.mean()))]
            radius = data_radius(ax, line) if line.get_gid() == fig_s_sample.SPREAD_GID else 0.0
            assert ys.min() - radius >= row - band
            assert ys.max() + radius <= row + band
            checked += 1
    assert checked == 2 * 3 * (len(CONFIG["s4"]["variants"]) - 1)


def test_a_fractional_level_before_interval_is_refused():
    title = "A title."
    with pytest.raises(checks.BuildCheckError, match="fraction"):
        checks.check_legend(title, f"{title} A 0.95% interval of the ratio.", [], CONFIG)


@pytest.mark.parametrize("value", ["0.34%", "9.5%", "0.14% to 0.61%"])
def test_small_percentages_are_accepted_in_a_legend(value):
    title = "A title."
    checks.check_legend(title, f"{title} The objective improved by {value} at most.", [], CONFIG)
