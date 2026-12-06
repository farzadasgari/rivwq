import copy

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D

from rivwq.viz import fig_m6, frames, inputs, output, settings, style, text


def counts(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["site_no", "target", "test_rows"])


def groups(mapping) -> pd.Series:
    return pd.Series(mapping, name="cv_group")


def test_selection_takes_the_top_station_then_new_river_groups():
    table = counts(
        [
            ("00000001", "turbidity", 100),
            ("00000002", "turbidity", 99),
            ("00000003", "turbidity", 99),
            ("00000004", "turbidity", 50),
            ("00000005", "turbidity", 98),
        ]
    )
    owners = groups(
        {"00000001": "g1", "00000002": "g1", "00000003": "g2", "00000004": "g3", "00000005": "g2"}
    )
    chosen = fig_m6.select_stations(table, owners, "turbidity", 3)
    assert list(chosen["site_no"]) == ["00000001", "00000003", "00000004"]
    assert list(chosen["cv_group"]) == ["g1", "g2", "g3"]
    assert list(chosen["rank"]) == [1, 2, 3]


def test_ties_go_to_the_lower_station_number():
    table = counts([("00000009", "turbidity", 50), ("00000008", "turbidity", 50)])
    owners = groups({"00000009": "g1", "00000008": "g2"})
    chosen = fig_m6.select_stations(table, owners, "turbidity", 2)
    assert list(chosen["site_no"]) == ["00000008", "00000009"]


def test_other_targets_and_stations_outside_the_primary_layer_are_ignored():
    table = counts(
        [
            ("00000001", "dissolved_oxygen", 500),
            ("00000002", "turbidity", 400),
            ("00000003", "turbidity", 30),
            ("00000004", "turbidity", 20),
            ("00000005", "turbidity", 10),
        ]
    )
    owners = groups({"00000001": "g9", "00000003": "g1", "00000004": "g2", "00000005": "g3"})
    chosen = fig_m6.select_stations(table, owners, "turbidity", 3)
    assert list(chosen["site_no"]) == ["00000003", "00000004", "00000005"]


def test_too_few_river_groups_stop_the_selection():
    table = counts([("00000001", "turbidity", 5), ("00000002", "turbidity", 4)])
    owners = groups({"00000001": "g1", "00000002": "g1"})
    with pytest.raises(frames.FrameError, match="fewer than 2"):
        fig_m6.select_stations(table, owners, "turbidity", 2)


def count_world(tmp_path, frame: pd.DataFrame):
    config = copy.deepcopy(settings.load())
    folder = tmp_path / "oot"
    folder.mkdir()
    path = folder / config["m6"]["count_file"]
    frame.to_csv(path, index=False)
    config["inputs"]["oot_scoring"] = {
        "dir": "oot",
        "files_sha256": {path.name: inputs.sha256_bytes(path.read_bytes())},
    }
    return config, inputs.GuardedInputs(config, tmp_path)


def test_counts_read_only_the_count_columns_of_the_main_scenario(tmp_path):
    main = fig_m6.main_scenario(settings.load())
    frame = pd.DataFrame(
        {
            "site_no": ["01234567", "01234567", "01234567", "07654321"],
            "test_rows": [12, 12, 30, 8],
            "delta": [0.5, 0.4, 0.3, 0.2],
            "learner": ["random_forest", "hist_gradient_boosting", "random_forest", "x"],
            "target": ["turbidity"] * 4,
            "scenario": [main, main, "approved_only", main],
        }
    )
    config, guard = count_world(tmp_path, frame)
    found = fig_m6.station_counts(guard, config)
    assert list(found.columns) == ["site_no", "test_rows", "target"]
    assert list(found["site_no"]) == ["01234567", "07654321"]
    assert list(found["test_rows"]) == [12, 8]


def test_a_station_with_two_counts_is_refused(tmp_path):
    main = fig_m6.main_scenario(settings.load())
    frame = pd.DataFrame(
        {
            "site_no": ["01234567", "01234567"],
            "test_rows": [12, 13],
            "target": ["turbidity", "turbidity"],
            "scenario": [main, main],
        }
    )
    config, guard = count_world(tmp_path, frame)
    with pytest.raises(frames.FrameError, match="more than one"):
        fig_m6.station_counts(guard, config)


def synthetic_data(config: dict) -> dict:
    selection, rows = [], {}
    names = {
        "turbidity": ["broad", "kansas", "taku"],
        "dissolved_oxygen": ["broad", "ohio", "taku"],
    }
    dates = pd.date_range("2025-01-05", "2026-09-20", freq="12D")
    dates = dates[(dates < "2025-06-01") | (dates > "2025-07-20")]
    for target in config["targets"]["order"]:
        parts = []
        for rank, group in enumerate(names[target], start=1):
            site = f"0{rank}{len(target):06d}"
            selection.append(
                {
                    "target": target,
                    "rank": rank,
                    "site_no": site,
                    "cv_group": group,
                    "test_rows": len(dates),
                }
            )
            wave = np.sin(np.arange(len(dates)) / 5)
            base = 1.2 + 0.5 * wave if target == "turbidity" else 9 + 2 * wave
            parts.append(
                pd.DataFrame(
                    {
                        "site_no": site,
                        "date": dates,
                        "approval": np.where(dates > "2026-04-01", "provisional", "approved"),
                        "observed": base,
                        "Full": base * 1.02,
                        "R": base * 0.95,
                        "spacecraft": np.where(np.arange(len(dates)) % 3 == 0, "S2C", "S2A"),
                    }
                )
            )
        rows[target] = pd.concat(parts, ignore_index=True)
    return {
        "selection": pd.DataFrame(selection),
        "rows": rows,
        "last_date": dates[-1],
        "seeds": 5,
        "wording": "synthetic",
    }


def test_storyboard_draws_six_panels_and_keeps_every_value(tmp_path):
    config = settings.load()
    data = synthetic_data(config)
    spec = fig_m6.draw(data, config)
    assert spec.status == text.figure_status("m6", config)
    assert config["status_texts"]["supplement_oot_descriptive"] in spec.legend
    assert "the mean of the 5 learner seeds" in spec.legend
    plotted = spec.source.sort_values(["panel", "site_no", "date"]).reset_index(drop=True)
    expected = pd.concat(
        [data["rows"][target].assign(panel=target) for target in config["targets"]["order"]]
    ).sort_values(["panel", "site_no", "date"])
    assert "rating" not in spec.legend.lower()
    for column in ("observed", "Full", "R"):
        assert np.allclose(
            plotted[column].to_numpy(dtype=float),
            expected[column].to_numpy(dtype=float),
            equal_nan=True,
        )
    letters = [item.get_text() for item in spec.figure.texts if item.get_fontweight() == "bold"]
    assert sorted(letters) == list("abcdef")
    target = tmp_path / "out"
    target.mkdir()
    output.write_figure(spec, target, config)


def dated(days: list[int]) -> pd.DataFrame:
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(days, unit="D")
    return pd.DataFrame({"date": dates, "Full": range(len(days)), "R": range(len(days))})


def test_lines_break_only_at_gaps_longer_than_thirty_days():
    found = fig_m6.segments(dated([0, 10, 40, 71, 80, 200]), 30)
    assert [list(part["Full"]) for part in found] == [[0, 1, 2], [3, 4], [5]]


def test_a_gap_of_exactly_thirty_days_keeps_the_line():
    assert len(fig_m6.segments(dated([0, 30, 60]), 30)) == 1


def test_storyboard_lines_break_at_the_gap_and_no_rating_is_drawn(tmp_path):
    config = settings.load()
    data = synthetic_data(config)
    spec = fig_m6.draw(data, config)
    full_colour = config["m6"]["lines"]["Full"]["colour"]
    for ax in spec.figure.axes:
        full = [
            line
            for line in ax.get_lines()
            if line.get_color() == full_colour and line.get_linestyle() == "-"
        ]
        assert len(full) == 2
        assert all(line.get_linestyle() != "--" for line in ax.get_lines())
    assert config["m6"]["max_gap_days"] == 30
    assert spec.name == "s22_out_of_time_storyboard"


def test_the_key_names_approved_filled_and_provisional_open_dots():
    config = settings.load()
    fig = style.new_figure(config, "double", config["m6"]["height_mm"])
    fig_m6.draw_key(fig, config)
    labels = [item.get_text() for item in fig.texts]
    assert labels[:2] == ["Approved", "Provisional"]
    assert "Observed" not in labels
    dots = [line for line in fig.findobj(Line2D) if line.get_marker() == "o"]
    ink = config["palette"]["ink"]
    assert to_hex(dots[0].get_markerfacecolor()) == ink
    assert to_hex(dots[1].get_markerfacecolor()) == config["palette"]["surface"]
    assert all(to_hex(dot.get_markeredgecolor()) == ink for dot in dots[:2])
