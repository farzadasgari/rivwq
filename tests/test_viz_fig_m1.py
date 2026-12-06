import pandas as pd
import pytest

from rivwq.viz import colour, fig_m1, frames, maps, settings, style


def station_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "site_no": ["01", "02", "03", "04"],
            "layer": [fig_m1.PRIMARY, fig_m1.PRIMARY, "caveat", "caveat"],
            "cv_group": ["kansas", "ohio", "kansas", "taku"],
            "basin_group": ["1027", "0509", "1026", "1903"],
            "turbidity": [True, False, True, True],
        }
    )


def test_caveat_stations_and_their_basins_are_left_out():
    rows = pd.Series({"01": 120}, name="rows")
    stations = fig_m1.primary_stations({"stations": station_table(), "station_rows": rows})
    assert list(stations["site_no"]) == ["01", "02"]
    assert set(stations["layer"]) == {fig_m1.PRIMARY}
    assert list(stations["turbidity_rows"]) == [120, 0]
    codes = maps.group_codes(stations)
    assert codes == {"kansas": ["1027"], "ohio": ["0509"]}
    assert "taku" not in codes


def test_rows_of_a_caveat_station_stop_the_figure():
    rows = pd.Series({"01": 120, "03": 40}, name="rows")
    with pytest.raises(frames.FrameError, match="differ"):
        fig_m1.primary_stations({"stations": station_table(), "station_rows": rows})


def test_a_primary_turbidity_station_without_rows_stops_the_figure():
    rows = pd.Series({}, name="rows", dtype=int)
    with pytest.raises(frames.FrameError, match="differ"):
        fig_m1.primary_stations({"stations": station_table(), "station_rows": rows})


def test_provisional_rows_draw_one_plain_bar_per_year_with_its_share():
    config = settings.load()
    shares = pd.DataFrame(
        [
            {"target": target, "year": year, "share_provisional": share}
            for target, values in {"turbidity": (0.2, 0.5), "dissolved_oxygen": (0.3, 0.7)}.items()
            for year, share in zip((2025, 2026), values, strict=True)
        ]
    )
    fig = style.new_figure(config, "double", config["m1"]["height_mm"])
    fig_m1.draw_timeline(fig, shares, config)
    ax = fig.axes[0]
    wanted = config["m1"]["timeline"]["share_colour"]
    bars = [patch for patch in ax.patches if colour.rgb_to_hex(patch.get_facecolor()[:3]) == wanted]
    assert len(bars) == 4
    assert all(patch.get_edgecolor()[3] == 0 for patch in bars)
    labels = sorted(item.get_text() for item in ax.texts if item.get_text().endswith("%"))
    assert labels == ["20%", "30%", "50%", "70%"]
    rows = [label.get_text() for label in ax.get_yticklabels()]
    assert rows[-2:] == ["Provisional, turbidity", "Provisional, dissolved oxygen"]


def test_the_legend_defines_the_dashed_sentinel_2a_segment():
    config = settings.load()
    assert (
        "Dashed: Sentinel-2A after Sentinel-2C took over routine acquisitions on {takeover}"
        in (config["m1"]["legend"])
    )
    assert "Sentinel-2A continued observing in a new orbital position." in config["m1"]["legend"]
    assert config["m1"]["timeline"]["s2c_takeover_text"] == "21 January 2025"


def test_the_dashed_sentinel_2a_segment_starts_with_a_gap():
    config = settings.load()
    shares = pd.DataFrame(columns=["target", "year", "share_provisional"])
    fig = style.new_figure(config, "double", config["m1"]["height_mm"])
    fig_m1.draw_timeline(fig, shares, config)
    dashed = [line for line in fig.axes[0].get_lines() if line.get_linestyle() == "--"]
    assert len(dashed) == 1
    offset, (dash, gap) = dashed[0]._unscaled_dash_pattern
    assert offset == dash > 0
    assert gap > 0
    takeover = fig_m1.date(config["m1"]["timeline"]["s2c_takeover"])
    assert dashed[0].get_xdata()[0] == takeover


def test_a_gap_first_pattern_shifts_the_dashes_by_one_dash():
    on, off = style.plt.rcParams["lines.dashed_pattern"]
    assert style.line_pattern("dashed", True) == (on, (on, off))
    assert style.line_pattern("dashed") == "--"
    assert style.line_pattern("solid", True) == "-"
