from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.viz import fig_m1, fig_s_oot, frames, output, panels, rows, settings, style, text
from rivwq.viz import figure_inputs as fi
from rivwq.viz.fig_s_sample import header


def site_text(value) -> str:
    return str(value).zfill(8)


def s9_data(guard, config: dict) -> dict:
    per_station = guard.csv("oot_scoring", "per_station.csv")
    per_station["site_no"] = per_station["site_no"].map(site_text)
    return {
        "stations": fi.stations(guard, config),
        "readings": fi.audit(guard, "06_full_provisional_2025_readings.csv"),
        "by_year": fi.audit(guard, "06_provisional_by_year.csv"),
        "per_station": per_station,
        "counts": guard.csv("oot_scoring", "counts.csv"),
    }


def reading_shares(readings: pd.DataFrame, config: dict) -> pd.DataFrame:
    spec = config["s9"]
    part = readings[(readings["year"] == spec["year"]) & readings["target"].isin(spec["targets"])]
    records = []
    for row in part.itertuples():
        value = fi.share(row.readings_provisional, row.readings_kept)
        if not np.isclose(value, row.provisional_share_readings):
            raise frames.FrameError(f"S9: the share of {row.site_no} differs from its file value")
        records.append({"site_no": row.site_no, "target": row.target, "share": value})
    return pd.DataFrame(records)


def pooled_reading_shares(by_year: pd.DataFrame, config: dict) -> pd.DataFrame:
    spec = config["s9"]
    records = []
    for target, code in spec["parameter_codes"].items():
        for year in spec["pooled_years"]:
            row = frames.one_row(by_year, parameter_code=code, year=year)
            records.append(
                {
                    "target": target,
                    "year": year,
                    "share": fi.share(row["provisional_rows"], row["rows"]),
                }
            )
    return pd.DataFrame(records)


def test_row_shares(per_station: pd.DataFrame, counts: pd.DataFrame, config: dict) -> pd.DataFrame:
    spec = config["s9"]
    records = []
    for target in spec["targets"]:
        chosen = frames.select(per_station, target=target, learner=spec["learner"])
        everything = frames.select(chosen, code_name=spec["scenario_all"]).set_index("site_no")
        approved = frames.select(chosen, code_name=spec["scenario_approved"]).set_index("site_no")
        extra = sorted(set(approved.index) - set(everything.index))
        if extra:
            raise frames.FrameError(f"S9: approved rows at stations without test rows: {extra}")
        total = frames.one_row(counts, target=target, code_name=spec["scenario_all"])
        kept = frames.one_row(counts, target=target, code_name=spec["scenario_approved"])
        if int(everything["test_rows"].sum()) != int(total["rows"]):
            raise frames.FrameError(f"S9: station test rows of {target} do not add up to the count")
        if int(approved["test_rows"].sum()) != int(kept["rows"]):
            raise frames.FrameError(f"S9: approved rows of {target} do not add up to the count")
        for site, row in everything.iterrows():
            rows_approved = int(approved["test_rows"].get(site, 0))
            records.append(
                {
                    "site_no": site,
                    "target": target,
                    "rows_all": int(row["test_rows"]),
                    "rows_approved": rows_approved,
                    "share": 1 - fi.share(rows_approved, row["test_rows"]),
                }
            )
    return pd.DataFrame(records)


def s9_rows(stations: pd.DataFrame, config: dict) -> fi.StationRows:
    spec = config["s9"]
    extra = [(f"pooled {year}", str(year)) for year in spec["pooled_years"]]
    return fi.station_rows(stations, config, extra=extra, extra_label=spec["pooled_group"])


def draw_s9(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s9"]
    box = spec["layout"]
    stations = data["stations"][data["stations"][spec["targets"]].any(axis=1)]
    station_list = s9_rows(stations, config)
    layout = station_list.layout
    height = box["top_mm"] + layout.total * box["row_mm"] + box["bottom_mm"]
    fig = fi.figure_for(config, "s9", height)
    offsets = dict(
        zip(spec["targets"], rows.offsets(len(spec["targets"]), spec["spread"]), strict=True)
    )
    readings = reading_shares(data["readings"], config)
    pooled_readings = pooled_reading_shares(data["by_year"], config)
    tests = test_row_shares(data["per_station"], data["counts"], config)
    pooled_tests = fig_m1.provisional_shares(data["counts"], config)
    panels_data = {
        "a": (readings, pooled_readings.rename(columns={"share": "value"})),
        "b": (tests, pooled_tests.rename(columns={"share_provisional": "value"})),
    }
    records = []
    for index, (letter, (station_shares, pooled)) in enumerate(panels_data.items()):
        ax = style.axes_top_mm(
            fig,
            box["lefts_mm"][index],
            box["top_mm"],
            box["width_mm"],
            layout.total * box["row_mm"],
        )
        rows.apply_rows(ax, layout, box["header_x_mm"] if index == 0 else None)
        if index == 0:
            fi.group_labels(ax, station_list, box["header_x_mm"], config)
        fi.group_separators(ax, station_list, config)
        for row in station_shares.itertuples():
            y = fi.station_position(station_list, row.site_no) + offsets[row.target]
            ax.plot(row.share, y, zorder=3, **fi.target_marker(config, row.target, "group_point_b"))
            records.append(
                {
                    "panel": letter,
                    "site_no": row.site_no,
                    "target": row.target,
                    "share_provisional": row.share,
                }
            )
        for row in pooled.itertuples():
            y = fi.station_position(station_list, f"pooled {row.year}") + offsets[row.target]
            ax.plot(row.value, y, zorder=3, **fi.target_marker(config, row.target, "summary"))
            records.append(
                {
                    "panel": letter,
                    "site_no": f"all stations {row.year}",
                    "target": row.target,
                    "share_provisional": row.value,
                }
            )
        ax.set_xlim(-0.04, 1.04)
        panels.plain_ticks(ax, "x", spec["ticks"])
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel(spec["axis"])
        x, top = box["letters_mm"][index]
        header(fig, x, top, letter, spec["panel_titles"][letter], config)
    entries = [
        (fi.target_marker(config, target), style.capitalised(fi.target_name(config, target)))
        for target in spec["targets"]
    ]
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    title = spec["title"]
    values = s9_values(readings, pooled_readings, pooled_tests, data["counts"], config)
    values["caveat"] = fi.caveat_sentence(stations, config)
    body = text.fill(spec["legend"], values, config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s9", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs", "oot_scoring", "sites"],
        status=text.figure_status("s9", config),
        input_groups=set(stations["cv_group"]),
        plotted_groups=set(stations["cv_group"]),
    )


def s9_values(readings, pooled_readings, pooled_tests, counts, config: dict) -> dict:
    spec = config["s9"]
    four = fig_s_oot.four_stations(config)
    share_above = float(
        settings.pointer_value(
            settings.REPO_ROOT / config["s14"]["four_stations"]["file"],
            config["s14"]["four_stations"]["share_pointer"],
        )
    )
    turbidity = readings[readings["target"] == "turbidity"].sort_values("share", ascending=False)
    above = turbidity[turbidity["share"] > share_above]
    expected = settings.pointer_value(
        settings.REPO_ROOT / config["s14"]["four_stations"]["file"],
        config["s14"]["four_stations"]["stations_pointer"],
    )
    if sorted(above["site_no"]) != sorted(expected):
        raise frames.FrameError(
            "S9: the stations above the provisional limit differ from the configuration"
        )
    listed = [f"{row.site_no} ({fi.percent_text(row.share)})" for row in above.itertuples()]
    values = {
        "year": str(spec["year"]),
        "four_share": f"{four['four_share']}%",
        "four_list": ", ".join(listed[:-1]) + " and " + listed[-1],
    }
    for target, short in (("turbidity", "t"), ("dissolved_oxygen", "d")):
        for year in spec["pooled_years"]:
            reading = frames.one_row(pooled_readings, target=target, year=year)
            test = frames.one_row(pooled_tests, target=target, year=year)
            values[f"qc_{short}_{year}"] = f"{100 * reading['share']:.1f}%"
            values[f"oot_{short}_{year}"] = fi.percent_text(test["share_provisional"])
    last = spec["pooled_years"][-1]
    latest = frames.one_row(pooled_tests, target="turbidity", year=last)
    values[f"approved_t_{last}"] = text.count(latest["rows_approved"], config)
    values[f"all_t_{last}"] = text.count(latest["rows_all"], config)
    return values


def build_s9(guard, config: dict) -> output.FigureSpec:
    return draw_s9(s9_data(guard, config), config)


def s10_data(guard, config: dict) -> dict:
    return {
        "stations": fi.stations(guard, config),
        "flags": fi.audit(guard, "06_full_reflectance_flags.csv"),
        "rows": fi.audit(guard, "06_full_reflectance_n.csv"),
        "features": fi.feature_checks(guard),
    }


def band_counts(flags: pd.DataFrame, config: dict) -> pd.DataFrame:
    spec = config["s10"]
    unknown = sorted(set(flags["band"]) - set(spec["bands"]))
    if unknown:
        raise frames.FrameError(f"S10: unknown bands {unknown}")
    summed = flags.groupby(["band", "reducer"])["rows_flagged"].sum().reset_index()
    return summed[summed["reducer"].isin(spec["reducers"])]


def look_marker(look: dict, config: dict, size_key: str) -> dict:
    face = look["colour"] if look["fill"] == "filled" else config["palette"]["surface"]
    return {
        "marker": look["marker"],
        "markersize": config["markers_pt"][size_key],
        "markerfacecolor": face,
        "markeredgecolor": look["colour"],
        "markeredgewidth": config["markers_pt"]["edge"],
        "linestyle": "none",
    }


def draw_s10(data: dict, config: dict) -> output.FigureSpec:
    spec = config["s10"]
    box = spec["layout"]
    stations = data["stations"]
    station_list = fi.station_rows(stations, config)
    layout = station_list.layout
    height = box["top_mm"] + layout.total * box["row_mm"] + box["bottom_mm"]
    fig = fi.figure_for(config, "s10", height)
    targets = fi.targets(config)
    offsets = dict(zip(targets, rows.offsets(len(targets), spec["spread"]), strict=True))
    records = []
    largest = max(int(data["rows"]["rows_flagged"].max()), 1)
    for index, (period, label) in enumerate(spec["periods"].items()):
        ax = style.axes_top_mm(
            fig,
            box["lefts_mm"][index],
            box["top_mm"],
            box["width_mm"],
            layout.total * box["row_mm"],
        )
        rows.apply_rows(ax, layout, box["header_x_mm"] if index == 0 else None)
        if index == 0:
            fi.group_labels(ax, station_list, box["header_x_mm"], config)
        fi.group_separators(ax, station_list, config)
        part = frames.select(data["rows"], period=period)
        for row in part.itertuples():
            y = fi.station_position(station_list, row.site_no) + offsets[row.target]
            ax.plot(
                row.rows_flagged,
                y,
                zorder=3,
                **fi.target_marker(config, row.target, "group_point_b"),
            )
            records.append(
                {
                    "panel": "ab"[index],
                    "period": period,
                    "site_no": row.site_no,
                    "target": row.target,
                    "rows_flagged": int(row.rows_flagged),
                }
            )
        ticks = count_ticks(largest)
        ax.set_xlim(-0.06 * ticks[-1] - 0.3, ticks[-1] * 1.04 + 0.3)
        panels.plain_ticks(ax, "x", ticks)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel(spec["axis_rows"])
        x, top = box["letters_mm"][index + 1]
        header(fig, x, top, "ab"[index], label, config)
    bands = band_counts(data["flags"], config)
    band_layout = rows.block_layout([("", [(band, band) for band in spec["bands"]])], 0)
    ax = style.axes_top_mm(
        fig, box["a_left_mm"], box["top_mm"], box["a_width_mm"], band_layout.total * box["a_row_mm"]
    )
    rows.apply_rows(ax, band_layout, box["a_left_mm"])
    reducer_offsets = dict(
        zip(spec["reducers"], rows.offsets(len(spec["reducers"]), spec["spread"]), strict=True)
    )
    for row in bands.itertuples():
        y = band_layout.positions[("", row.band)] + reducer_offsets[row.reducer]
        ax.plot(
            row.rows_flagged,
            y,
            zorder=3,
            **look_marker(spec["reducers"][row.reducer], config, "group_point_b"),
        )
        records.append(
            {
                "panel": "c",
                "band": row.band,
                "reducer": row.reducer,
                "statistics_flagged": int(row.rows_flagged),
            }
        )
    ticks = count_ticks(int(bands["rows_flagged"].max()), 2)
    ax.set_xlim(-0.06 * ticks[-1], ticks[-1] * 1.04)
    panels.plain_ticks(ax, "x", ticks)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel(spec["axis_scenes"])
    x, top = box["letters_mm"][0]
    style.letter_at(fig, x, top, "c", config)
    entries = [
        (fi.target_marker(config, target), style.capitalised(fi.target_name(config, target)))
        for target in targets
    ]
    panels.marker_key(fig, box["key_x_mm"], box["key_top_mm"], entries, config)
    reducer_entries = [
        (look_marker(look, config, "summary"), look["label"]) for look in spec["reducers"].values()
    ]
    panels.marker_key(
        fig, box["key_x_mm"], box["key_top_mm"] + box["key_row_mm"], reducer_entries, config
    )
    title = spec["title"]
    body = text.fill(spec["legend"], s10_values(data, config), config)
    return output.FigureSpec(
        name=spec["name"],
        figure=fig,
        width_key=spec["width"],
        title=title,
        legend=text.legend(title, [body], "s10", config),
        source=pd.DataFrame(records),
        sources=["figure_inputs", "features", "sites"],
        status=text.figure_status("s10", config),
        input_groups=set(stations["cv_group"]),
        plotted_groups=set(stations["cv_group"]),
    )


def count_ticks(largest: float, wanted: int = 3) -> list[int]:
    raw = max(float(largest) / wanted, 1.0)
    exponent = 10 ** int(np.floor(np.log10(raw)))
    step = int(
        next(mantissa * exponent for mantissa in (1, 2, 5, 10) if mantissa * exponent >= raw)
    )
    last = int(np.ceil(float(largest) / step)) * step
    return list(range(0, last + 1, step))


def s10_values(data: dict, config: dict) -> dict:
    spec = config["s10"]
    primary = frames.select(data["rows"], site_layer="core", period="gate")
    every = frames.select(data["rows"], period="gate")
    values = {
        "gate": spec["periods"]["gate"],
        "sealed": spec["periods"]["sealed"],
        "n_stations": str(len(data["stations"])),
        "caveat": fi.caveat_sentence(data["stations"], config),
    }
    for target, short in zip(fi.targets(config), "tdf", strict=True):
        checks = data["features"][target]
        if int(checks["dn_flag_rows_in_full_rows"]) != 0:
            raise frames.FrameError(f"S10: flagged {target} rows lie in the Full rows")
        values[f"flag_gate_{short}"] = str(
            int(frames.select(primary, target=target)["rows_flagged"].sum())
        )
        values[f"all_gate_{short}"] = str(
            int(frames.select(every, target=target)["rows_flagged"].sum())
        )
        values[f"flag_{short}"] = str(int(checks["dn_flag_rows"]))
    return values


def build_s10(guard, config: dict) -> output.FigureSpec:
    return draw_s10(s10_data(guard, config), config)
