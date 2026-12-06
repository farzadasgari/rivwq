import json

import geopandas as gpd
import pandas as pd
import pytest
import yaml
from shapely.geometry import LineString, box

from rivwq.viz import fig_m1, inputs, maps, settings

CONFIG = settings.load()


def huc4_frame(codes) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"huc4": codes},
        geometry=[box(index, 0, index + 1, 1) for index, _ in enumerate(codes)],
        crs=maps.GEOGRAPHIC,
    )


def test_every_group_gets_exactly_one_polygon_set():
    huc4 = huc4_frame(["0204", "0509", "0514", "1027"])
    codes = {"delaware+schuylkill": ["0204"], "ohio": ["0509", "0514"], "kansas": ["1027"]}
    basins = maps.group_basins(huc4, codes, "huc4")
    assert sorted(basins["cv_group"]) == sorted(codes)
    assert len(basins) == len(codes)
    ohio = basins.set_index("cv_group").loc["ohio"]
    assert ohio["codes"] == "0509;0514"
    assert ohio.geometry.area == pytest.approx(2.0)


def test_a_code_shared_by_two_groups_is_refused():
    huc4 = huc4_frame(["0512"])
    with pytest.raises(maps.MapJoinError, match="belongs to"):
        maps.group_basins(huc4, {"ohio": ["0512"], "wabash+white": ["0512"]}, "huc4")


def test_a_code_missing_from_the_basin_file_is_refused():
    with pytest.raises(maps.MapJoinError, match="missing"):
        maps.group_basins(huc4_frame(["0204"]), {"kansas": ["1027"]}, "huc4")


@pytest.mark.parametrize("value", [108, "108", "01080", "1x27"])
def test_basin_codes_must_be_four_digit_strings(value):
    with pytest.raises(maps.MapJoinError):
        maps.basin_code(value)
    assert maps.basin_code("0108") == "0108"


def test_group_codes_collect_each_code_once_per_group():
    stations = pd.DataFrame(
        {
            "cv_group": ["ohio", "ohio", "kansas", "kansas"],
            "basin_group": ["0514", "0509", "1027", "1027"],
        }
    )
    assert maps.group_codes(stations) == {"kansas": ["1027"], "ohio": ["0509", "0514"]}


def site(site_no, group, code, layer="core"):
    return {
        "site_no": site_no,
        "cv_group": group,
        "basin_group": code,
        "state": "KS",
        "targets": {"turbidity": True, "dissolved_oxygen": layer == "core"},
    }


def sites_world(tmp_path, sites, points):
    folder = tmp_path / "config"
    (folder / "rois").mkdir(parents=True)
    (folder / "sites.yaml").write_text(yaml.safe_dump({"layers": sites}), encoding="utf-8")
    features = [
        {
            "type": "Feature",
            "properties": {"site_no": name},
            "geometry": {"type": "Point", "coordinates": xy},
        }
        for name, xy in points.items()
    ]
    (folder / "rois" / "gauges.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8"
    )
    config = {**CONFIG, "inputs": {**CONFIG["inputs"]}}
    config["inputs"]["sites"] = {
        "dir": "config",
        "files_sha256": {
            name: inputs.sha256_bytes((folder / name).read_bytes())
            for name in ("sites.yaml", "rois/gauges.geojson")
        },
    }
    return config, inputs.GuardedInputs(config, tmp_path)


def test_stations_join_their_gauge_points(tmp_path):
    sites = {
        "core": [site("01", "kansas", "1027")],
        "extended_caveat": [site("02", "fox", "0403", "x")],
    }
    config, guard = sites_world(tmp_path, sites, {"01": [-96.0, 39.0], "02": [-88.0, 44.5]})
    stations = maps.station_frame(guard, config)
    assert list(stations["site_no"]) == ["01", "02"]
    assert list(stations["layer"]) == ["core", "extended_caveat"]


def test_a_station_without_a_gauge_point_or_an_extra_point_is_refused(tmp_path):
    sites = {"core": [site("01", "kansas", "1027")]}
    config, guard = sites_world(tmp_path / "a", sites, {"09": [-96.0, 39.0]})
    with pytest.raises(maps.MapJoinError, match="no gauge point"):
        maps.station_frame(guard, config)
    config, guard = sites_world(tmp_path / "b", sites, {"01": [-96.0, 39.0], "09": [-90.0, 40.0]})
    with pytest.raises(maps.MapJoinError, match="without a station"):
        maps.station_frame(guard, config)


def test_a_shapefile_is_read_from_hash_checked_bytes(tmp_path):
    folder = tmp_path / "external" / "rivers"
    folder.mkdir(parents=True)
    gpd.GeoDataFrame(
        {"name": ["Kansas"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=maps.GEOGRAPHIC
    ).to_file(folder / "rivers.shp", engine="pyogrio")
    hashes = {
        f"rivers/rivers.{suffix}": inputs.sha256_bytes((folder / f"rivers.{suffix}").read_bytes())
        for suffix in maps.SHAPEFILE_PARTS
        if (folder / f"rivers.{suffix}").exists()
    }
    if "rivers/rivers.cpg" not in hashes:
        (folder / "rivers.cpg").write_text("UTF-8", encoding="utf-8")
        hashes["rivers/rivers.cpg"] = inputs.sha256_bytes((folder / "rivers.cpg").read_bytes())
    config = {**CONFIG, "inputs": {"naturalearth": {"dir": "external", "files_sha256": hashes}}}
    guard = inputs.GuardedInputs(config, tmp_path)
    frame = maps.shapefile(guard, "naturalearth", "rivers")
    assert list(frame["name"]) == ["Kansas"]
    (folder / "rivers.dbf").write_bytes((folder / "rivers.dbf").read_bytes() + b" ")
    with pytest.raises(inputs.InputHashError):
        maps.shapefile(inputs.GuardedInputs(config, tmp_path), "naturalearth", "rivers")


def test_marker_area_is_proportional_to_rows():
    rows = pd.Series([100.0, 400.0])
    diameters = maps.marker_diameters(rows, CONFIG)
    assert (diameters.iloc[1] / diameters.iloc[0]) ** 2 == pytest.approx(4.0)
    assert maps.size_keys(pd.Series([107.0, 380.0, 560.0])) == [100, 200, 500]
    assert maps.size_keys(pd.Series([90.0, 4000.0])) == [100, 500, 2000]


def test_provisional_share_is_one_minus_approved_over_all():
    counts = pd.DataFrame(
        [
            {"target": target, "code_name": code, "rows_2025": rows_2025, "rows_2026": rows_2026}
            for target in ("turbidity", "dissolved_oxygen")
            for code, rows_2025, rows_2026 in (
                ("a_all_labelled", 100, 50),
                ("b_approved_only", 90, 10),
            )
        ]
    )
    shares = fig_m1.provisional_shares(counts, CONFIG)
    turbidity = shares.query("target == 'turbidity'").set_index("year")["share_provisional"]
    assert turbidity[2025] == pytest.approx(0.1)
    assert turbidity[2026] == pytest.approx(0.8)
