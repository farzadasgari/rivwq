# Basemap files under data/external

These files are downloaded, not generated. They are git-ignored (data/external/.gitignore keeps only this file, .gitkeep and the ignore file itself). The figure build reads them only after their sha256 matches config/figures.yaml (inputs: naturalearth, wbd).

Accessed: 2026-12-03 21:00 UTC (both sources), with curl on the desktop computer (Debian Linux).

## Natural Earth

- Licence: public domain ("All versions of Natural Earth raster + vector map data found on this website are in the public domain", https://www.naturalearthdata.com/about/terms-of-use/).
- Citation text for legends: "Made with Natural Earth. Free vector and raster map data @ naturalearthdata.com."
- Download host: https://naciscdn.org/naturalearth/ (the download links of naturalearthdata.com).
- Each archive was saved in its own folder and extracted there by a script that refuses absolute or parent-directory names.

| Layer | Version | Source URL | Archive sha256 |
| --- | --- | --- | --- |
| ne_50m_admin_0_countries | 5.1.1 | https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip | 5fed433373581fa648920435f937d95f2d3c0200e067409c6478dcdf1b853139 |
| ne_50m_admin_1_states_provinces_lakes | 5.1.1 | https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_1_states_provinces_lakes.zip | 2506a9fad6b5de40d6fe096e341d32ced112d58ac5dd3eb85b907bb16942e6bc |
| ne_10m_rivers_lake_centerlines | 5.0.0 | https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_lake_centerlines.zip | ded71b01870855ccfe19b51f2ec14c9bb48fae23c0e9f3c11974d426433b5c38 |
| ne_10m_rivers_north_america | 5.0.0 | https://naciscdn.org/naturalearth/10m/physical/ne_10m_rivers_north_america.zip | 7fbe85a2acbf1f3ef4361a16bb39677ad1ea86f888be1689f7a4caeafc7529e8 |
| ne_50m_lakes | 5.0.0 | https://naciscdn.org/naturalearth/50m/physical/ne_50m_lakes.zip | f28d42c286d96b57a17aac2cbeb432f8c65532c20063495711fbc64e24666df3 |

The sha256 of every extracted file that the build reads (.shp, .shx, .dbf, .prj, .cpg) is recorded in config/figures.yaml.

No shaded relief was downloaded.

## USGS Watershed Boundary Dataset (WBD), 4-digit hydrologic units

- Licence: public domain, U.S. Government work (USGS data are in the U.S. public domain unless stated otherwise).
- Citation text for legends: "U.S. Geological Survey, Watershed Boundary Dataset, 4-digit hydrologic units (The National Map, accessed 3 December 2026)."
- Service: https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer, layer 2 "4-digit HU (Subregion)".
- Only the 16 HUC4 codes of the river groups were requested; the codes are the basin_group values of the 24 stations in config/sites.yaml.
- Query (GET, parameters URL-encoded): `https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/2/query` with `where=huc4 IN ('0108','0204','0207','0208','0305','0403','0408','0509','0512','0514','1024','1027','1204','1403','1801','1901')`, `outFields=huc4,name,states,areasqkm`, `returnGeometry=true`, `outSR=4326`, `maxAllowableOffset=0.001`, `geometryPrecision=5`, `f=geojson`.
- The service generalised the polygons to a maximum offset of 0.001 degree (about 100 m), far below what a map at final printed size can show.
- Saved as data/external/wbd/wbd_huc4_rivwq.geojson: 16 features, sha256 7d55fcea56553f5df46b6e69271879f310703a8ed9537fe1df058d5cedc0a22f.
- A repeated query may return different bytes if the service changes; the recorded sha256 identifies the copy used for the figures.
