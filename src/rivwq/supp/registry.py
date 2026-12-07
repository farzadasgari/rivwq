from __future__ import annotations

import pandas as pd

from rivwq.supp import cells, document, sources
from rivwq.viz import frames

SITES = ("configs", "sites.yaml")
SCREENING = ("screening", "gate_c_table_iv.csv")
TARGET_FLAGS = (
    ("turbidity", "eligible_turbidity"),
    ("dissolved_oxygen", "eligible_dissolved_oxygen"),
    ("fchl", "eligible_chlorophyll_fluorescence"),
)
CLASS_COLUMNS = (
    ("turbidity_class", "turbidity_class", "turbidity_classes"),
    ("regulation_class", "regulation", "regulation_classes"),
    ("regime_class", "flow_regime", "regime_classes"),
    ("cloud_class", "cloud_class", "cloud_classes"),
)


def site_records(guarded) -> list[dict]:
    sites = sources.yaml_file(guarded, *SITES)
    found = []
    for layer, members in sites["layers"].items():
        for member in members or []:
            found.append({**member, "layer": layer})
    return found


def station_order(guarded, figure_config: dict) -> list[str]:
    records = site_records(guarded)
    order = {
        group: index
        for index, group in enumerate(
            frames.group_order(figure_config, [r["cv_group"] for r in records])
        )
    }
    ranked = sorted(records, key=lambda record: (order[record["cv_group"]], record["site_no"]))
    return [record["site_no"] for record in ranked]


def text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def basin_code(value) -> str:
    return text(value).zfill(4)


def eligible_targets(record: dict, words: cells.Words) -> str:
    chosen = [key for key, _ in TARGET_FLAGS if record["targets"][key]]
    return ", ".join(words.word("targets", key) for key in chosen)


def stations_frame(guarded, words: cells.Words, config: dict, figure_config: dict) -> pd.DataFrame:
    records = {record["site_no"]: record for record in site_records(guarded)}
    rivers = figure_config["methods"]["river_names"]
    rows = []
    for site in words.station_order:
        record = records[site]
        row = {
            "station_number": site,
            "station_name": record["station"],
            "state": record["state"],
            "census_region": record["region"],
            "layer": words.word("layer", record["layer"]),
            "caveat_reason": words.word("caveat_reasons", record["caveat_reason"] or ""),
            "river_name": rivers[site],
            "huc4_basin": basin_code(record["basin_group"]),
            "river_group": words.word("group", record["cv_group"]),
            "drainage_area_sq_mi": text(record["drainage_area_sqmi"]),
            "width_pixels": text(record["pixels_across"]),
        }
        for key, column in TARGET_FLAGS:
            row[column] = text(record["targets"][key])
        for key, column, kind in CLASS_COLUMNS:
            row[column] = words.word(kind, record["strata"][key])
        rows.append(row)
    return pd.DataFrame(rows)


def stations_document(frame: pd.DataFrame, words: cells.Words, config: dict) -> document.DocSpec:
    spec = config["stations_document"]
    mark = config["variables"]["member_mark"]
    rows = []
    for record in frame.to_dict("records"):
        row = [
            record["station_number"],
            record["station_name"],
            record["state"],
            record["census_region"],
            layer_cell(record),
            record["river_name"],
            record["huc4_basin"],
            record["river_group"],
            cells.count(record["drainage_area_sq_mi"], config),
            cells.decimal(record["width_pixels"], "pixels", config),
            *[mark if record[column] == "true" else "" for _, column in TARGET_FLAGS],
        ]
        if spec["with_classes"]:
            row += [record[column] for _, column, _ in CLASS_COLUMNS]
        rows.append(row)
    header = list(spec["header"]) + (list(spec["class_header"]) if spec["with_classes"] else [])
    block = document.Block(header=header, rows=rows, numeric={8, 9})
    return document.DocSpec("stations", config["document"]["orientation"]["stations"], [block])


def layer_cell(record: dict) -> str:
    if record["caveat_reason"]:
        return f"{record['layer']} ({record['caveat_reason']})"
    return record["layer"]


def screening_frame(guarded, words: cells.Words, config: dict) -> pd.DataFrame:
    table = sources.text_table(guarded, *SCREENING)
    layers = {record["site_no"]: record["layer"] for record in site_records(guarded)}
    spec = config["screening"]
    shown = pd.DataFrame(
        {output: table[source].astype(str) for output, source in spec["columns"].items()}
    )
    shown["caveat_reason"] = shown["caveat_reason"].map(
        lambda value: words.word("caveat_reasons", value)
    )
    for column in spec["list_columns"]:
        shown[column] = shown[column].map(lambda value: value.replace(";", "; "))
    shown["layer"] = shown["station_number"].map(
        lambda site: words.word("layer", layers[site]) if site in layers else spec["not_selected"]
    )
    order = {site: index for index, site in enumerate(words.station_order)}
    keys = shown["station_number"].map(
        lambda site: (0, order[site]) if site in order else (1, site)
    )
    return shown.loc[keys.sort_values(kind="mergesort").index].reset_index(drop=True)
