from __future__ import annotations

import pandas as pd

from rivwq.supp import cells, document, sources

VALIDATION = ("configs", "validation.yaml")
FEATURES = ("features", "manifest_features.json")
SET_COLUMNS = (
    ("S", "in_s"),
    ("S_H", "in_s_plus_h"),
    ("R", "in_r"),
    ("O", "in_o"),
    ("O_S", "in_o_plus_s"),
    ("Full", "in_full"),
)
MISSING_COLUMNS = (
    ("turbidity", "missing_turbidity_rows"),
    ("dissolved_oxygen", "missing_dissolved_oxygen_rows"),
    ("fchl", "missing_chlorophyll_fluorescence_rows"),
)
ASCII_MINUS = "-"
MEAN_SUFFIX = "_mean"
NAME_COLUMN = 0
SOURCE_COLUMN = 2


def index_formula(pair: list[str], template: str) -> str:
    first, second = pair
    return template.format(first=first, second=second)


def seasonal_formula(key: str, seasonal: dict, templates: dict) -> str:
    kind, order = key.removeprefix("doy_").split("_")
    return templates[kind].format(order=order, period=seasonal["period_days"])


def formula(key: str, validation: dict, templates: dict) -> str:
    if key.endswith(MEAN_SUFFIX):
        return formula(key.removesuffix(MEAN_SUFFIX), validation, templates)
    optical = validation["features"]["optical"]
    if key in optical["indices"]:
        return index_formula(optical["indices"][key], templates["index"])
    if key.startswith("doy_"):
        return seasonal_formula(key, validation["features"]["seasonal"], templates)
    if key in optical["primary_bands"] or key in optical["sensitivity_added_bands"]:
        return templates["band"].format(divisor=optical["reflectance_divisor"])
    return templates.get(key, "")


def membership(key: str, sets: dict) -> dict[str, str]:
    return {column: "true" if key in sets[name] else "false" for name, column in SET_COLUMNS}


def missing(key: str, checks: dict) -> dict[str, str]:
    found = {}
    for target, column in MISSING_COLUMNS:
        counts = checks[target]["missing_per_feature"]
        found[column] = str(counts[key]) if key in counts else ""
    return found


def variables_frame(guarded, words: cells.Words, config: dict) -> pd.DataFrame:
    validation = sources.yaml_file(guarded, *VALIDATION)
    checks = sources.json_file(guarded, *FEATURES)["checks"]
    spec = config["variables"]
    sets = validation["features"]["sets"]
    rows = []
    for entry in spec["rows"]:
        key = entry["key"]
        is_predictor = entry["role"] not in spec["no_membership_roles"]
        row = {
            "variable": entry.get("name", key),
            "variable_role": entry["role"],
            "usgs_code_or_band": entry.get("source", ""),
            "variable_unit": entry.get("unit", ""),
            "model_scale": entry.get("scale", ""),
            "matching_rule": spec["matching"].get(entry.get("matching", ""), ""),
            **(
                membership(key, sets)
                if is_predictor
                else dict.fromkeys(dict(SET_COLUMNS).values(), "")
            ),
            "formula": formula(key, validation, spec["formulas"]),
            **(
                missing(key, checks)
                if is_predictor
                else dict.fromkeys(dict(MISSING_COLUMNS).values(), "")
            ),
        }
        rows.append(row)
    for key in validation["features"]["optical"]["dropped_duplicate_indices"]:
        rows.append(listed_row(key, spec["roles"]["duplicate"]))
    for key in validation["features"]["excluded"]:
        rows.append(listed_row(spec["excluded_names"][key], spec["roles"]["excluded"]))
    for key in validation["features"]["excluded_scene_metadata"]:
        rows.append(listed_row(spec["excluded_names"][key], spec["roles"]["metadata"]))
    frame = pd.DataFrame(rows)
    return frame


def listed_row(name: str, role: str) -> dict:
    row = {
        "variable": name,
        "variable_role": role,
        "usgs_code_or_band": "",
        "variable_unit": "",
        "model_scale": "",
        "matching_rule": "",
    }
    row |= dict.fromkeys(dict(SET_COLUMNS).values(), "")
    row["formula"] = ""
    row |= dict.fromkeys(dict(MISSING_COLUMNS).values(), "")
    return row


def same_value(values: list[str]) -> str:
    present = set(values)
    return values[0] if len(present) == 1 else ""


def variables_document(frame: pd.DataFrame, config: dict) -> document.DocSpec:
    spec = config["variables"]
    header = spec["document_header"]
    tick = spec["member_mark"]
    rows = []
    grouped_roles = {
        spec["roles"]["duplicate"],
        spec["roles"]["excluded"],
        spec["roles"]["metadata"],
    }
    for record in frame.to_dict("records"):
        if (
            record["variable_role"] in grouped_roles
            or record["variable_role"] == spec["roles"]["band_mean"]
        ):
            continue
        rows.append(document_row(record, tick, config))
    means = frame[frame["variable_role"] == spec["roles"]["band_mean"]]
    if len(means):
        summary = dict(means.iloc[0])
        summary["variable"] = spec["band_mean_summary"]
        summary["formula"] = ""
        summary["usgs_code_or_band"] = spec["band_mean_bands"]
        for _, column in MISSING_COLUMNS:
            summary[column] = same_value(list(means[column]))
        rows.append(document_row(summary, tick, config))
    for role in (spec["roles"]["duplicate"], spec["roles"]["excluded"], spec["roles"]["metadata"]):
        names = list(frame.loc[frame["variable_role"] == role, "variable"])
        rows.append([", ".join(names), role, *[""] * (len(header) - 2)])
    block = document.Block(header=header, rows=merged_rows(rows), numeric={13, 14, 15})
    return document.DocSpec("variables", config["document"]["orientation"]["variables"], [block])


def document_row(record: dict, tick: str, config: dict) -> list[str]:
    marks = [tick if record[column] == "true" else "" for _, column in SET_COLUMNS]
    missing_counts = [cells.count(record[column], config) for _, column in MISSING_COLUMNS]
    return [
        record["variable"],
        record["variable_role"],
        record["usgs_code_or_band"],
        record["variable_unit"],
        record["model_scale"],
        record["matching_rule"],
        *marks,
        record["formula"].replace(ASCII_MINUS, config["document"]["minus"]),
        *missing_counts,
    ]


def merged_rows(rows: list[list[str]]) -> list[list[str]]:
    merged = []
    for row in rows:
        if merged and same_except_names(merged[-1], row):
            last = merged[-1]
            last[NAME_COLUMN] = f"{last[NAME_COLUMN]}, {row[NAME_COLUMN]}"
            last[SOURCE_COLUMN] = f"{last[SOURCE_COLUMN]}, {row[SOURCE_COLUMN]}"
            continue
        merged.append(list(row))
    return merged


def same_except_names(first: list[str], second: list[str]) -> bool:
    return all(
        left == right
        for index, (left, right) in enumerate(zip(first, second, strict=True))
        if index not in (NAME_COLUMN, SOURCE_COLUMN)
    )


def modelling_rows_frame(guarded, words: cells.Words, config: dict) -> pd.DataFrame:
    checks = sources.json_file(guarded, *FEATURES)["checks"]
    keys = config["modelling_rows"]
    rows = []
    for target in config["display_order"]["targets"]:
        counts = checks[target]["complete_case_rows"]
        rows.append(
            {
                "target": words.word("targets", target),
                "rows_complete_for_full": str(counts[keys["full"]]),
                "rows_complete_without_24h_change": str(counts[keys["without_24h_change"]]),
            }
        )
    return pd.DataFrame(rows)


def set_sizes_frame(guarded, words: cells.Words, config: dict) -> pd.DataFrame:
    checks = sources.json_file(guarded, *FEATURES)["checks"]
    rows = []
    for target in config["display_order"]["targets"]:
        for name, size in checks[target]["feature_counts"].items():
            rows.append(
                {
                    "target": words.word("targets", target),
                    "feature_set": words.word("sets", name),
                    "predictors": str(size),
                    "rank": words.rank("sets", name),
                }
            )
    frame = pd.DataFrame(rows)
    return frame.sort_values(["rank"], kind="mergesort").drop(columns="rank").reset_index(drop=True)
