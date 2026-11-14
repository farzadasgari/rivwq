from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
RULE_PATH = REPO_ROOT / "config" / "gate_a.yaml"
GO = "GO"
NO_GO = "NO-GO"
CAVEAT = "GO-WITH-CAVEAT"
EXPLORATORY = "EXPLORATORY"


def load_rule(path: Path = RULE_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def evaluable_groups(group_rows: pd.Series, minimum: int) -> list[str]:
    return sorted(group_rows[group_rows >= minimum].index.astype(str))


def required_groups(core_groups: int, settings: dict) -> int:
    scaled = math.ceil(settings["go_groups_share_of_core_groups"] * core_groups)
    return max(settings["go_groups_floor"], scaled)


def turbidity_do_verdict(group_rows: pd.Series, core_groups: int, rule: dict) -> dict:
    settings = rule["turbidity_do"]
    pooled = int(group_rows.sum())
    evaluable = evaluable_groups(group_rows, rule["evaluable_group_min_rows"])
    needed = required_groups(core_groups, settings)
    shares = group_rows / pooled if pooled else group_rows.astype(float)
    largest = shares.idxmax() if len(shares) and pooled else None
    largest_share = float(shares.max()) if len(shares) and pooled else 0.0
    components = {
        "go_pooled_rows": pooled >= settings["go_pooled_min_rows"],
        "go_evaluable_groups": len(evaluable) >= needed,
        "go_max_group_share": largest_share <= settings["max_group_share"],
        "no_go_pooled_rows": pooled < settings["no_go_pooled_below_rows"],
        "no_go_evaluable_groups": len(evaluable) < settings["no_go_groups_below"],
    }
    go = (
        components["go_pooled_rows"]
        and components["go_evaluable_groups"]
        and components["go_max_group_share"]
    )
    no_go = components["no_go_pooled_rows"] or components["no_go_evaluable_groups"]
    verdict = NO_GO if no_go else GO if go else CAVEAT
    non_evaluable = sorted(set(group_rows.index.astype(str)) - set(evaluable))
    consequences = []
    if verdict == CAVEAT and non_evaluable:
        consequences.append("non_evaluable_groups_excluded_from_macro_average")
    if largest_share > settings["max_group_share"]:
        consequences.append("inverse_group_size_weights_as_headline_sensitivity")
    return {
        "pooled_rows": pooled,
        "groups_with_rows": int((group_rows > 0).sum()),
        "core_bearing_groups": core_groups,
        "evaluable_groups": len(evaluable),
        "required_evaluable_groups": needed,
        "largest_group": largest,
        "largest_group_share": largest_share,
        "non_evaluable_groups": "|".join(non_evaluable),
        "verdict": verdict,
        "consequences": "|".join(consequences),
        **components,
    }


def fchl_verdict(station_rows: pd.Series, rule: dict) -> dict:
    settings = rule["fchl"]
    pooled_rows = station_rows.reindex(settings["pooled_stations"]).fillna(0).astype(int)
    pooled = int(pooled_rows.sum())
    stations_enough = int((pooled_rows >= settings["station_min_rows"]).sum())
    components = {
        "go_pooled_rows": pooled >= settings["go_pooled_min_rows"],
        "go_stations_with_enough_rows": stations_enough >= settings["go_min_stations"],
    }
    separate = station_rows.reindex(settings["separate_stations"]).fillna(0).astype(int)
    return {
        "pooled_rows": pooled,
        "stations_with_enough_rows": stations_enough,
        "station_rows": "|".join(f"{site}:{rows}" for site, rows in pooled_rows.items()),
        "separate_station_rows": "|".join(f"{site}:{rows}" for site, rows in separate.items()),
        "verdict": GO if all(components.values()) else EXPLORATORY,
        **components,
    }


def regime_check(rows_above: int, rule: dict) -> dict:
    untestable = rows_above < rule["regime"]["min_pooled_rows"]
    return {
        "pooled_rows_above_threshold": int(rows_above),
        "above_threshold_claim": "dropped_as_untestable" if untestable else "testable",
    }


def out_of_time_adequacy(approved_pooled: int, rule: dict) -> dict:
    below = approved_pooled < rule["out_of_time"]["approved_only_co_primary_below_rows"]
    return {
        "approved_only_pooled_rows": int(approved_pooled),
        "approved_only_reported_as_co_primary": below,
    }
