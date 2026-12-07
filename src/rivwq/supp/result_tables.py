from __future__ import annotations

import pandas as pd

from rivwq.supp import cells, document


def flag_small(
    frame: pd.DataFrame, rows_column: str, minimum_column: str, config: dict
) -> pd.DataFrame:
    flagged = frame.copy()
    flagged["below_30_rows"] = [
        config["csv"]["true_text"] if int(rows) < int(minimum) else config["csv"]["false_text"]
        for rows, minimum in zip(flagged[rows_column], flagged[minimum_column], strict=True)
    ]
    return flagged


def regimes_parts(parts: dict, config: dict) -> dict:
    return {
        key: flag_small(frame, "held_out_rows", "minimum_rows", config)
        for key, frame in parts.items()
    }


def side_row(record: dict, config: dict) -> list[str]:
    small = record["below_30_rows"] == config["csv"]["true_text"]

    def shown(name: str, kind: str) -> str:
        if small:
            return ""
        return cells.with_interval(
            record[name],
            record[f"{name}_interval_lower"],
            record[f"{name}_interval_upper"],
            kind,
            config,
        )

    delta = (
        ""
        if small
        else cells.with_interval(
            record["delta"], record["interval_lower"], record["interval_upper"], "delta", config
        )
    )
    return [
        record["side"],
        record["learner"],
        cells.count(record["held_out_rows"], config),
        cells.count(record["groups_with_rows"], config),
        shown("log_error_full", "log_error"),
        shown("log_error_r", "log_error"),
        delta,
        shown("bias_full", "bias"),
        shown("bias_r", "bias"),
        cells.count(record["dropped_replicates"], config),
        cells.count(record["replicate_rows_minimum"], config),
        cells.count(record["replicate_rows_5th_percentile"], config),
    ]


def decile_row(record: dict, config: dict) -> list[str]:
    joiner = config["document"]["interval_joiner"]
    span = (
        cells.decimal(record["decile_lower_fnu"], "fnu", config)
        + joiner
        + cells.decimal(record["decile_upper_fnu"], "fnu", config)
    )
    small = record["below_30_rows"] == config["csv"]["true_text"]
    return [
        record["decile"],
        span,
        record["learner"],
        cells.count(record["held_out_rows"], config),
        cells.decimal(record["log_error_full"], "log_error", config),
        cells.decimal(record["log_error_r"], "log_error", config),
        cells.decimal(record["delta"], "delta", config),
        cells.decimal(record["bias_full"], "bias", config),
        cells.decimal(record["bias_r"], "bias", config),
        config["regimes_document"]["small_mark"] if small else "",
    ]


def regimes_document(parts: dict, config: dict) -> document.DocSpec:
    spec = config["regimes_document"]
    sides = [side_row(record, config) for record in parts["a_sides"].to_dict("records")]
    deciles = [decile_row(record, config) for record in parts["b_deciles"].to_dict("records")]
    blocks = [
        document.Block(spec["header_a"], sides, spec["label_a"], numeric=set(range(2, 12))),
        document.Block(spec["header_b"], deciles, spec["label_b"], numeric=set(range(3, 9))),
    ]
    return document.DocSpec("regimes", config["document"]["orientation"]["regimes"], blocks)


def learner_cells(result: dict | None, config: dict) -> list[str]:
    if result is None:
        return ["", "", ""]
    if result["statistic"] == config["oot_document"]["pooled_statistic"]:
        pooled = cells.with_interval(
            result["mean_delta"],
            result["interval_lower"],
            result["interval_upper"],
            "delta",
            config,
        )
        return ["", cells.decimal(result["gain"], "gain", config), pooled]
    mean = cells.with_interval(
        result["mean_delta"], result["interval_lower"], result["interval_upper"], "delta", config
    )
    return [
        mean,
        cells.decimal(result["gain"], "gain", config),
        cells.decimal(result["pooled_delta"], "delta", config),
    ]


def oot_document(parts: dict, words: cells.Words, config: dict) -> document.DocSpec:
    spec = config["oot_document"]
    first, second = (words.word("learners", key) for key in config["display_order"]["learners"])
    results = parts["results"].to_dict("records")
    agreement = {
        (record["target"], record["scenario"]): record["agreement_with_cross_validation"]
        for record in parts["agreement"].to_dict("records")
    }
    rows = []
    for record in parts["rows"].to_dict("records"):
        key = (record["target"], record["scenario"])
        by_learner = {
            result["learner"]: result
            for result in results
            if (result["target"], result["scenario"]) == key
        }
        rows.append(
            [
                record["target"],
                record["scenario"],
                cells.count(record["test_rows_2025"], config),
                cells.count(record["test_rows_2026"], config),
                cells.count(record["river_groups"], config),
                cells.count(record["groups_included"], config),
                record["groups_below_30_rows"],
                *learner_cells(by_learner.get(first), config),
                *learner_cells(by_learner.get(second), config),
                agreement.get(key, ""),
            ]
        )
    block = document.Block(spec["header"], rows, numeric=set(range(2, 6)) | {8, 9, 11, 12})
    return document.DocSpec("oot_main", config["document"]["orientation"]["oot_main"], [block])
