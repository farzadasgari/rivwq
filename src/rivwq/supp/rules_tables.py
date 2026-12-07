from __future__ import annotations

import pandas as pd

from rivwq.supp import cells, document, sources
from rivwq.viz import figure_inputs

QC = ("configs", "qc.yaml")
MODELS = ("configs", "models.yaml")
GATE_A = ("configs", "gate_a.yaml")
VERDICT = ("figure_inputs", "audit/06e_op_gate_a_verdict.csv")
GOVERNING = ("table_inputs", "audit/06e_op_gate_a_governing.csv")
REGIME = ("table_inputs", "audit/06e_op_gate_a_regime.csv")
ADEQUACY = ("table_inputs", "audit/06e_op_out_of_time_adequacy.csv")
UNITS = ("row_unit_registered", "overpass_unit")
PRIMARY_KINDS = {"turbidity": "core", "dissolved_oxygen": "core", "fchl": "kansas_within_river"}
PRIMARY_LAYER = "core"


class OutcomeMismatchError(ValueError):
    pass


def levels_with(rule: str, qc: dict) -> str:
    return "; ".join(level for level, rules in qc["levels"].items() if rule in rules)


def qc_settings(rule: str, qc: dict, texts: dict) -> str:
    if rule == "unreliable_qualifier":
        return texts["qualifiers"].format(words="; ".join(qc["unreliable_qualifiers"]))
    if rule == "physical_limit":
        parts = []
        for code, limits in qc["physical_limits"].items():
            if "max" in limits:
                parts.append(
                    texts["range"].format(code=code, low=limits["min"], high=limits["max"])
                )
            else:
                parts.append(texts["minimum"].format(code=code, low=limits["min"]))
        return "; ".join(parts)
    if rule == "temperature_zero_run":
        spec = qc["temperature_zero_run"]
        return texts["zero_run"].format(
            code=spec["parameter_code"],
            value=spec["value"],
            values=spec["min_run_values"],
            gap=qc["run_break_intervals"],
        )
    if rule == "turbidity_ceiling":
        ceilings = qc["turbidity_ceiling"]["ceilings"]
        return texts["no_ceiling"] if not ceilings else "; ".join(map(str, ceilings))
    if rule == "flatline":
        hours = qc["flatline"]["max_run_hours"]
        return "; ".join(texts["flatline"].format(code=code, hours=h) for code, h in hours.items())
    if rule == "negative_discharge_stage":
        return texts["negative"].format(codes=" and ".join(qc["report_negative_codes"]))
    return texts["empty"]


def qc_rules_frame(guarded, words: cells.Words, config: dict) -> pd.DataFrame:
    qc = sources.yaml_file(guarded, *QC)
    texts = config["qc_rule_texts"]
    rows = []
    for rule in config["qc_rule_order"]:
        rows.append(
            {
                "rule": words.word("qc_rules", rule),
                "qc_levels": levels_with(rule, qc),
                "setting": qc_settings(rule, qc, texts),
                "excludes_values": "false" if rule == "negative_discharge_stage" else "true",
            }
        )
    return pd.DataFrame(rows)


def search_space_frame(guarded, words: cells.Words, config: dict) -> pd.DataFrame:
    models = sources.yaml_file(guarded, *MODELS)
    rows = []
    for learner in config["display_order"]["learners"]:
        for name, spec in models["search_spaces"][learner].items():
            rows.append(
                {
                    "learner": words.word("learners", learner),
                    "hyperparameter": name,
                    "parameter_kind": "searched",
                    "value_type": spec["type"],
                    "distribution": spec["distribution"].replace("_", "-"),
                    "lower_bound": str(spec["low"]),
                    "upper_bound": str(spec["high"]),
                    "fixed_value": "",
                }
            )
        for name, value in models["fixed_parameters"][learner].items():
            rows.append(
                {
                    "learner": words.word("learners", learner),
                    "hyperparameter": name,
                    "parameter_kind": "fixed",
                    "value_type": "",
                    "distribution": "",
                    "lower_bound": "",
                    "upper_bound": "",
                    "fixed_value": "none" if value is None else str(value).replace("_", " "),
                }
            )
    optimization = models["optimization"]
    for key in config["tuning_settings"]:
        rows.append(
            {
                "learner": "both",
                "hyperparameter": key,
                "parameter_kind": "budget",
                "value_type": "",
                "distribution": "",
                "lower_bound": "",
                "upper_bound": "",
                "fixed_value": str(optimization[key]),
            }
        )
    return pd.DataFrame(rows)


def one_row(frame: pd.DataFrame, **conditions) -> dict:
    kept = frame
    for column, value in conditions.items():
        kept = kept[kept[column] == value]
    if len(kept) != 1:
        raise OutcomeMismatchError(f"expected one row for {conditions}, found {len(kept)}")
    return kept.iloc[0].to_dict()


def less_favourable(first: str, second: str, config: dict) -> str:
    order = config["names"]["outcome_order"]
    return first if order.index(first) <= order.index(second) else second


def outcome_word(code: str, figure_config: dict) -> str:
    return figure_config["methods"]["outcome_words"][code]


def criteria_rows(target: str, rows: dict, rules: dict, figure_config: dict) -> list[dict]:
    found = []
    if target == "fchl":
        fchl = rules["fchl"]
        for criterion, column, rule in (
            ("fchl_pooled_rows", "pooled_rows", figure_inputs.fchl_rows_outcome),
            (
                "stations_with_30_rows",
                "stations_with_enough_rows",
                figure_inputs.fchl_stations_outcome,
            ),
        ):
            values = {unit: rows[unit][column] for unit in UNITS}
            outcomes = {unit: rule(int(float(values[unit])), fchl) for unit in UNITS}
            found.append({"criterion": criterion, "values": values, "outcomes": outcomes})
        return found
    group_rules = rules["turbidity_do"]
    values = {unit: rows[unit]["pooled_rows"] for unit in UNITS}
    outcomes = {
        unit: figure_inputs.pooled_rows_outcome(int(values[unit]), group_rules) for unit in UNITS
    }
    found.append({"criterion": "pooled_rows", "values": values, "outcomes": outcomes})
    values = {unit: rows[unit]["evaluable_groups"] for unit in UNITS}
    required = {unit: rows[unit]["required_evaluable_groups"] for unit in UNITS}
    for unit in UNITS:
        computed = figure_inputs.required_groups(
            int(float(rows[unit]["core_bearing_groups"])), group_rules
        )
        if computed != int(float(required[unit])):
            raise OutcomeMismatchError(f"required groups differ for {target} {unit}")
    outcomes = {
        unit: figure_inputs.groups_outcome(
            int(float(values[unit])), int(float(required[unit])), group_rules
        )
        for unit in UNITS
    }
    found.append(
        {
            "criterion": "evaluable_groups",
            "values": values,
            "outcomes": outcomes,
            "required": required,
        }
    )
    values = {unit: rows[unit]["largest_group_share"] for unit in UNITS}
    outcomes = {
        unit: figure_inputs.largest_share_outcome(float(values[unit]), group_rules)
        for unit in UNITS
    }
    found.append({"criterion": "largest_group_share", "values": values, "outcomes": outcomes})
    return found


def threshold_text(criterion: str, rules: dict, config: dict, required: dict | None = None) -> str:
    texts = config["sufficiency"]["thresholds"]
    group_rules = rules["turbidity_do"]
    values = {
        **group_rules,
        **{f"fchl_{key}": value for key, value in rules["fchl"].items()},
        "regime_min": rules["regime"]["min_pooled_rows"],
        "regime_fnu": rules["regime"]["turbidity_threshold_fnu"],
        "approved_min": rules["out_of_time"]["approved_only_co_primary_below_rows"],
        "share_percent": round(100 * group_rules["max_group_share"]),
        "required": "" if required is None else int(float(required[UNITS[0]])),
    }
    return texts[criterion].format(**values)


def sufficiency_frame(
    guarded, words: cells.Words, config: dict, figure_config: dict
) -> pd.DataFrame:
    rules = sources.yaml_file(guarded, *GATE_A)
    verdict = sources.text_table(guarded, *VERDICT)
    governing = sources.text_table(guarded, *GOVERNING)
    regime = sources.text_table(guarded, *REGIME)
    adequacy = sources.text_table(guarded, *ADEQUACY)
    names = config["sufficiency"]["criteria"]
    rows = []
    for target in config["display_order"]["targets"]:
        unit_rows = {
            unit: one_row(verdict, configuration=unit, target=target, kind=PRIMARY_KINDS[target])
            for unit in UNITS
        }
        criteria = criteria_rows(target, unit_rows, rules, figure_config)
        for item in criteria:
            outcomes = {unit: outcome_word(item["outcomes"][unit], figure_config) for unit in UNITS}
            rows.append(
                {
                    "target": words.word("targets", target),
                    "criterion": names[item["criterion"]],
                    "threshold_rule": threshold_text(
                        item["criterion"], rules, config, item.get("required")
                    ),
                    "value_scene_level": item["values"][UNITS[0]],
                    "value_one_row_per_overpass": item["values"][UNITS[1]],
                    "outcome_scene_level": outcomes[UNITS[0]],
                    "outcome_one_row_per_overpass": outcomes[UNITS[1]],
                    "governing_outcome": less_favourable(*outcomes.values(), config),
                }
            )
        overall = {}
        for unit in UNITS:
            computed = figure_inputs.overall_outcome([item["outcomes"][unit] for item in criteria])
            recorded = figure_config["methods"]["verdict_outcomes"][unit_rows[unit]["verdict"]]
            if computed != recorded:
                raise OutcomeMismatchError(f"overall outcome differs from the file for {target}")
            overall[unit] = words.word("outcome", unit_rows[unit]["verdict"])
        governed = one_row(governing, target=target)
        if words.word("outcome", governed["governing_verdict"]) != less_favourable(
            *overall.values(), config
        ):
            raise OutcomeMismatchError(f"governing outcome differs from the file for {target}")
        rows.append(
            {
                "target": words.word("targets", target),
                "criterion": names["overall"],
                "threshold_rule": "",
                "value_scene_level": "",
                "value_one_row_per_overpass": "",
                "outcome_scene_level": overall[UNITS[0]],
                "outcome_one_row_per_overpass": overall[UNITS[1]],
                "governing_outcome": words.word("outcome", governed["governing_verdict"]),
            }
        )
    rows.append(informational_regime(regime, rules, words, config))
    rows += informational_approved(adequacy, rules, words, config)
    return pd.DataFrame(rows)


def met_or_not(value: str, minimum: float, figure_config_words: dict) -> str:
    return figure_config_words["met"] if float(value) >= minimum else figure_config_words["not_met"]


def informational_regime(regime: pd.DataFrame, rules: dict, words, config: dict) -> dict:
    minimum = rules["regime"]["min_pooled_rows"]
    found = {
        unit: one_row(regime, configuration=unit, site_layer=PRIMARY_LAYER)[
            "pooled_rows_above_threshold"
        ]
        for unit in UNITS
    }
    shown = config["sufficiency"]["outcome_words"]
    outcomes = {unit: met_or_not(found[unit], minimum, shown) for unit in UNITS}
    return {
        "target": words.word("targets", "turbidity"),
        "criterion": config["sufficiency"]["criteria"]["regime_rows"],
        "threshold_rule": threshold_text("regime_rows", rules, config),
        "value_scene_level": found[UNITS[0]],
        "value_one_row_per_overpass": found[UNITS[1]],
        "outcome_scene_level": outcomes[UNITS[0]],
        "outcome_one_row_per_overpass": outcomes[UNITS[1]],
        "governing_outcome": less_favourable(*outcomes.values(), config),
    }


def informational_approved(adequacy: pd.DataFrame, rules: dict, words, config: dict) -> list[dict]:
    minimum = rules["out_of_time"]["approved_only_co_primary_below_rows"]
    shown = config["sufficiency"]["outcome_words"]
    rows = []
    for target in config["display_order"]["targets"]:
        found = {
            unit: one_row(adequacy, unit=unit, target=target)["approved_only_core_rows"]
            for unit in UNITS
        }
        outcomes = {unit: met_or_not(found[unit], minimum, shown) for unit in UNITS}
        rows.append(
            {
                "target": words.word("targets", target),
                "criterion": config["sufficiency"]["criteria"]["approved_rows"],
                "threshold_rule": threshold_text("approved_rows", rules, config),
                "value_scene_level": found[UNITS[0]],
                "value_one_row_per_overpass": found[UNITS[1]],
                "outcome_scene_level": outcomes[UNITS[0]],
                "outcome_one_row_per_overpass": outcomes[UNITS[1]],
                "governing_outcome": less_favourable(*outcomes.values(), config),
            }
        )
    return rows


def shown_value(criterion_key: str, raw: str, config: dict) -> str:
    if raw == "":
        return ""
    if criterion_key == "largest_group_share":
        return cells.percent(raw, config)
    return cells.count(raw, config)


def sufficiency_document(frame: pd.DataFrame, config: dict) -> document.DocSpec:
    keys = {name: key for key, name in config["sufficiency"]["criteria"].items()}
    header = config["sufficiency"]["document_header"]
    rows = []
    for record in frame.to_dict("records"):
        key = keys[record["criterion"]]
        rows.append(
            [
                record["target"],
                record["criterion"],
                record["threshold_rule"],
                shown_value(key, record["value_scene_level"], config),
                shown_value(key, record["value_one_row_per_overpass"], config),
                record["outcome_scene_level"],
                record["outcome_one_row_per_overpass"],
                record["governing_outcome"],
            ]
        )
    block = document.Block(header=header, rows=rows, numeric={3, 4})
    return document.DocSpec(
        "sufficiency", config["document"]["orientation"]["sufficiency"], [block]
    )
