from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from rivwq.viz import fig_m9, frames, text


class TableCheckError(ValueError):
    pass


@dataclass
class TablePart:
    key: str
    title: str
    display: pd.DataFrame
    archive: pd.DataFrame


@dataclass
class TableSpec:
    name: str
    title: str
    note: str
    parts: list[TablePart] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


def ratio_cell(mean_delta: float, config: dict) -> str:
    return text.number(math.exp(mean_delta), "ratio", config)


def interval_cell(lower: float, upper: float, config: dict) -> str:
    return f"{ratio_cell(lower, config)} to {ratio_cell(upper, config)}"


def wins_cell(wins: int, denominator: int) -> str:
    return f"{int(wins)} of {int(denominator)}"


def comparison_cell(config: dict, comparison: str) -> str:
    model, reference = frames.comparison_parts(comparison)
    return f"{frames.display(config, 'sets', model)} / {frames.display(config, 'sets', reference)}"


def target_cell(config: dict, target: str) -> str:
    return frames.display(config, "targets", target)


def learner_cell(config: dict, learner: str) -> str:
    return frames.display(config, "learners", learner)


def group_cell(config: dict, group) -> str:
    if not isinstance(group, str) or not group:
        return ""
    return frames.display(config, "groups", group)


def single_level(*frames_with_levels: pd.DataFrame) -> int:
    levels = set()
    for frame in frames_with_levels:
        levels |= set(frame["confidence_level"])
    if len(levels) != 1:
        raise TableCheckError("the interval level differs between rows")
    return frames.level_percent(levels.pop())


def seed_gain_range(seeds: pd.DataFrame, target: str, learner: str, config: dict) -> str:
    rows = frames.select(seeds, target=target, learner=learner, model="Full", reference="R")
    low = frames.one_row(rows, seed="max").mean_delta
    high = frames.one_row(rows, seed="min").mean_delta
    return (
        f"{text.number(frames.gain_from_mean_delta(low), 'gain', config)} to "
        f"{text.number(frames.gain_from_mean_delta(high), 'gain', config)}"
    )


def headline_comparisons(tables: dict, config: dict) -> TablePart:
    rows = []
    for row in tables["comparisons"].itertuples():
        frames.assert_gain_matches(row.mean_delta, row.gain, f"headline {row.comparison}")
        seed_range = ""
        if row.comparison == "Full_vs_R":
            seed_range = seed_gain_range(tables["seed_spread"], row.target, row.learner, config)
        rows.append(
            {
                "Target": target_cell(config, row.target),
                "Learner": learner_cell(config, row.learner),
                "Comparison": comparison_cell(config, row.comparison),
                "MSE ratio": ratio_cell(row.mean_delta, config),
                "Interval of the ratio": interval_cell(
                    row.interval_lower, row.interval_upper, config
                ),
                "Gain": text.number(row.gain, "gain", config),
                "Sign-flip p": text.p_value(row.sign_flip_p_value, config),
                "Groups better": wins_cell(row.wins, row.wins_denominator),
                "Gain over seeds": seed_range,
            }
        )
    return TablePart("a", "a. Comparisons", pd.DataFrame(rows), tables["comparisons"])


def headline_skill(tables: dict, config: dict) -> TablePart:
    rows = []
    for row in tables["skill"].itertuples():
        rows.append(
            {
                "Target": target_cell(config, row.target),
                "Learner": learner_cell(config, row.learner),
                "Set": frames.display(config, "sets", row.model),
                "Reference": frames.display(config, "sets", row.reference),
                "Macro skill": text.number(row.macro_skill, "skill", config),
                "Median group skill": text.number(row.median_group_skill, "skill", config),
                "Groups better": wins_cell(row.wins, row.wins_denominator),
                "Weakest group": group_cell(config, row.worst_group_group),
                "Weakest group skill": text.number(row.worst_group_skill, "skill", config),
            }
        )
    return TablePart("b", "b. Macro skill", pd.DataFrame(rows), tables["skill"])


def headline_raw_scale(tables: dict, config: dict) -> TablePart:
    raw = tables["raw_scale"]
    if (
        not raw["mean_biased_low"].astype(bool).all()
        or raw["correction_applied"].astype(bool).any()
    ):
        raise TableCheckError("raw-scale rows disagree with the biased-low note")
    rows = []
    for row in raw.itertuples():
        learner = "" if row.learner == "none" else learner_cell(config, row.learner)
        rows.append(
            {
                "Learner": learner,
                "Set": frames.display(config, "sets", row.model),
                "River group": group_cell(config, row.cv_group),
                "Test rows": text.count(row.test_rows, config),
                "RMSE (FNU)": text.number(row.rmse, "fnu", config),
                "MAE (FNU)": text.number(row.mae, "fnu", config),
                "Bias (FNU)": text.number(row.bias, "fnu", config),
            }
        )
    return TablePart("c", "c. Raw-scale turbidity error", pd.DataFrame(rows), raw)


def headline(guard, config: dict) -> TableSpec:
    tables = {
        "comparisons": guard.csv("headline", "comparisons.csv"),
        "skill": guard.csv("headline", "skill_summary.csv"),
        "seed_spread": guard.csv("headline", "seed_spread.csv"),
        "raw_scale": guard.csv("headline", "raw_scale_turbidity.csv"),
    }
    settings = config["tables"]["headline"]
    note = text.fill(
        settings["note"], {"ci_level": str(single_level(tables["comparisons"]))}, config
    )
    return TableSpec(
        name=settings["name"],
        title=settings["title"],
        note=table_note(settings["title"], note, ["headline"], config),
        parts=[
            headline_comparisons(tables, config),
            headline_skill(tables, config),
            headline_raw_scale(tables, config),
        ],
        sources=["headline"],
    )


def comparison_rows(frame: pd.DataFrame, config: dict, with_target: bool) -> pd.DataFrame:
    rows = []
    for row in frame.itertuples():
        frames.assert_gain_matches(row.mean_delta, row.gain, row.comparison)
        record = {"Target": target_cell(config, row.target)} if with_target else {}
        record |= {
            "Learner": learner_cell(config, row.learner),
            "Comparison": comparison_cell(config, row.comparison),
            "MSE ratio": ratio_cell(row.mean_delta, config),
            "Interval of the ratio": interval_cell(row.interval_lower, row.interval_upper, config),
            "Gain": text.number(row.gain, "gain", config),
            "Groups better": wins_cell(row.wins, row.wins_denominator),
        }
        rows.append(record)
    return pd.DataFrame(rows)


def significant(value: float, config: dict) -> str:
    return f"{float(value):.{config['digits']['coefficient_significant']}g}"


def ext_e1(guard, config: dict) -> TableSpec:
    comparisons = guard.csv("e1", "ext_e1_comparisons.csv")
    coefficients = guard.csv("e1", "ext_e1_coefficients.csv")
    headline_coefficients = frames.select(coefficients, scheme="headline")
    rows = []
    for row in headline_coefficients.itertuples():
        rows.append(
            {
                "Held-out river group": group_cell(config, row.fold),
                "Form": frames.display(config, "sets", row.form),
                "Training rows": text.count(row.train_rows, config),
                "Test rows": text.count(row.test_rows, config),
                "Intercept": significant(row.intercept, config),
                "Slope": significant(row.slope, config),
            }
        )
    settings = config["tables"]["ext_e1"]
    note = text.fill(settings["note"], {"ci_level": str(single_level(comparisons))}, config)
    return TableSpec(
        name=settings["name"],
        title=settings["title"],
        note=table_note(settings["title"], note, ["e1"], config),
        parts=[
            TablePart(
                "a", "a. Comparisons", comparison_rows(comparisons, config, False), comparisons
            ),
            TablePart("b", "b. Coefficients", pd.DataFrame(rows), headline_coefficients),
        ],
        sources=["e1"],
    )


def ext_e2(guard, config: dict) -> TableSpec:
    descriptors = guard.csv("e2", "ext_e2_descriptors.csv")
    comparisons = guard.csv("e2", "ext_e2_comparisons.csv")
    rows = []
    for row in descriptors.itertuples():
        rows.append(
            {
                "Station": str(row.site_no).zfill(8),
                "River group": group_cell(config, row.cv_group),
                "log10 drainage area": text.number(row.log10_drainage_area, "descriptor", config),
                "Regulated": "yes" if int(row.regulated) == 1 else "no",
                "log10 width (pixels)": text.number(row.log10_pixels_across, "descriptor", config),
            }
        )
    settings = config["tables"]["ext_e2"]
    note = text.fill(settings["note"], {"ci_level": str(single_level(comparisons))}, config)
    return TableSpec(
        name=settings["name"],
        title=settings["title"],
        note=table_note(settings["title"], note, ["e2"], config),
        parts=[
            TablePart("a", "a. Site descriptors", pd.DataFrame(rows), descriptors),
            TablePart(
                "b", "b. Comparisons", comparison_rows(comparisons, config, True), comparisons
            ),
        ],
        sources=["e2"],
    )


def threshold_cell(value, unit: str, target: str) -> str:
    sign = ">=" if target == "turbidity" else "<"
    return f"{sign} {value:g} {unit}"


def ext_e3(guard, config: dict) -> TableSpec:
    events = guard.csv("e3", "ext_e3_events.csv")
    summary = guard.csv("e3", "ext_e3_summary.csv")
    units = {row.target: row.unit for row in events.itertuples()}
    event_rows = []
    for row in events.itertuples():
        event_rows.append(
            {
                "Target": target_cell(config, row.target),
                "Threshold": threshold_cell(row.threshold, row.unit, row.target),
                "River group": group_cell(config, row.cv_group),
                "Test rows": text.count(row.test_rows, config),
                "Events": text.count(row.events, config),
                "Non-events": text.count(row.non_events, config),
                "Evaluable": "yes" if bool(row.evaluable) else "no",
            }
        )
    summary_rows = []
    for row in summary.itertuples():
        metric = config["tables"]["metric_names"][row.metric]
        summary_rows.append(
            {
                "Target": target_cell(config, row.target),
                "Threshold": threshold_cell(row.threshold, units[row.target], row.target),
                "Learner": learner_cell(config, row.learner),
                "Metric": metric,
                "Evaluable groups": str(int(row.evaluable_groups)),
                "Groups used": str(int(row.groups_used)),
                "Full": text.number(row.macro_first, row.metric, config),
                "R": text.number(row.macro_second, row.metric, config),
                "Groups Full higher": str(int(row.groups_first_higher)),
            }
        )
    settings = config["tables"]["ext_e3"]
    note = text.fill(settings["note"], fig_m9.rule_numbers(config, guard.repo_root), config)
    return TableSpec(
        name=settings["name"],
        title=settings["title"],
        note=table_note(settings["title"], note, ["e3"], config),
        parts=[
            TablePart("a", "a. Events per river group", pd.DataFrame(event_rows), events),
            TablePart("b", "b. Summary", pd.DataFrame(summary_rows), summary),
        ],
        sources=["e3"],
    )


def table_note(title: str, note: str, sources, config: dict) -> str:
    return text.caption([title, note, config["tables"]["definitions"]], sources, config)


def visible_cells(spec: TableSpec) -> list[str]:
    cells = [spec.title, spec.note]
    for part in spec.parts:
        cells.append(part.title)
        cells.extend(str(column) for column in part.display.columns)
        cells.extend(str(value) for value in part.display.to_numpy().ravel())
    return cells


def check_table(spec: TableSpec, config: dict) -> None:
    try:
        text.assert_visible_clean(visible_cells(spec), config)
        text.assert_status_present(spec.note, spec.sources, config)
    except text.TextRuleError as error:
        raise TableCheckError(str(error)) from error


BUILDERS = {"headline": headline, "ext_e1": ext_e1, "ext_e2": ext_e2, "ext_e3": ext_e3}
