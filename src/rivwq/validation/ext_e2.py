from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rivwq.validation import ext_inputs as ei
from rivwq.validation import ext_refit as er
from rivwq.validation import inference, metrics, scoring
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from rivwq.validation.runner_unit import BO, REFIT

GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
LOG10 = "log10"
INDICATOR = "indicator"
PACKAGE = "e2"
MAIN = "main"
SECONDARY = "secondary"
COMPARISON_FIELDS = (
    "comparison",
    "model",
    "reference",
    "mean_delta",
    "gain",
    "interval_lower",
    "interval_upper",
    "confidence_level",
    "wins",
    "wins_denominator",
    "test_rows",
    "min_rows",
)


class DescriptorError(ei.ExtensionInputError):
    pass


def field_value(member, dotted: str):
    value = member
    for key in dotted.split("."):
        value = value[key]
    return value


def descriptor_value(member, entry: dict) -> float:
    raw = field_value(member, entry["field"])
    if entry["transform"] == LOG10:
        number = float(raw)
        if not number > 0:
            raise DescriptorError(f"{entry['field']} is {raw!r}; log10 needs a positive value")
        return float(np.log10(number))
    if entry["transform"] == INDICATOR:
        if raw in entry["ones"]:
            return 1.0
        if raw in entry["zeros"]:
            return 0.0
        raise DescriptorError(f"{entry['field']} value {raw!r} is in neither list of the config")
    raise DescriptorError(f"unknown transform {entry['transform']}")


def descriptor_names(config: dict) -> list[str]:
    return list(config["e2"]["descriptors"])


def descriptor_table(config: dict, values: dict, layer: str) -> pd.DataFrame:
    entries = config["e2"]["descriptors"]
    if len(entries) > config["e2"]["max_descriptors"]:
        raise DescriptorError(
            f"{len(entries)} descriptors, at most {config['e2']['max_descriptors']}"
        )
    rows = []
    for member in values["sites"]["layers"][layer]:
        row = {sp.SITE: str(field_value(member, sp.SITE)), GROUP: field_value(member, GROUP)}
        for name, entry in entries.items():
            row[name] = descriptor_value(member, entry)
            row[f"{name}_source"] = entry["field"]
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(sp.SITE).reset_index(drop=True)
    if table[sp.SITE].duplicated().any():
        raise DescriptorError("a station appears twice in config/sites.yaml")
    return table


def descriptor_matrix(table: pd.DataFrame, config: dict) -> pd.DataFrame:
    return table.set_index(sp.SITE)[descriptor_names(config)]


def plan(ctx: ei.Context) -> dict:
    config = ctx.config
    base, name = config["e2"]["base_set"], config["e2"]["set_name"]
    extra = len(config["e2"]["descriptors"])
    units, data_units, entries = [], {}, {}
    for target in config["e2"]["targets"]:
        for learner in ctx.learners():
            for fold in ei.headline_folds(ctx, target):
                source = ei.headline_unit(ctx, REFIT, target, learner, base, fold)
                bo = ei.headline_unit(ctx, BO, target, learner, base, fold)
                unit = er.refit_unit(
                    PACKAGE, name, source, 0, len(ctx.seeds()), source.n_features + extra
                )
                units.append(unit)
                data_units[unit.unit_id] = source
                entries[unit.unit_id] = bo
    return {"units": units, "data_units": data_units, "bo_units": entries}


def job(ctx: ei.Context, planned: dict, table: pd.DataFrame) -> er.RefitJob:
    entries = {unit_id: ei.bo_entry(ctx, bo) for unit_id, bo in planned["bo_units"].items()}
    return er.refit_job(
        ctx.sources,
        er.CODE_ROOT,
        ctx.runner(),
        PACKAGE,
        planned["data_units"],
        entries,
        inner=False,
        descriptors=descriptor_matrix(table, ctx.config),
    )


def comparison_pairs(config: dict) -> list[tuple[str, str, str]]:
    pairs = config["e2"]["comparisons"]
    return [(role, *pairs[role]) for role in (MAIN, SECONDARY)]


def fold_record(target: str, fold: str, data, table: pd.DataFrame, config: dict) -> dict:
    (rows,) = data.folds
    matrix = descriptor_matrix(table, config)
    train_sites = sorted(data.ids.loc[rows.train, sp.SITE].astype(str).unique())
    test_sites = sorted(data.ids.loc[rows.test, sp.SITE].astype(str).unique())
    training = matrix.loc[train_sites]
    held = matrix.loc[test_sites]
    record = {
        "target": target,
        GROUP: fold,
        "train_rows": int(len(rows.train)),
        "test_rows": int(len(rows.test)),
        "training_stations": len(train_sites),
        "distinct_training_descriptor_vectors": int(len(training.drop_duplicates())),
        "held_out_stations": scoring.joined(test_sites),
    }
    for name in descriptor_names(config):
        low, high = float(training[name].min()), float(training[name].max())
        record[f"{name}_training_min"] = low
        record[f"{name}_training_max"] = high
        outside = ((held[name] < low) | (held[name] > high)).sum()
        record[f"{name}_held_out_stations_outside_range"] = int(outside)
    return record


def target_data(ctx: ei.Context, run_dir: Path, target: str, planned: dict, table, progress):
    config = ctx.config
    base, name = config["e2"]["base_set"], config["e2"]["set_name"]
    full = config["e2"]["comparisons"][SECONDARY][0]
    by_id = {unit.unit_id: unit for unit in planned["units"]}
    parts, folds = [], []
    models = {learner: {name: [], base: [], full: []} for learner in ctx.learners()}
    for fold in ei.headline_folds(ctx, target):
        data = ei.load_fold(ctx, ei.fold_unit(ctx, rp.HEADLINE, target, fold))
        (rows,) = data.folds
        frame = ei.held_out_frame(data, rows.test)
        folds.append(fold_record(target, fold, data, table, config))
        for learner in ctx.learners():
            unit = by_id[er.unit_id(PACKAGE, target, learner, name, fold)]
            models[learner][name].append(ei.unit_predictions(ctx, run_dir, unit, frame, True))
            for set_name in (base, full):
                source = ei.headline_unit(ctx, REFIT, target, learner, set_name, fold)
                models[learner][set_name].append(
                    ei.unit_predictions(ctx, ctx.paths.models_run_dir, source, frame, True)
                )
        parts.append(frame)
        progress.step()
    rows = pd.concat(parts, ignore_index=True)
    joined = {
        learner: {key: pd.concat(pieces, ignore_index=True) for key, pieces in sets.items()}
        for learner, sets in models.items()
    }
    return rows, joined, folds


def learner_frame(rows: pd.DataFrame, models: dict) -> pd.DataFrame:
    frame = rows[[sp.SITE, sp.DATE, GROUP, OBSERVED]].copy()
    for name, wide in models.items():
        frame[name] = ei.seed_rule_prediction(rows[OBSERVED], wide).to_numpy()
    return frame


def statistics(frame: pd.DataFrame, ctx: ei.Context, labels: dict, tables: dict) -> None:
    settings, amendments = ctx.settings(), ctx.inputs["amendments"]
    display = {ctx.config["e2"]["set_name"]: ctx.config["e2"]["display_name"]}
    for role, model, reference in comparison_pairs(ctx.config):
        result = inference.compare(frame, model, reference, settings, amendments)
        record = {field: result[field] for field in COMPARISON_FIELDS}
        record.update(
            {
                "included_groups": scoring.joined(result["included_groups"]),
                "excluded_groups": scoring.joined(result["excluded_groups"]),
                "role": role,
                "model_name": display.get(model, model),
                "reference_name": display.get(reference, reference),
            }
        )
        tables["comparisons"].append({**labels, **record})
        summary = metrics.skill_summary(frame, model, reference, settings, amendments)
        tables["skill"].append({**labels, "role": role, **scoring.flat(summary)})
        tables["group_scores"].append(result["group_scores"].assign(role=role, **labels))


def e2_tables(ctx: ei.Context, run_dir: Path, planned: dict, table: pd.DataFrame) -> dict:
    config = ctx.config
    tables: dict[str, list] = {"comparisons": [], "skill": [], "group_scores": []}
    folds = []
    total = sum(len(ei.headline_folds(ctx, target)) for target in config["e2"]["targets"])
    with scoring.Progress("e2 folds", total) as progress:
        for target in config["e2"]["targets"]:
            rows, models, found = target_data(ctx, run_dir, target, planned, table, progress)
            folds += found
            for learner in ctx.learners():
                frame = learner_frame(rows, models[learner])
                statistics(frame, ctx, {"target": target, "learner": learner}, tables)
    return {
        "descriptors": ei.with_status(table, config),
        "folds": ei.with_status(pd.DataFrame(folds), config),
        "comparisons": ei.with_status(pd.DataFrame(tables["comparisons"]), config),
        "skill": ei.with_status(pd.DataFrame(tables["skill"]), config),
        "group_scores": ei.with_status(
            pd.concat(tables["group_scores"], ignore_index=True), config
        ),
    }


FEATURE_COUNT_PARAMETERS = {"max_features"}
SHARE_EFFECT = (
    "a share of the features; scikit-learn draws max(1, int(share x features)) features at each "
    "split, so the share is kept and the count follows the feature count"
)
COUNT_EFFECT = "an integer count of features at each split; it does not follow the feature count"


def parameter_types(ctx: ei.Context, planned: dict) -> pd.DataFrame:
    best_key = ctx.runner()["bo_best_key"]
    found: dict = {}
    for bo in planned["bo_units"].values():
        payload = lj.frozen_hyperparameters(ei.bo_entry(ctx, bo), best_key)[best_key]
        for name, value in payload.items():
            key = (bo.learner, name, type(value).__name__)
            found[key] = found.get(key, 0) + 1
    rows = []
    for (learner, name, kind), units in sorted(found.items()):
        depends = name in FEATURE_COUNT_PARAMETERS
        effect = ""
        if depends:
            effect = SHARE_EFFECT if kind == "float" else COUNT_EFFECT
        rows.append(
            {
                "learner": learner,
                "parameter": name,
                "type": kind,
                "units": units,
                "depends_on_feature_count": depends,
                "effect_at_more_features": effect,
            }
        )
    return pd.DataFrame(rows)


def plan_lines(table: pd.DataFrame, ctx: ei.Context) -> list[str]:
    base = len(ctx.inputs["registry"][ctx.config["e2"]["base_set"]].features)
    extra = len(ctx.config["e2"]["descriptors"])
    lines = [
        f"e2 R best hyperparameters, names and types only "
        f"(R has {base} features, R_D {base + extra})"
    ]
    for _, row in table.iterrows():
        text = f"  {row['learner']} {row['parameter']}: {row['type']} in {row['units']} units"
        if row["depends_on_feature_count"]:
            text += f"; depends on the feature count: {row['effect_at_more_features']}"
        lines.append(text)
    lines.append(
        "e2 plan: no value and no score of a hyperparameter file is printed; nothing written"
    )
    return lines
