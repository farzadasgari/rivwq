from __future__ import annotations

import numpy as np
import pandas as pd

from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_inputs as ei
from rivwq.validation import features as ft
from rivwq.validation import inference, metrics, scoring
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp

GROUP = scoring.GROUP
OBSERVED = scoring.OBSERVED
HEADLINE_SCHEME = "headline"
LEAVE_YEAR_OUT_SCHEME = "leave_year_out"
LOG_BAND = "log_band"
SWITCHING_BLEND = "switching_blend"
NORMALIZED_DIFFERENCE = "normalized_difference"
REGIMES = ("red", "blend", "nir")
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
LIST_FIELDS = ("included_groups", "excluded_groups")


class UndefinedValueError(ei.ExtensionInputError):
    pass


def forms(config: dict) -> dict:
    return dict(config["e1"]["forms"])


def display_names(config: dict) -> dict[str, str]:
    names = {name: form["name"] for name, form in forms(config).items()}
    return {**names, **{name: name for name in config["e1"]["comparators"]}}


def band_values(features: pd.DataFrame, band: str) -> np.ndarray:
    return features[band].to_numpy(dtype=float)


def predictor(features: pd.DataFrame, form: dict) -> np.ndarray:
    if form["kind"] == LOG_BAND:
        (band,) = form["bands"]
        return np.log10(band_values(features, band))
    if form["kind"] == NORMALIZED_DIFFERENCE:
        first, second = (band_values(features, band) for band in form["bands"])
        return (first - second) / (first + second)
    raise ValueError(f"form kind {form['kind']} has no predictor of its own")


def undefined_mask(features: pd.DataFrame, form: dict) -> np.ndarray:
    if form["kind"] == NORMALIZED_DIFFERENCE:
        first, second = (band_values(features, band) for band in form["bands"])
        return ~((first + second) > 0)
    masks = [~(band_values(features, band) > 0) for band in form["bands"]]
    return np.logical_or.reduce(masks)


def undefined_counts(features: pd.DataFrame, groups: pd.Series, config: dict) -> pd.DataFrame:
    rows = []
    for name, form in forms(config).items():
        mask = pd.Series(undefined_mask(features, form), index=features.index)
        for group, part in mask.groupby(groups.to_numpy(), sort=True):
            rows.append(
                {"form": name, GROUP: group, "rows": len(part), "undefined": int(part.sum())}
            )
    return pd.DataFrame(rows)


def assert_defined(counts: pd.DataFrame, label: str) -> None:
    found = counts[counts["undefined"] > 0]
    if len(found):
        listing = "; ".join(
            f"{row['form']} {row[GROUP]}: {row['undefined']} of {row['rows']}"
            for _, row in found.iterrows()
        )
        raise UndefinedValueError(
            f"{label}: a used band is at or below 0 or B4 + B3 is at or below 0; rows are never "
            f"dropped, the run stops: {listing}"
        )


def design(x: np.ndarray) -> np.ndarray:
    values = np.asarray(x, dtype=np.float64)
    return np.column_stack([np.ones(len(values), dtype=np.float64), values])


def fit_line(x: np.ndarray, y: np.ndarray) -> dict:
    matrix = design(x)
    coefficients, _, _, _ = np.linalg.lstsq(matrix, np.asarray(y, dtype=np.float64), rcond=None)
    return {
        "intercept": float(coefficients[0]),
        "slope": float(coefficients[1]),
        "rank": int(np.linalg.matrix_rank(matrix)),
        "condition_number": float(np.linalg.cond(matrix)),
    }


def line_prediction(fit: dict, x: np.ndarray) -> np.ndarray:
    return fit["intercept"] + fit["slope"] * np.asarray(x, dtype=np.float64)


def blend_weight(reflectance: np.ndarray, lower: float, upper: float) -> np.ndarray:
    values = np.asarray(reflectance, dtype=np.float64)
    return np.clip((values - lower) / (upper - lower), 0.0, 1.0)


def blend_prediction(red: np.ndarray, nir: np.ndarray, weight: np.ndarray) -> np.ndarray:
    return np.log10((1.0 - weight) * np.power(10.0, red) + weight * np.power(10.0, nir))


def regime_counts(weight: np.ndarray) -> dict[str, int]:
    return {
        "red": int(np.sum(weight == 0.0)),
        "blend": int(np.sum((weight > 0.0) & (weight < 1.0))),
        "nir": int(np.sum(weight == 1.0)),
    }


def form_weight(features: pd.DataFrame, form: dict) -> np.ndarray:
    reflectance = band_values(features, form["switching_band"])
    return blend_weight(reflectance, form["lower_reflectance"], form["upper_reflectance"])


def fit_fold(
    train: pd.DataFrame, train_y: np.ndarray, test: pd.DataFrame, config: dict
) -> tuple[dict, pd.DataFrame]:
    fits, predictions = {}, {}
    for name, form in forms(config).items():
        if form["kind"] != SWITCHING_BLEND:
            fits[name] = fit_line(predictor(train, form), train_y)
            predictions[name] = line_prediction(fits[name], predictor(test, form))
    for name, form in forms(config).items():
        if form["kind"] == SWITCHING_BLEND:
            red, nir = form["branches"]
            weight = form_weight(test, form)
            predictions[name] = blend_prediction(predictions[red], predictions[nir], weight)
    return fits, pd.DataFrame(predictions, index=test.index)[list(forms(config))]


def coefficient_rows(scheme: str, fold, fits: dict, train, test, config: dict) -> list[dict]:
    names = display_names(config)
    rows = []
    for name, form in forms(config).items():
        row = {
            "scheme": scheme,
            "fold": fold,
            "form": name,
            "form_name": names[name],
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
        }
        if name in fits:
            row.update(fits[name])
        else:
            row["branches"] = scoring.joined(form["branches"])
            for role, frame in (("train", train), ("test", test)):
                for regime, count in regime_counts(form_weight(frame, form)).items():
                    row[f"{role}_rows_{regime}"] = count
        rows.append(row)
    return rows


def schemes(config: dict) -> list[tuple[str, str]]:
    return [
        (HEADLINE_SCHEME, rp.HEADLINE),
        (LEAVE_YEAR_OUT_SCHEME, config["e1"]["leave_year_out"]["scenario"]),
    ]


def scheme_folds(ctx: ei.Context, scheme: str, scenario: str, target: str) -> list[str]:
    if scheme == HEADLINE_SCHEME:
        return ei.headline_folds(ctx, target)
    return ei.scheme_folds(ctx, scenario, target)


def scheme_data(ctx: ei.Context, scheme: str, scenario: str, progress=None) -> dict:
    config = ctx.config
    target = config["e1"]["target"]
    parts, coefficients, counts = [], [], []
    by_learner: dict = {
        learner: {name: [] for name in config["e1"]["comparators"]} for learner in ctx.learners()
    }
    for fold in scheme_folds(ctx, scheme, scenario, target):
        data = ei.load_fold(ctx, ei.fold_unit(ctx, scenario, target, fold))
        (rows,) = data.folds
        found = undefined_counts(data.features, data.ids[GROUP], config)
        assert_defined(found, f"{scheme} fold {fold}")
        train, test = data.features.loc[rows.train], data.features.loc[rows.test]
        fits, predicted = fit_fold(train, data.values.loc[rows.train].to_numpy(), test, config)
        coefficients += coefficient_rows(scheme, fold, fits, train, test, config)
        counts += [
            {"scheme": scheme, "fold": fold, **row}
            for row in found.groupby("form", sort=False)[["rows", "undefined"]]
            .sum()
            .reset_index()
            .to_dict("records")
        ]
        frame = ei.held_out_frame(data, rows.test)
        for name in predicted.columns:
            frame[name] = predicted[name].to_numpy()
        for learner in ctx.learners():
            for name in config["e1"]["comparators"]:
                unit = ei.comparator_unit(ctx, scenario, target, learner, name, fold)
                wide = ei.unit_predictions(
                    ctx, ctx.paths.models_run_dir, unit, frame, scheme == HEADLINE_SCHEME
                )
                by_learner[learner][name].append(wide)
        parts.append(frame)
        if progress is not None:
            progress.step()
    rows = pd.concat(parts, ignore_index=True)
    if rows[sp.ROW_INDEX].duplicated().any():
        raise ei.ExtensionInputError(f"{scheme}: a row is held out more than once")
    models = {
        learner: {name: pd.concat(pieces, ignore_index=True) for name, pieces in sets.items()}
        for learner, sets in by_learner.items()
    }
    return {"rows": rows, "models": models, "coefficients": coefficients, "counts": counts}


def learner_frame(rows: pd.DataFrame, models: dict, config: dict) -> pd.DataFrame:
    frame = rows[[sp.SITE, sp.DATE, GROUP, OBSERVED, *forms(config)]].copy()
    for name, wide in models.items():
        frame[name] = ei.seed_rule_prediction(rows[OBSERVED], wide).to_numpy()
    return frame


def comparison_pairs(config: dict) -> list[tuple[str, str]]:
    return [(model, form) for form in forms(config) for model in config["e1"]["comparators"]]


def skill_pairs(config: dict) -> list[tuple[str, str]]:
    return [(form, config["e1"]["skill_reference"]) for form in forms(config)]


def comparison_record(result: dict) -> dict:
    record = {field: result[field] for field in COMPARISON_FIELDS}
    for field in LIST_FIELDS:
        record[field] = scoring.joined(result[field])
    return record


def statistics(frame: pd.DataFrame, ctx: ei.Context, labels: dict) -> dict[str, list]:
    settings, amendments = ctx.settings(), ctx.inputs["amendments"]
    names = display_names(ctx.config)
    tables: dict[str, list] = {"comparisons": [], "skill": [], "group_scores": []}
    for model, reference in comparison_pairs(ctx.config):
        result = inference.compare(frame, model, reference, settings, amendments)
        tables["comparisons"].append({**labels, **comparison_record(result)})
        scores = result["group_scores"].assign(**labels)
        tables["group_scores"].append(scores)
    for model, reference in skill_pairs(ctx.config):
        summary = metrics.skill_summary(frame, model, reference, settings, amendments)
        tables["skill"].append({**labels, **scoring.flat(summary)})
        tables["group_scores"].append(summary["group_scores"].assign(**labels))
    for key in ("comparisons", "skill"):
        for row in tables[key]:
            row["model_name"] = names[row["model"]]
            row["reference_name"] = names[row["reference"]]
    for scores in tables["group_scores"]:
        scores["model_name"] = scores["model"].map(names)
        scores["reference_name"] = scores["reference"].map(names)
    return tables


def scheme_tables(ctx: ei.Context, scheme: str, data: dict) -> dict[str, pd.DataFrame]:
    target = ctx.config["e1"]["target"]
    found: dict[str, list] = {"comparisons": [], "skill": [], "group_scores": []}
    for learner in ctx.learners():
        frame = learner_frame(data["rows"], data["models"][learner], ctx.config)
        labels = {"target": target, "learner": learner, "scheme": scheme}
        for key, values in statistics(frame, ctx, labels).items():
            found[key] += values
    note = {"note": ctx.config["e1"]["leave_year_out"]["note"]} if scheme != HEADLINE_SCHEME else {}
    return {
        "comparisons": ei.with_status(
            pd.DataFrame(found["comparisons"]).assign(**note), ctx.config
        ),
        "skill": ei.with_status(pd.DataFrame(found["skill"]).assign(**note), ctx.config),
        "group_scores": ei.with_status(
            pd.concat(found["group_scores"], ignore_index=True).assign(**note), ctx.config
        ),
    }


def e1_tables(ctx: ei.Context) -> dict[str, pd.DataFrame]:
    config = ctx.config
    target = config["e1"]["target"]
    found = {}
    every = sum(
        len(scheme_folds(ctx, scheme, scenario, target)) for scheme, scenario in schemes(config)
    )
    coefficients, counts = [], []
    with scoring.Progress("e1 folds", every) as progress:
        for scheme, scenario in schemes(config):
            data = scheme_data(ctx, scheme, scenario, progress)
            found[scheme] = scheme_tables(ctx, scheme, data)
            coefficients += data["coefficients"]
            counts += data["counts"]
    headline, year = found[HEADLINE_SCHEME], found[LEAVE_YEAR_OUT_SCHEME]
    return {
        "counts": ei.with_status(pd.DataFrame(counts).assign(target=target), config),
        "coefficients": ei.with_status(pd.DataFrame(coefficients).assign(target=target), config),
        "comparisons": headline["comparisons"],
        "skill": headline["skill"],
        "group_scores": headline["group_scores"],
        "leave_year_out": year["comparisons"],
        "leave_year_out_skill": year["skill"],
        "leave_year_out_group_scores": year["group_scores"],
    }


def plan_counts(ctx: ei.Context) -> pd.DataFrame:
    inputs, config = ctx.inputs, ctx.config
    settings, amendments = inputs["settings"], inputs["amendments"]
    runner = ctx.runner()
    target = config["e1"]["target"]
    with eg.ExtensionReadGuard(config, runner["forbidden_inputs"], ctx.paths.repo_root):
        with guards.ReadGuard(
            runner["forbidden_inputs"], runner["target_value_columns"], allow_target_values=False
        ):
            tables = rd.load_tables(ctx.sources, inputs)
    universe = tables["universes"][target]
    rows = tables["joined"].loc[universe[sp.ROW_INDEX].to_numpy()]
    patterns = ctx.sources.band["column_patterns"]
    features, _ = ft.feature_table(rows, settings, amendments, patterns)
    common = ft.common_rows(features, list(inputs["registry"].values()), settings)
    full = features.loc[common[ft.FULL_RULE]]
    counts = undefined_counts(full, rows.loc[full.index, GROUP], config)
    names = display_names(config)
    totals = counts.groupby("form", sort=False)[["rows", "undefined"]].sum().reset_index()
    totals.insert(0, "target", target)
    totals.insert(2, "form_name", totals["form"].map(names))
    groups = counts[counts["undefined"] > 0]
    joined = groups.groupby("form")[GROUP].agg(scoring.joined).to_dict()
    totals["groups_with_undefined"] = [joined.get(form, "") for form in totals["form"]]
    return totals.rename(columns={"undefined": "undefined_rows"})


def plan_lines(counts: pd.DataFrame) -> list[str]:
    lines = [
        f"e1 {row['target']} {row['form']} ({row['form_name']}): {row['rows']} Full complete-case "
        f"rows, {row['undefined_rows']} with a used band at or below 0 or B4 + B3 at or below 0"
        + (f" (groups {row['groups_with_undefined']})" if row["groups_with_undefined"] else "")
        for _, row in counts.iterrows()
    ]
    lines.append("e1 plan: band columns only; no target value, no prediction, nothing written")
    return lines
