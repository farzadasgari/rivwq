import copy
import math
from pathlib import Path

import pandas as pd

from rivwq.viz import inputs, settings

REAL_ROOT = settings.REPO_ROOT
LEARNERS = ["random_forest", "hist_gradient_boosting"]
TARGETS = ["turbidity", "dissolved_oxygen"]
GROUPS = {
    "turbidity": ["broad", "kansas", "saginaw", "taku"],
    "dissolved_oxygen": ["kansas", "saginaw", "taku"],
}
SETS = ["S", "S_H", "O", "O_S", "Full"]
FLOORS = ["training_mean", "linear_harmonic_regression_on_S"]
CODES = ["a_all_labelled", "b_approved_only", "c_without_four_sites"]
FORMS = ["F1", "F2", "F3", "F4"]
ABLATIONS = [
    "Full_without_visible",
    "Full_without_red_edge",
    "Full_without_nir",
    "Full_without_swir",
    "Full_without_indices",
    "Full_adjacency_check",
]


def gain(delta: float) -> float:
    return 1 - math.exp(delta)


def group_delta(base: float, index: int) -> float:
    return base + 0.1 * (index - 1)


def comparison(target, learner, name, mean_delta, **extra) -> dict:
    model, reference = name.split("_vs_")
    return {
        "target": target,
        "learner": learner,
        "comparison": name,
        "model": model,
        "reference": reference,
        "mean_delta": mean_delta,
        "gain": gain(mean_delta),
        "interval_lower": mean_delta - 0.2,
        "interval_upper": mean_delta + 0.2,
        "confidence_level": 0.95,
        "wins": 3,
        "wins_denominator": 4,
        **extra,
    }


def group_rows(target, learner, model, reference, base, **extra) -> list[dict]:
    return [
        {
            "cv_group": group,
            "test_rows": 100,
            "delta": group_delta(base, index),
            "included": True,
            "model": model,
            "reference": reference,
            "target": target,
            "learner": learner,
            **extra,
        }
        for index, group in enumerate(GROUPS[target])
    ]


def base_delta(target: str, learner: str) -> float:
    return (-1.4 if target == "turbidity" else -0.3) - (0.05 if learner == LEARNERS[1] else 0)


def skill_rows(target, learner, models, **extra) -> list[dict]:
    return [
        {
            "target": target,
            "learner": learner,
            "model": model,
            "reference": "R",
            "macro_skill": 0.1 * index - 0.3,
            "median_group_skill": 0.1 * index - 0.2,
            "wins": 2,
            "wins_denominator": 4,
            "worst_group_group": "taku",
            "worst_group_skill": -1.5,
            **extra,
        }
        for index, model in enumerate(models)
    ]


def headline_tables() -> dict:
    comparisons, folds, skill, seeds, raw = [], [], [], [], []
    for target in TARGETS:
        for learner in LEARNERS:
            delta = base_delta(target, learner)
            comparisons.append(
                comparison(
                    target, learner, "Full_vs_R", delta, role="primary", sign_flip_p_value=0.0001
                )
            )
            comparisons.append(
                comparison(
                    target,
                    learner,
                    "R_vs_S_H",
                    -0.1,
                    role="secondary_no_label",
                    sign_flip_p_value=0.2,
                )
            )
            folds += group_rows(target, learner, "Full", "R", delta)
            skill += skill_rows(target, learner, [*SETS, *FLOORS])
            for seed, value in [("0", delta), ("min", delta - 0.05), ("max", delta + 0.05)]:
                seeds.append(
                    {
                        "seed": seed,
                        "macro_skill": 0.5,
                        "mean_delta": value,
                        "target": target,
                        "learner": learner,
                        "model": "Full",
                        "reference": "R",
                    }
                )
    for group in GROUPS["turbidity"]:
        raw.append(
            {
                "target": "turbidity",
                "learner": "random_forest",
                "model": "Full",
                "cv_group": group,
                "test_rows": 50,
                "rmse": 12.5,
                "mae": 8.0,
                "bias": -1.0,
                "mean_biased_low": True,
                "correction_applied": False,
            }
        )
    return {
        "comparisons.csv": pd.DataFrame(comparisons),
        "fold_scores.csv": pd.DataFrame(folds),
        "skill_summary.csv": pd.DataFrame(skill),
        "seed_spread.csv": pd.DataFrame(seeds),
        "raw_scale_turbidity.csv": pd.DataFrame(raw),
    }


def ladder_tables() -> dict:
    skill, groups, spread = [], [], []
    for target in TARGETS:
        for learner in LEARNERS:
            delta = base_delta(target, learner)
            for scheme, shift in [("rung", 0.02), ("leave_year_out", -0.03)]:
                skill.append(
                    {
                        "target": target,
                        "learner": learner,
                        "scheme": scheme,
                        "split_seed": float("nan"),
                        "role": "main",
                        "model": "Full",
                        "reference": "R",
                        "mean_delta": delta + shift,
                        "gain": gain(delta + shift),
                    }
                )
                groups += group_rows(
                    target,
                    learner,
                    "Full",
                    "R",
                    delta + shift,
                    scheme=scheme,
                    role="main",
                    split_seed=float("nan"),
                )
            for statistic, summary, value in [
                ("mean_delta", "mean", delta - 0.1),
                ("mean_delta", "min", delta - 0.2),
                ("mean_delta", "max", delta),
                ("gain", "mean", gain(delta - 0.1)),
            ]:
                spread.append(
                    {
                        "target": target,
                        "learner": learner,
                        "scheme": "random_5_fold",
                        "model": "Full",
                        "reference": "R",
                        "role": "main",
                        "statistic": statistic,
                        "split_seed_summary": summary,
                        "value": value,
                    }
                )
    return {
        "skill_summary.csv": pd.DataFrame(skill),
        "group_scores.csv": pd.DataFrame(groups),
        "split_seed_spread.csv": pd.DataFrame(spread),
    }


def oot_tables(flip: bool = False) -> dict:
    results, groups, skill, floors = [], [], [], []
    for target in TARGETS:
        for learner in LEARNERS:
            delta = base_delta(target, learner)
            for code in CODES:
                value = -delta if flip and code == CODES[1] and target == TARGETS[1] else delta
                results.append(
                    {
                        **comparison(target, learner, "Full_vs_R", value),
                        "code_name": code,
                        "statistic": "mean_of_included_group_deltas",
                    }
                )
                rows = group_rows(
                    target, learner, "Full", "R", value, comparison="Full_vs_R", code_name=code
                )
                if code == CODES[1]:
                    rows[-1]["included"] = False
                groups += rows
            skill += skill_rows(target, learner, [*SETS, *FLOORS], code_name=CODES[0])
            floors += skill_rows(target, learner, [*SETS, *FLOORS], code_name=CODES[0])[-2:]
    return {
        "results.csv": pd.DataFrame(results),
        "group_scores.csv": pd.DataFrame(groups),
        "skill.csv": pd.DataFrame(skill),
        "floors.csv": pd.DataFrame(floors),
    }


def sensitivity_tables() -> dict:
    rows, deciles, regimes = [], [], []
    for learner in LEARNERS:
        for index, model in enumerate(ABLATIONS):
            value = -0.12 if model == "Full_without_indices" else -0.3 + 0.001 * index
            rows.append(
                {
                    **comparison("dissolved_oxygen", learner, f"{model}_vs_R", value),
                    "scenario": "ablations",
                    "role": "versus_r",
                }
            )
        for decile in range(1, 11):
            deciles.append(
                {
                    "target": "turbidity",
                    "learner": learner,
                    "decile": decile,
                    "edge_lower_fnu": 2.0 * decile,
                    "edge_upper_fnu": 2.0 * decile + 2,
                    "interval": "none",
                    "rows": 50,
                    "log_error_Full": 0.1,
                    "log_error_R": 0.5 if decile != 5 else 0.05,
                    "bias_Full": 0.0,
                    "bias_R": 0.2,
                }
            )
        for side in ("below", "above"):
            regime = {
                "target": "turbidity",
                "learner": learner,
                "side": side,
                "threshold_fnu": 200,
                "rows": 40,
                "groups_with_rows": 3,
            }
            for model, value in (("Full", 0.08), ("R", 1.8)):
                for metric, shift in (("log_error", 0.0), ("bias", -0.5)):
                    regime[f"{metric}_{model}"] = value + shift
                    regime[f"{metric}_{model}_interval_lower"] = value + shift - 0.05
                    regime[f"{metric}_{model}_interval_upper"] = value + shift + 0.05
            regimes.append(regime)
    return {
        "comparisons.csv": pd.DataFrame(rows),
        "regime_deciles.csv": pd.DataFrame(deciles),
        "regimes.csv": pd.DataFrame(regimes),
    }


def e1_tables(best_second: str = "F4") -> dict:
    rows, groups, coefficients = [], [], []
    for learner in LEARNERS:
        for index, form in enumerate(FORMS):
            strongest = "F4" if learner == LEARNERS[0] else best_second
            delta = -0.4 if form == strongest else -1.0 - 0.1 * index
            for model, value in (("Full", delta), ("R", 0.3)):
                rows.append(
                    {
                        **comparison("turbidity", learner, f"{model}_vs_{form}", value),
                        "scheme": "headline",
                    }
                )
                groups += group_rows("turbidity", learner, model, form, value, scheme="headline")
    for group in GROUPS["turbidity"]:
        for form in FORMS:
            coefficients.append(
                {
                    "scheme": "headline",
                    "fold": group,
                    "form": form,
                    "train_rows": 300,
                    "test_rows": 100,
                    "intercept": 0.123456,
                    "slope": 1.98765,
                    "target": "turbidity",
                }
            )
    return {
        "ext_e1_comparisons.csv": pd.DataFrame(rows),
        "ext_e1_group_scores.csv": pd.DataFrame(groups),
        "ext_e1_coefficients.csv": pd.DataFrame(coefficients),
    }


def e2_tables() -> dict:
    rows, groups, descriptors = [], [], []
    for target in TARGETS:
        for learner in LEARNERS:
            for name, value in (("R_D_vs_R", 0.05), ("Full_vs_R_D", -0.9)):
                model, reference = name.split("_vs_")
                rows.append(comparison(target, learner, name, value))
                groups += group_rows(target, learner, model, reference, value)
    for index, group in enumerate(GROUPS["turbidity"]):
        descriptors.append(
            {
                "site_no": 6887500 + index,
                "cv_group": group,
                "log10_drainage_area": 4.2,
                "regulated": index % 2,
                "log10_pixels_across": 1.3,
            }
        )
    return {
        "ext_e2_comparisons.csv": pd.DataFrame(rows),
        "ext_e2_group_scores.csv": pd.DataFrame(groups),
        "ext_e2_descriptors.csv": pd.DataFrame(descriptors),
    }


def e3_tables() -> dict:
    events, scores, summary = [], [], []
    for index, group in enumerate(GROUPS["turbidity"]):
        events.append(
            {
                "target": "turbidity",
                "threshold": 50,
                "unit": "FNU",
                "cv_group": group,
                "test_rows": 100,
                "events": 20 if index else 3,
                "non_events": 80,
                "evaluable": bool(index),
            }
        )
    evaluable = GROUPS["turbidity"][1:]
    for learner in LEARNERS:
        for index, group in enumerate(evaluable):
            for model, hit, far in (("Full", 0.8, 0.1 + 0.3 * (index == 2)), ("R", 0.3, 0.3)):
                scores.append(
                    {
                        "target": "turbidity",
                        "threshold": 50,
                        "learner": learner,
                        "model": model,
                        "cv_group": group,
                        "hit_rate": hit,
                        "false_alarm_ratio": far,
                        "false_alarm_ratio_not_defined_seeds": 0,
                    }
                )
        for metric, first, second, higher, used in (
            ("hit_rate", 0.8, 0.3, 3, 3),
            ("false_alarm_ratio", 0.2, 0.3, 1, 3),
            ("auc", 0.9, 0.7, 3, 3),
        ):
            summary.append(
                {
                    "target": "turbidity",
                    "threshold": 50,
                    "learner": learner,
                    "comparison": "Full_vs_R",
                    "metric": metric,
                    "evaluable_groups": 3,
                    "groups_used": used,
                    "groups_not_defined": 0,
                    "macro_first": first,
                    "macro_second": second,
                    "difference": first - second,
                    "groups_first_higher": higher,
                }
            )
    return {
        "ext_e3_events.csv": pd.DataFrame(events),
        "ext_e3_scores.csv": pd.DataFrame(scores),
        "ext_e3_summary.csv": pd.DataFrame(summary),
    }


def e4_tables() -> dict:
    coverage, width, summary = [], [], []
    for target in TARGETS:
        for learner in LEARNERS:
            for level in (0.8, 0.9):
                for feature_set in ("R", "Full"):
                    for group in GROUPS[target]:
                        coverage.append(
                            {
                                "target": target,
                                "learner": learner,
                                "feature_set": feature_set,
                                "cv_group": group,
                                "level": level,
                                "method": "binned",
                                "test_rows": 100,
                                "coverage": level - 0.02,
                            }
                        )
                    summary.append(
                        {
                            "target": target,
                            "learner": learner,
                            "feature_set": feature_set,
                            "level": level,
                            "method": "binned",
                            "pooled_coverage": level + 0.01,
                        }
                    )
                for group in [*GROUPS[target], "pooled"]:
                    width.append(
                        {
                            "target": target,
                            "learner": learner,
                            "level": level,
                            "method": "binned",
                            "cv_group": group,
                            "width_ratio_Full_over_R": 0.45,
                        }
                    )
    return {
        "ext_e4_coverage.csv": pd.DataFrame(coverage),
        "ext_e4_width.csv": pd.DataFrame(width),
        "ext_e4_summary.csv": pd.DataFrame(summary),
    }


def all_tables(**options) -> dict:
    return {
        "headline": headline_tables(),
        "ladder": ladder_tables(),
        "oot_scoring": oot_tables(options.get("flip", False)),
        "sensitivity": sensitivity_tables(),
        "e1": e1_tables(options.get("best_second", "F4")),
        "e2": e2_tables(),
        "e3": e3_tables(),
        "e4": e4_tables(),
    }


def write_world(root: Path, **options) -> tuple[dict, dict]:
    config = copy.deepcopy(settings.load())
    tables = all_tables(**options)
    for source, files in tables.items():
        folder = root / "frozen" / source
        folder.mkdir(parents=True)
        hashes = {}
        for name, frame in files.items():
            frame.to_csv(folder / name, index=False)
            hashes[name] = inputs.sha256_bytes((folder / name).read_bytes())
        entry = {"dir": f"frozen/{source}"}
        if "list" in config["inputs"][source]:
            listing = "".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items()))
            (folder / "sha256sums.txt").write_text(listing, encoding="utf-8")
            entry |= {
                "list": "sha256sums.txt",
                "list_sha256": inputs.sha256_bytes(listing.encode("utf-8")),
                "files": sorted(hashes),
            }
        else:
            entry["files_sha256"] = hashes
        config["inputs"][source] = entry
    config["m9"]["rule_files"] = {
        "extension": str(REAL_ROOT / "config" / "extension.yaml"),
        "validation": str(REAL_ROOT / "config" / "validation.yaml"),
    }
    config["m7"]["regime_level_file"] = str(REAL_ROOT / "config" / "validation.yaml")
    return config, tables


def guard(root: Path, config: dict) -> inputs.GuardedInputs:
    return inputs.GuardedInputs(config, root)
