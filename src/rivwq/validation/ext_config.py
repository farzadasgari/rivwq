from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from rivwq.validation import amendments as am
from rivwq.validation import scoring
from rivwq.validation import splits as sp

CONFIG_NAME = "config/extension.yaml"
CONFIG_PATH = sp.REPO_ROOT / CONFIG_NAME
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SHA256_PLACEHOLDER = "{sha256}"
LEDGER_FIELDS = ("{tag}", "{package}", "{machine}", "{attempt}")
LEAF = None
PACKAGES = ("e1", "e2", "e3", "e3_oot", "e4", "e4_oot", "e5")
MESSAGE_KEYS = (
    "config",
    "headline_units",
    "splits",
    "complete_case",
    "fold_scores",
    "labels",
    "oot_checksums",
    "oot_ledger",
)
D37 = {
    "tag": "frozen-extension-v1",
    "status_line": (
        "extension analysis, rules written after the headline, ladder, sensitivity and "
        "out-of-time results were read"
    ),
    "out_of_time_run_mode": "out-of-time descriptive, exploratory",
    "targets": ["turbidity", "dissolved_oxygen"],
    "learners": ["random_forest", "hist_gradient_boosting"],
    "learner_seeds": [0, 1, 2, 3, 4],
    "min_rows": 30,
    "bootstrap_resamples": 2000,
    "bootstrap_confidence_level": 0.95,
    "bootstrap_seed": 20261109,
    "bootstrap_unit": "cv_group",
    "reflectance_divisor": 10000,
    "forms": ["F1", "F2", "F3", "F4"],
    "f3_reflectance": [0.05, 0.07],
    "f3_weight_space": "fnu",
    "f4_bands": ["B4", "B3"],
    "turbidity_thresholds": [50, 200],
    "dissolved_oxygen_thresholds": [5.0],
    "min_events": 10,
    "min_non_events": 10,
    "bins": 5,
    "nominal_coverage": [0.8, 0.9],
    "e4_method": "binned_split_conformal",
    "e4_reference": "unbinned_split_conformal",
    "e4_calibration": "nested_refits_a2",
    "e4_sets": ["R", "Full"],
    "descriptors": ["log10_drainage_area", "regulated", "log10_pixels_across"],
    "spearman_without": ["klamath", "taku"],
}
MACHINE_RULES = {
    "e1": ["laptop"],
    "e2": ["laptop"],
    "e3": ["laptop", "pc"],
    "e3_oot": ["pc"],
    "e4": ["laptop"],
    "e4_oot": ["pc"],
    "e5": ["laptop", "pc"],
}
POINTER_NAMES = {
    "validation": (
        "targets",
        "learner_primary",
        "learner_second",
        "learner_seeds",
        "min_rows",
        "bootstrap_resamples",
        "bootstrap_confidence_level",
        "bootstrap_seed",
        "bootstrap_unit",
        "reflectance_divisor",
        "primary_bands",
        "ndti_bands",
        "feature_sets",
        "excluded_features",
        "reference_set",
        "reference_set_absolute",
        "headline_scheme",
        "out_of_time_scenarios",
        "imputation",
    ),
    "models_run": ("run_id", "dir", "plan_hash", "units_total"),
    "headline_rows": ("expected_test_rows", "headline_scoring_dir"),
    "fold_scores": ("file_name",),
    "splits": ("dir",),
    "current_runs": ("gee",),
    "out_of_time": (
        "tag",
        "run_dir",
        "ledger_dir",
        "ledger_name",
        "checksums",
        "test_rows",
        "rating_predictions",
        "unit_predictions",
        "labels_path",
        "labels_sha256",
    ),
    "sites": ("layers",),
    "runner": ("memory_guard",),
}
FORM_BASE = {"name": LEAF, "kind": LEAF, "bands": LEAF}
OUTPUT_SCHEMA = {
    "e1": dict.fromkeys(
        [
            "counts",
            "coefficients",
            "comparisons",
            "skill",
            "group_scores",
            "leave_year_out",
            "leave_year_out_skill",
            "leave_year_out_group_scores",
        ]
    ),
    "e2": dict.fromkeys(["descriptors", "folds", "comparisons", "skill", "group_scores"]),
    "e3": dict.fromkeys(["events", "summary", "scores"]),
    "e3_oot": dict.fromkeys(["events", "summary", "scores"]),
    "e4": dict.fromkeys(["pools", "summary", "coverage", "width"]),
    "e4_oot": dict.fromkeys(["pools", "summary", "coverage", "width"]),
    "e5": dict.fromkeys(["distance", "spearman", "plot_data"]),
    "index": LEAF,
    "provenance": LEAF,
    "checksums": LEAF,
}
SCHEMA = {
    "extension": dict.fromkeys(
        [
            "title",
            "decisions",
            "status_line",
            "out_of_time_run_mode",
            "label_assigned",
            "headline_label_changes",
            "disagreements",
            "out_of_time_test_rerun",
            "out_of_time_used_to_choose",
        ]
    ),
    "release": {
        "tag": LEAF,
        "config_path": LEAF,
        "title_line": LEAF,
        "message_lines": dict.fromkeys(MESSAGE_KEYS),
        "out_of_time_lines": LEAF,
        "files": LEAF,
    },
    "pointers": {
        section: {"file": LEAF, "names": dict.fromkeys(names)}
        for section, names in POINTER_NAMES.items()
    },
    "inputs": dict.fromkeys(
        ["features_dir", "complete_case_pattern", "checksum_list", "gauges", "gauge_id_property"]
    ),
    "common": {
        "targets": LEAF,
        "learners": LEAF,
        "seed_rule": LEAF,
        "delta": LEAF,
        "gain": LEAF,
        "macro_skill": LEAF,
        "interval": dict.fromkeys(["method", "packages", "settings_from", "label"]),
    },
    "packages": {
        "names": LEAF,
        "run_order": LEAF,
        "machines": dict.fromkeys(PACKAGES),
        "refit": LEAF,
        "reads_out_of_time": LEAF,
        "needs_e4_output": LEAF,
    },
    "e1": {
        "target": LEAF,
        "scale": LEAF,
        "wording": LEAF,
        "forms": {
            "F1": dict(FORM_BASE),
            "F2": dict(FORM_BASE),
            "F3": {
                **FORM_BASE,
                **dict.fromkeys(
                    [
                        "branches",
                        "switching_band",
                        "lower_reflectance",
                        "upper_reflectance",
                        "weight",
                        "weight_space",
                        "thresholds_source",
                        "thresholds_tuned",
                        "branch_training_rows",
                        "published_algorithm",
                    ]
                ),
            },
            "F4": {**FORM_BASE, "turbidity_algorithm": LEAF},
        },
        "dropped_forms": {"F5": LEAF},
        "fit": LEAF,
        "intercept": LEAF,
        "station_intercepts": LEAF,
        "weights": LEAF,
        "rows": LEAF,
        "undefined_value_rule": LEAF,
        "comparators": LEAF,
        "skill_reference": LEAF,
        "leave_year_out": dict.fromkeys(["role", "scenario", "group", "note"]),
    },
    "e2": {
        "targets": LEAF,
        "set_name": LEAF,
        "display_name": LEAF,
        "base_set": LEAF,
        "descriptors": {
            "log10_drainage_area": dict.fromkeys(["field", "transform"]),
            "regulated": dict.fromkeys(["field", "transform", "ones", "zeros"]),
            "log10_pixels_across": dict.fromkeys(["field", "transform"]),
        },
        "max_descriptors": LEAF,
        "never_read": LEAF,
        "headline_feature_set": LEAF,
        "new_bayesian_optimization": LEAF,
        "full_plus_descriptors": LEAF,
        "hyperparameters": LEAF,
        "comparisons": dict.fromkeys(["main", "secondary"]),
    },
    "e3": {
        "targets": LEAF,
        "thresholds": {
            target: dict.fromkeys(["values", "unit", "observed_event", "prediction_event"])
            for target in ["turbidity", "dissolved_oxygen"]
        },
        "thresholds_from_data": LEAF,
        "observed_column": LEAF,
        "min_events": LEAF,
        "min_non_events": LEAF,
        "metrics": LEAF,
        "hit_rate": LEAF,
        "false_alarm_ratio": LEAF,
        "auc": LEAF,
        "seeds": LEAF,
        "comparison": LEAF,
        "interval": LEAF,
        "out_of_time": dict.fromkeys(["scenario", "rating_option", "no_rating_rows"]),
    },
    "e4": {
        **dict.fromkeys(
            [
                "targets",
                "sets",
                "scale",
                "method",
                "bins",
                "bin_edges_from",
                "bin_edges",
                "bin_assignment",
                "reference",
                "scale_model",
                "nominal_coverage",
                "quantile",
                "nonconformity",
                "calibration",
                "calibration_rule",
                "coverage_guarantee_claimed",
                "below_nominal_margin",
                "below_nominal_flag",
                "pool_file",
            ]
        ),
        "out_of_time": dict.fromkeys(["scenario", "pool"]),
    },
    "e5": {
        **dict.fromkeys(
            [
                "targets",
                "distance",
                "earth_radius_km",
                "training_stations",
                "held_out_stations",
                "group_distance",
                "correlation",
                "p_value",
                "second_correlation_without",
            ]
        ),
        "rows": {
            name: dict.fromkeys(["model", "reference", "statistic"])
            for name in ["delta_full_vs_r", "skill_r_vs_s"]
        },
    },
    "paths": dict.fromkeys(
        ["real_data_dir", "out_dir", "ledger_dir", "ledger_name", "partial_suffix", "protected"]
    ),
    "refused_reads": dict.fromkeys(["name_markers", "suffixes", "folder_prefixes"]),
    "outputs": OUTPUT_SCHEMA,
    "ledger": dict.fromkeys(["written", "changed_after_writing", "machine_values"]),
    "failure_policy": dict.fromkeys(
        ["deterministic_packages", "void_attempt", "repeat_after_first_table", "resume"]
    ),
    "transfer": dict.fromkeys(["laptop_to_pc", "never_to_laptop"]),
    "workers": dict.fromkeys(["default", "memory_guard_source"]),
}


class ExtensionConfigError(ValueError):
    pass


@dataclass(frozen=True)
class ExtensionPaths:
    repo_root: Path
    config_path: Path
    models_run_dir: Path
    splits_dir: Path
    features_dir: Path
    fold_scores: Path
    labels: Path
    gauges: Path
    oot_run_dir: Path
    oot_ledger: Path
    out_dir: Path
    ledger_dir: Path


def read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return read_yaml(path)


def key_problems(config: dict) -> list[str]:
    if not isinstance(config, dict):
        return ["the extension config is not a mapping"]
    found = am.key_paths(config)
    expected = am.key_paths(SCHEMA)
    problems = [f"unknown key {path}" for path in sorted(found - expected)]
    problems += [f"missing key {path}" for path in sorted(expected - found)]
    return problems


def pointer_values(config: dict, repo_root: Path = sp.REPO_ROOT) -> tuple[dict, list[str]]:
    values, problems = {}, []
    for section, pointer in config["pointers"].items():
        try:
            source = read_yaml(Path(repo_root) / pointer["file"])
        except OSError as error:
            problems.append(f"pointer {section}: {pointer['file']} cannot be read ({error})")
            continue
        found = {}
        for name, key in pointer["names"].items():
            try:
                found[name] = am.resolve(source, key)
            except (KeyError, TypeError):
                problems.append(f"pointer {section}.{name}: {pointer['file']} has no {key}")
        values[section] = found
    return values, problems


def same(name: str, value: object, expected: object) -> list[str]:
    if value != expected:
        return [f"{name}: config {value!r}, expected {expected!r}"]
    return []


def d37_problems(config: dict, values: dict) -> list[str]:
    validation = values.get("validation", {})
    forms = config["e1"]["forms"]
    f3 = forms["F3"]
    e3, e4 = config["e3"], config["e4"]
    checks = [
        ("release tag", config["release"]["tag"], D37["tag"]),
        ("status line", config["extension"]["status_line"], D37["status_line"]),
        (
            "out-of-time run mode",
            config["extension"]["out_of_time_run_mode"],
            D37["out_of_time_run_mode"],
        ),
        ("common targets", config["common"]["targets"], D37["targets"]),
        ("common learners", config["common"]["learners"], D37["learners"]),
        ("learner seeds", validation.get("learner_seeds"), D37["learner_seeds"]),
        ("min rows", validation.get("min_rows"), D37["min_rows"]),
        ("bootstrap resamples", validation.get("bootstrap_resamples"), D37["bootstrap_resamples"]),
        (
            "bootstrap confidence level",
            validation.get("bootstrap_confidence_level"),
            D37["bootstrap_confidence_level"],
        ),
        ("bootstrap seed", validation.get("bootstrap_seed"), D37["bootstrap_seed"]),
        ("bootstrap unit", validation.get("bootstrap_unit"), D37["bootstrap_unit"]),
        ("reflectance divisor", validation.get("reflectance_divisor"), D37["reflectance_divisor"]),
        ("e1 forms", list(forms), D37["forms"]),
        (
            "F3 thresholds",
            [f3["lower_reflectance"], f3["upper_reflectance"]],
            D37["f3_reflectance"],
        ),
        ("F3 weight space", f3["weight_space"], D37["f3_weight_space"]),
        ("F3 thresholds tuned", f3["thresholds_tuned"], False),
        ("F3 published algorithm", f3["published_algorithm"], False),
        ("F4 bands", forms["F4"]["bands"], D37["f4_bands"]),
        ("e3 targets", e3["targets"], D37["targets"]),
        (
            "turbidity thresholds",
            e3["thresholds"]["turbidity"]["values"],
            D37["turbidity_thresholds"],
        ),
        (
            "dissolved oxygen thresholds",
            e3["thresholds"]["dissolved_oxygen"]["values"],
            D37["dissolved_oxygen_thresholds"],
        ),
        ("e3 thresholds from data", e3["thresholds_from_data"], False),
        ("e3 min events", e3["min_events"], D37["min_events"]),
        ("e3 min non-events", e3["min_non_events"], D37["min_non_events"]),
        ("e3 interval", e3["interval"], "none"),
        ("e4 bins", e4["bins"], D37["bins"]),
        ("e4 nominal coverage", e4["nominal_coverage"], D37["nominal_coverage"]),
        ("e4 method", e4["method"], D37["e4_method"]),
        ("e4 reference", e4["reference"], D37["e4_reference"]),
        ("e4 calibration", e4["calibration"], D37["e4_calibration"]),
        ("e4 sets", e4["sets"], D37["e4_sets"]),
        ("e4 scale model", e4["scale_model"], False),
        ("e2 descriptors", list(config["e2"]["descriptors"]), D37["descriptors"]),
        ("e2 full plus descriptors", config["e2"]["full_plus_descriptors"], False),
        ("e2 new optimization", config["e2"]["new_bayesian_optimization"], False),
        (
            "e5 second correlation",
            config["e5"]["second_correlation_without"],
            D37["spearman_without"],
        ),
        ("e5 p-value", config["e5"]["p_value"], False),
        ("machines", config["packages"]["machines"], MACHINE_RULES),
        ("label assigned", config["extension"]["label_assigned"], False),
        ("headline label changes", config["extension"]["headline_label_changes"], False),
    ]
    problems = []
    for name, value, expected in checks:
        problems += same(name, value, expected)
    regulated = config["e2"]["descriptors"]["regulated"]
    if "mixed" not in regulated["zeros"] or "mixed" in regulated["ones"]:
        problems.append("e2 regulated: the mixed class must be coded 0 (D37)")
    return problems


def set_problems(config: dict, sets: list[str]) -> list[str]:
    named = [
        *config["e1"]["comparators"],
        config["e1"]["skill_reference"],
        config["e2"]["base_set"],
        *config["e3"]["comparison"],
        *config["e4"]["sets"],
        *[row[key] for row in config["e5"]["rows"].values() for key in ("model", "reference")],
    ]
    pairs = [*config["e2"]["comparisons"].values()]
    named += [name for pair in pairs for name in pair if name != config["e2"]["set_name"]]
    problems = [
        f"feature set {name} is not in validation.yaml" for name in named if name not in sets
    ]
    if config["e2"]["set_name"] in sets:
        problems.append(f"e2 set name {config['e2']['set_name']} is already a feature set")
    return problems


def package_problems(config: dict) -> list[str]:
    packages = config["packages"]
    names = list(packages["names"])
    problems = same("package names", names, list(PACKAGES))
    problems += same("run order", sorted(packages["run_order"]), sorted(names))
    lists = {
        "refit": packages["refit"],
        "reads_out_of_time": packages["reads_out_of_time"],
        "needs_e4_output": packages["needs_e4_output"],
        "deterministic": config["failure_policy"]["deterministic_packages"],
        "interval": config["common"]["interval"]["packages"],
        "laptop_to_pc": config["transfer"]["laptop_to_pc"],
        "never_to_laptop": config["transfer"]["never_to_laptop"],
    }
    for name, members in lists.items():
        problems += [
            f"{name}: unknown package {member}" for member in members if member not in names
        ]
    deterministic = set(lists["deterministic"])
    refit = set(lists["refit"])
    if deterministic & refit or deterministic | refit != set(names):
        problems.append("refit and deterministic packages must split the package list")
    allowed = set(config["ledger"]["machine_values"])
    for package, machines in packages["machines"].items():
        problems += [
            f"{package}: unknown machine {item}" for item in machines if item not in allowed
        ]
    problems += same("output packages", sorted(set(config["outputs"]) & set(names)), sorted(names))
    return problems


def release_problems(config: dict) -> list[str]:
    release = config["release"]
    problems = same("config path", release["config_path"], CONFIG_NAME)
    for key, template in release["message_lines"].items():
        if template.count(SHA256_PLACEHOLDER) != 1:
            problems.append(f"message line {key} needs exactly one {SHA256_PLACEHOLDER}")
    unknown = sorted(set(release["out_of_time_lines"]) - set(release["message_lines"]))
    problems += [f"out-of-time line {key} is not a message line" for key in unknown]
    files = list(release["files"])
    if len(files) != len(set(files)):
        problems.append("release files repeat a path")
    if CONFIG_NAME not in files:
        problems.append(f"release files miss {CONFIG_NAME}")
    return problems


def source_problems(config: dict, values: dict) -> list[str]:
    validation = values["validation"]
    out_of_time = values["out_of_time"]
    problems = same(
        "learners of validation.yaml",
        config["common"]["learners"],
        [validation["learner_primary"], validation["learner_second"]],
    )
    targets = validation["targets"]
    problems += [
        f"target {name} has no cv_groups in validation.yaml"
        for name in config["common"]["targets"]
        if "cv_groups" not in targets.get(name, {})
    ]
    problems += same("e1 scale", config["e1"]["scale"], targets["turbidity"]["scale"])
    problems += same("e1 target", config["e1"]["target"], "turbidity")
    bands = set(validation["primary_bands"])
    for name, form in config["e1"]["forms"].items():
        problems += [
            f"{name}: band {band} is not a primary band"
            for band in form["bands"]
            if band not in bands
        ]
    problems += same(
        "F4 bands of NDTI", config["e1"]["forms"]["F4"]["bands"], validation["ndti_bands"]
    )
    problems += same(
        "e1 skill reference", config["e1"]["skill_reference"], validation["reference_set"]
    )
    problems += same("e2 base set", config["e2"]["base_set"], validation["reference_set"])
    problems += set_problems(config, list(validation["feature_sets"]))
    problems += same(
        "e3 out-of-time scenario",
        config["e3"]["out_of_time"]["scenario"],
        validation["out_of_time_scenarios"][0],
    )
    problems += same(
        "e4 out-of-time scenario",
        config["e4"]["out_of_time"]["scenario"],
        validation["out_of_time_scenarios"][0],
    )
    problems += same("e3 observed column", config["e3"]["observed_column"], scoring.OBSERVED_RAW)
    problems += same("imputation", validation["imputation"], False)
    if "drainage_area" not in validation["excluded_features"]:
        problems.append("validation.yaml no longer excludes drainage_area; E2 wording must change")
    if not SHA256.match(str(out_of_time["labels_sha256"])):
        problems.append("labels sha256 of out_of_time.yaml is not a sha256")
    labels_dir = str(Path(out_of_time["labels_path"]).parent)
    problems += same("labels folder", labels_dir, values["headline_rows"]["headline_scoring_dir"])
    if not SHA256.match(str(values["models_run"]["plan_hash"])):
        problems.append("models run plan hash is not a sha256")
    gee = values["current_runs"]["gee"]
    problems += same("splits run", Path(values["splits"]["dir"]).name, gee)
    problems += same("features run", Path(config["inputs"]["features_dir"]).name, gee)
    return problems


def path_problems(config: dict) -> list[str]:
    paths = config["paths"]
    problems = []
    for name in ("out_dir", "ledger_dir"):
        inside = [
            folder
            for folder in paths["protected"]
            if Path(paths[name]) == Path(folder) or Path(folder) in Path(paths[name]).parents
        ]
        problems += [
            f"{name} {paths[name]} is inside the protected folder {item}" for item in inside
        ]
    problems += [
        f"ledger name misses {field}"
        for field in LEDGER_FIELDS
        if field not in paths["ledger_name"]
    ]
    if int(config["workers"]["default"]) < 1:
        problems.append("workers default must be at least 1")
    if float(config["e5"]["earth_radius_km"]) <= 0:
        problems.append("earth radius must be positive")
    return problems


def config_problems(config: dict, repo_root: Path = sp.REPO_ROOT) -> list[str]:
    problems = key_problems(config)
    if problems:
        return problems
    values, problems = pointer_values(config, repo_root)
    if problems:
        return problems
    return (
        d37_problems(config, values)
        + source_problems(config, values)
        + package_problems(config)
        + release_problems(config)
        + path_problems(config)
    )


def assert_config(config: dict, repo_root: Path = sp.REPO_ROOT) -> dict:
    problems = config_problems(config, repo_root)
    if problems:
        raise ExtensionConfigError("; ".join(problems))
    values, _ = pointer_values(config, repo_root)
    return values


def oot_ledger_path(values: dict) -> str:
    out_of_time = values["out_of_time"]
    name = out_of_time["ledger_name"].format(tag=out_of_time["tag"])
    return f"{out_of_time['ledger_dir']}/{name}"


def configured_paths(
    repo_root: Path, config: dict, values: dict, out_dir: Path | None = None
) -> ExtensionPaths:
    root = Path(repo_root)
    headline_dir = root / values["headline_rows"]["headline_scoring_dir"]
    return ExtensionPaths(
        root,
        root / CONFIG_NAME,
        root / values["models_run"]["dir"],
        root / values["splits"]["dir"],
        root / config["inputs"]["features_dir"],
        headline_dir / values["fold_scores"]["file_name"],
        root / values["out_of_time"]["labels_path"],
        root / config["inputs"]["gauges"],
        root / values["out_of_time"]["run_dir"],
        root / oot_ledger_path(values),
        Path(out_dir) if out_dir is not None else root / config["paths"]["out_dir"],
        root / config["paths"]["ledger_dir"],
    )


def status_columns(config: dict, out_of_time: bool) -> dict[str, str]:
    columns = {"status_line": config["extension"]["status_line"]}
    if out_of_time:
        columns["run_mode"] = config["extension"]["out_of_time_run_mode"]
    return columns


def allowed_machines(config: dict, package: str) -> list[str]:
    return list(config["packages"]["machines"][package])


def is_refit(config: dict, package: str) -> bool:
    return package in config["packages"]["refit"]


def reads_out_of_time(config: dict, package: str) -> bool:
    return package in config["packages"]["reads_out_of_time"]


def learner_seeds(values: dict) -> list[int]:
    return [int(seed) for seed in values["validation"]["learner_seeds"]]


def workers(config: dict, value: int | None) -> int:
    return int(config["workers"]["default"] if value is None else value)
