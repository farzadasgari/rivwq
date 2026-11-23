from __future__ import annotations

import re
from pathlib import Path

import yaml

from rivwq.validation import out_of_time_scenarios as scen
from rivwq.validation import splits as sp

CONFIG_NAME = "config/out_of_time.yaml"
CONFIG_PATH = sp.REPO_ROOT / CONFIG_NAME
INPUTS_NAME = "config/out_of_time_inputs.yaml"
SCENARIOS_NAME = scen.CONFIG_NAME
RATING_NAME = "config/rating_baseline.yaml"
SENSITIVITY_NAME = "config/sensitivity_scoring.yaml"
LADDER_SCORING_NAME = "config/ladder_scoring.yaml"
RUNNER_NAME = "config/validation_runner.yaml"
STUDY_NAME = "config/study.yaml"
MODELS_NAME = "config/models.yaml"
VALIDATION_NAME = "config/validation.yaml"
AMENDMENTS_NAME = "config/validation_amendments.yaml"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SEALED_NAME = "overpass_table"
RATING_FILES = ("coefficients_A.csv", "coefficients_B.csv", "station_status.csv")
FINAL = "final"
REHEARSAL = "rehearsal"


class OotConfigError(ValueError):
    pass


def read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_config(path: Path = CONFIG_PATH) -> dict:
    return read_yaml(path)


def sources(repo_root: Path) -> dict:
    names = {
        "validation": VALIDATION_NAME,
        "amendments": AMENDMENTS_NAME,
        "models": MODELS_NAME,
        "runner": RUNNER_NAME,
        "study": STUDY_NAME,
        "sensitivity": SENSITIVITY_NAME,
        "ladder": LADDER_SCORING_NAME,
        "rating": RATING_NAME,
        "inputs": INPUTS_NAME,
        "scenarios": SCENARIOS_NAME,
    }
    return {key: read_yaml(repo_root / name) for key, name in names.items()}


def entry_triples(entries: list[dict]) -> list[tuple[str, str, str]]:
    return [(entry["name"], entry["path"], entry["sha256"]) for entry in entries]


def config_checks(config: dict, found: dict) -> dict[str, tuple]:
    validation, models, runner = found["validation"], found["models"], found["runner"]
    sensitivity, rating, inputs = found["sensitivity"], found["rating"], found["inputs"]
    scenarios_config, amendments = found["scenarios"], found["amendments"]
    learners = validation["learners"]
    scope = validation["scope"]
    boot = validation["bootstrap"]
    rehearsal_mode = rating["modes"]["rehearsal"]
    sealed = config["inputs"]["sealed_table"]
    allowed = inputs["allowed"]
    tag_rule = amendments["agreement_tag"]
    words = config["agreement_tag"]["words"]
    n_targets, n_learners = len(config["targets"]), len(config["learners"])
    return {
        "targets": (config["targets"], models["bo_runs"]["frozen"]["targets"]),
        "learners": (config["learners"], [learners["primary"], learners["second"]]),
        "tag learner": (config["tag_learner"], learners["primary"]),
        "labels learner": (config["labels"]["learner"], learners["primary"]),
        "agreement learner": (config["agreement_tag"]["learner"], learners["primary"]),
        "learner seeds": (config["learner_seeds"], learners["seeds"]),
        "feature sets": (config["feature_sets"], sensitivity["feature_sets"]),
        "feature sets of validation.yaml": (
            config["feature_sets"],
            list(validation["features"]["sets"]),
        ),
        "floors": (config["floors"], runner["floors"]["feature_sets"]),
        "floor names": (list(config["floors"]), learners["floor_references"]),
        "min rows": (config["min_rows"], validation["metrics"]["min_rows_for_macro_average"]),
        "resamples": (config["interval"]["resamples"], boot["resamples"]),
        "confidence level": (config["interval"]["confidence_level"], boot["confidence_level"]),
        "bootstrap seed": (config["interval"]["seed"], boot["seed"]),
        "blocks": (config["interval"]["blocks"], boot["blocks"]["unit"]),
        "out-of-time blocks": (
            config["interval"]["blocks"],
            amendments["out_of_time"]["block_unit"],
        ),
        "interval method": (config["interval"]["method"], amendments["out_of_time"]["bootstrap"]),
        "groups resampled": (
            config["interval"]["groups_resampled"],
            amendments["out_of_time"]["groups_resampled"],
        ),
        "scenario names": (list(config["scenarios"]), validation["out_of_time_scenarios"]),
        "scenario code names": (
            {name: entry["code_name"] for name, entry in config["scenarios"].items()},
            scen.code_names(scenarios_config),
        ),
        "leading scenario": (
            [name for name, entry in config["scenarios"].items() if entry["leads_the_text"]],
            [validation["out_of_time_scenarios"][0]],
        ),
        "frozen rows": (config["frozen_bo"]["rows_used"], sensitivity["frozen_bo"]["rows_used"]),
        "rating rows": (
            config["frozen_bo"]["rows_used"],
            rating["training_rows"]["rows_used_final"],
        ),
        "frozen scenario": (config["frozen_bo"]["scenario"], sensitivity["frozen_bo"]["scenario"]),
        "frozen fold": (config["frozen_bo"]["fold"], runner["frozen_bo_fold"]),
        "models run": (
            [
                config["frozen_bo"]["run_id"],
                config["frozen_bo"]["dir"],
                config["frozen_bo"]["plan_hash"],
            ],
            [
                sensitivity["inputs"]["models_run"]["run_id"],
                sensitivity["inputs"]["models_run"]["dir"],
                sensitivity["inputs"]["models_run"]["plan_hash"],
            ],
        ),
        "model units": (
            config["units"]["model_units"],
            n_targets * n_learners * len(config["feature_sets"]),
        ),
        "frozen units": (config["frozen_bo"]["units"], config["units"]["model_units"]),
        "fits": (
            config["units"]["fits"],
            config["units"]["model_units"] * len(config["learner_seeds"]),
        ),
        "refit seeds": (config["units"]["refit_seeds"], len(config["learner_seeds"])),
        "floor units": (config["units"]["floor_units"], n_targets * len(config["floors"])),
        "training years": (
            [config["training"]["first_year"], config["training"]["last_year"]],
            [scope["training_first_year"], scope["training_last_year"]],
        ),
        "test first date": (
            config["test"]["first_date"],
            found["study"]["dates"]["out_of_time_start"],
        ),
        "test years": (config["test"]["years"], inputs["patterns"]["gee_tidy"]["years"]),
        "first test year": (
            int(config["test"]["first_date"][:4]),
            scope["sealed_first_year"],
        ),
        "labels sha256": (
            config["labels"]["sha256"],
            found["ladder"]["inputs"]["headline_scoring"]["labels_sha256"],
        ),
        "labels path": (
            config["labels"]["path"],
            f"{found['ladder']['inputs']['headline_scoring']['dir']}/"
            f"{found['ladder']['inputs']['headline_scoring']['labels_file']}",
        ),
        "rating wording": (config["rating"]["wording"], rating["rating_baseline"]["wording"]),
        "rating options": (sorted(config["rating"]["options"]), sorted(rating["options"])),
        "rating option roles": (
            {name: role for name, role in config["rating"]["options"].items()},
            {name: entry["role"] for name, entry in rating["options"].items()},
        ),
        "rating final dir": (config["rating"]["final"]["dir"], rating["modes"]["final"]["out_dir"]),
        "rating rehearsal dir": (config["rating"]["rehearsal"]["dir"], rehearsal_mode["out_dir"]),
        "rating display name": (
            config["rating"]["display_name_do_fchl"],
            rating["display_names"]["dissolved_oxygen"]["A"],
        ),
        "rehearsal wording": (
            config["rehearsal"]["wording"],
            rating["rating_baseline"]["rehearsal_wording"],
        ),
        "rehearsal years": (
            [
                config["rehearsal"]["training_first_year"],
                config["rehearsal"]["training_last_year"],
                config["rehearsal"]["pseudo_test_year"],
            ],
            [
                rehearsal_mode["first_year"],
                rehearsal_mode["last_year"],
                rehearsal_mode["pseudo_test_year"],
            ],
        ),
        "sealed entry": (
            (SEALED_NAME, sealed["path"], sealed["sha256"], sealed["rows"]),
            (allowed[0]["name"], allowed[0]["path"], allowed[0]["sha256"], allowed[0]["rows"]),
        ),
        "tidy entries": (
            entry_triples(config["inputs"]["tidy_entries"]),
            entry_triples(allowed[1:]),
        ),
        "plain years": (
            config["inputs"]["plain_usgs_years"],
            inputs["patterns"]["usgs_tidy"]["plain_years"],
        ),
        "hash file": (config["inputs"]["hash_file"], inputs["hash_file"]["path"]),
        "agreement words": (
            sorted(words),
            sorted([tag_rule["confirmed"], tag_rule["not_confirmed"], tag_rule["not_applicable"]]),
        ),
        "release tag not void": (
            config["release"]["tag"] in config["failure_policy"]["void_tags"],
            False,
        ),
        "memory guard": ("memory_guard" in runner, True),
    }


def config_problems(config: dict, repo_root: Path = sp.REPO_ROOT) -> list[str]:
    found = sources(repo_root)
    problems = [
        f"{name}: config {value!r}, source {expected!r}"
        for name, (value, expected) in config_checks(config, found).items()
        if value != expected
    ]
    stations = {entry["path"].split("/")[-2] for entry in config["inputs"]["tidy_entries"]}
    if len(stations) != config["inputs"]["stations"]:
        problems.append(
            f"tidy entries cover {len(stations)} stations, not {config['inputs']['stations']}"
        )
    for entry in [config["inputs"]["sealed_table"], *config["inputs"]["tidy_entries"]]:
        if not SHA256.match(str(entry["sha256"])):
            problems.append(f"{entry['path']}: no valid sha256")
    for mode in (FINAL, REHEARSAL):
        recorded = config["rating"][mode]["sha256"]
        if sorted(recorded) != sorted([*RATING_FILES, "provenance.json"]):
            problems.append(f"rating {mode}: files {sorted(recorded)}")
    return problems


def assert_config(config: dict, repo_root: Path = sp.REPO_ROOT) -> None:
    problems = config_problems(config, repo_root)
    if problems:
        raise OotConfigError("; ".join(problems))


def hash_file_lines(path: Path) -> list[tuple[str, str]]:
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            lines.append((name.strip(), digest))
    return lines


def hash_file_problems(config: dict, path: Path) -> list[str]:
    found = hash_file_lines(path)
    sealed = config["inputs"]["sealed_table"]
    expected = [(sealed["path"], sealed["sha256"])]
    expected += [(entry["path"], entry["sha256"]) for entry in config["inputs"]["tidy_entries"]]
    if found == expected:
        return []
    differ = sorted(set(found) ^ set(expected))
    return [f"{len(differ)} lines differ between {path} and the config, first {differ[:3]}"]


def stations(config: dict) -> list[str]:
    return sorted({entry["path"].split("/")[-2] for entry in config["inputs"]["tidy_entries"]})


def tidy_entries(config: dict, source: str) -> list[dict]:
    return [
        entry
        for entry in config["inputs"]["tidy_entries"]
        if entry["name"].startswith(f"{source}_")
    ]


def scenario_names(config: dict) -> list[str]:
    return list(config["scenarios"])


def rating_dir(config: dict, mode: str) -> str:
    return config["rating"][mode]["dir"]


def workers(config: dict, value: int | None) -> dict[str, int]:
    count = int(config["workers"]["default"] if value is None else value)
    return {name: count for name in [*config["learners"], *config["floors"]]}


def expectations(config: dict) -> dict:
    return {
        "rows_used": dict(config["frozen_bo"]["rows_used"]),
        "rating": {mode: dict(config["rating"][mode]["sha256"]) for mode in (FINAL, REHEARSAL)},
        "labels_sha256": config["labels"]["sha256"],
    }
