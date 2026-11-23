import ast
import copy
import re
from pathlib import Path

import pytest
import yaml

from rivwq.validation import oot_config as oc
from rivwq.validation import oot_test_rows as otr
from rivwq.validation import out_of_time as oot
from rivwq.validation import out_of_time_scenarios as scen
from tests import support_out_of_time as sot

REPO = sot.REPO_ROOT
CONFIG = oc.load_config()
WORDS = re.compile(r"\b(pre-?)?" + "regis" + r"tered\b", re.IGNORECASE)
ENTRY_POINTS = ["pipeline/out_of_time.py", "pipeline/out_of_time_scoring.py"]
NEW_FILES = [
    "config/out_of_time.yaml",
    "src/rivwq/validation/oot_config.py",
    "src/rivwq/validation/oot_ledger.py",
    "src/rivwq/validation/oot_test_rows.py",
    "src/rivwq/validation/oot_job.py",
    "src/rivwq/validation/oot_run.py",
    "src/rivwq/validation/out_of_time_scoring.py",
    "src/rivwq/validation/out_of_time_scoring_run.py",
    *ENTRY_POINTS,
    "config/out_of_time_inputs.yaml",
    "config/out_of_time_scenarios.yaml",
    "src/rivwq/validation/out_of_time_scenarios.py",
]
CC14A_FILES = [
    "config/rating_baseline.yaml",
    "config/out_of_time_scenarios.yaml",
    "config/out_of_time_inputs.yaml",
    "src/rivwq/validation/rating_baseline.py",
    "src/rivwq/validation/rating_baseline_run.py",
    "src/rivwq/validation/out_of_time_scenarios.py",
    "src/rivwq/validation/oot_allow_list.py",
    "src/rivwq/validation/oot_sealed_build.py",
]
RATING_WORDING = (
    "rating baseline, added after the headline and ladder results were known, "
    "before the out-of-time run"
)


def test_config_has_no_problems_against_its_sources():
    assert oc.config_problems(CONFIG) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (lambda c: c["frozen_bo"]["rows_used"].update(turbidity=1), "frozen rows"),
        (lambda c: c.update(learner_seeds=[0, 1]), "learner seeds"),
        (lambda c: c["labels"].update(sha256="0" * 64), "labels sha256"),
        (lambda c: c["interval"].update(seed=1), "bootstrap seed"),
        (lambda c: c["interval"].update(groups_resampled=True), "groups resampled"),
        (lambda c: c["scenarios"]["approved_only"].update(code_name="b"), "scenario code names"),
        (lambda c: c["rating"].update(wording="other"), "rating wording"),
        (lambda c: c["inputs"]["tidy_entries"][0].update(sha256="1" * 64), "tidy entries"),
        (lambda c: c["failure_policy"]["void_tags"].append("prereg-oot-v1"), "not void"),
        (lambda c: c["test"].update(first_date="2024-01-01"), "test first date"),
    ],
)
def test_each_changed_value_is_reported(change, problem):
    config = copy.deepcopy(CONFIG)
    change(config)
    problems = oc.config_problems(config)
    assert any(problem in item for item in problems), problems
    with pytest.raises(oc.OotConfigError):
        oc.assert_config(config)


def test_tidy_entries_cover_21_stations_with_both_years_and_sources():
    entries = CONFIG["inputs"]["tidy_entries"]
    assert len(entries) == 84
    assert len(oc.stations(CONFIG)) == 21
    assert all(names == [] for names in otr.stations_without_files(CONFIG).values())
    inputs = oc.read_yaml(REPO / oc.INPUTS_NAME)
    assert oc.entry_triples(inputs["allowed"][1:]) == oc.entry_triples(entries)


def test_missing_station_file_is_listed():
    config = copy.deepcopy(CONFIG)
    config["inputs"]["tidy_entries"] = config["inputs"]["tidy_entries"][1:]
    missing = otr.stations_without_files(config)
    assert sum(len(names) for names in missing.values()) == 1


def test_hash_file_equals_the_config():
    path = Path(CONFIG["inputs"]["hash_file"])
    if not path.is_file():
        pytest.skip("the step 5 hash file is not on this computer")
    assert oc.hash_file_problems(CONFIG, path) == []
    assert len(oc.hash_file_lines(path)) == 85


def test_hash_file_difference_is_reported(tmp_path):
    lines = [f"{CONFIG['inputs']['sealed_table']['sha256']}  x.parquet"]
    path = tmp_path / "hashes.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert oc.hash_file_problems(CONFIG, path)


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(REPO / "src").with_suffix("").parts)


def imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return found


def reachable_files() -> set[str]:
    graph = {module_name(path): imports_of(path) for path in (REPO / "src").rglob("*.py")}
    todo = [name for entry in ENTRY_POINTS for name in imports_of(REPO / entry) if name in graph]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen or name not in graph:
            continue
        seen.add(name)
        todo += list(graph[name])
    files = {"src/" + name.replace(".", "/") + ".py" for name in seen}
    return {name for name in files if (REPO / name).is_file()}


def test_release_list_holds_every_module_the_new_entry_points_reach():
    release = set(CONFIG["release"]["files"])
    assert reachable_files() <= release
    assert set(ENTRY_POINTS) <= release


def test_release_list_holds_the_cc14a_rating_and_wrapper_files_and_every_file_exists():
    release = CONFIG["release"]["files"]
    assert set(CC14A_FILES) <= set(release)
    assert len(release) == len(set(release))
    assert all((REPO / name).is_file() for name in release)


def test_release_list_holds_the_configs_that_the_job_reads():
    release = set(CONFIG["release"]["files"])
    names = [oc.CONFIG_NAME, oc.INPUTS_NAME, oc.SCENARIOS_NAME, oc.RATING_NAME]
    names += [oc.SENSITIVITY_NAME, oc.LADDER_SCORING_NAME, oc.RUNNER_NAME, oc.STUDY_NAME]
    assert set(names) <= release


def test_new_and_changed_files_avoid_the_words():
    for name in NEW_FILES:
        assert not WORDS.search((REPO / name).read_text(encoding="utf-8")), name


def test_rating_and_rehearsal_wording():
    assert CONFIG["rating"]["wording"] == RATING_WORDING
    assert CONFIG["rating"]["display_name_do_fchl"] == "discharge-only per-station regression"
    assert CONFIG["rehearsal"]["wording"] == "plumbing test, never reported"
    assert "procedur" in CONFIG["out_of_time"]["single_use"]
    assert CONFIG["out_of_time"]["settings_wording"] == "frozen settings"


def test_tag_message_lines_have_one_value_each():
    values = {key: f"{index:064x}" for index, key in enumerate(CONFIG["release"]["message_lines"])}
    lines = oc_lines(values)
    assert len(lines) == len(set(lines)) == 9
    assert lines[0] == f"config/out_of_time.yaml sha256 {values['config']}"


def oc_lines(values: dict) -> list[str]:
    templates = CONFIG["release"]["message_lines"]
    return [templates[key].format(sha256=values[key]) for key in templates]


def test_scenario_code_names_are_refused_by_the_statistics_until_mapped():
    validation = yaml.safe_load((REPO / "config/validation.yaml").read_text(encoding="utf-8"))
    codes = {entry["code_name"]: None for entry in CONFIG["scenarios"].values()}
    with pytest.raises(oot.ScenarioError):
        oot.out_of_time_by_scenario(codes, "turbidity", validation, sot.inputs()["amendments"])
    mapped = scen.code_names(scen.load_config())
    assert list(mapped) == list(CONFIG["scenarios"]) == validation["out_of_time_scenarios"]


def test_unit_counts_and_workers():
    units = sot.model_units()
    assert len(units) == 42
    assert sum(unit.fits for unit in units) == 186
    assert oc.workers(CONFIG, None) == {
        name: 2 for name in [*CONFIG["learners"], *CONFIG["floors"]]
    }
    assert CONFIG["workers"]["default"] == 2


def test_scoring_reading_order_is_pinned():
    order = [entry["table"] for entry in CONFIG["scoring"]["index"]]
    assert order == [
        "counts",
        "results",
        "agreement",
        "group_scores",
        "skill",
        "floors",
        "secondary",
        "rating_rows",
        "rating",
        "per_station",
        "n_eff",
        "raw_scale_turbidity",
        "spacecraft",
    ]


def test_hash_file_path_is_the_same_in_both_configs():
    inputs = oc.read_yaml(REPO / oc.INPUTS_NAME)
    expected = "/mnt/Workspace/Work/rivwq_CC/oot_inputs/oot_inputs_sha256_20261123.txt"
    assert CONFIG["inputs"]["hash_file"] == inputs["hash_file"]["path"] == expected
