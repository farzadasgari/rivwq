import ast
import re

import yaml

from rivwq.validation import oot_allow_list as oal
from tests import support_oot_inputs as soi

CONFIG = oal.load_config()
REPO = soi.REPO_ROOT
SEALED_SHA256 = "7bc84db05048f29b5aa0a88089ba82828698221dd8f8575cc9d61a34dcdb75d8"
NEW_FILES = [
    "config/rating_baseline.yaml",
    "config/out_of_time_scenarios.yaml",
    "config/out_of_time_inputs.yaml",
    "src/rivwq/validation/rating_baseline.py",
    "src/rivwq/validation/rating_baseline_run.py",
    "src/rivwq/validation/out_of_time_scenarios.py",
    "src/rivwq/validation/oot_allow_list.py",
    "src/rivwq/validation/oot_sealed_build.py",
    "pipeline/rating_baseline.py",
]
NEW_MODULES = {"rivwq.validation.oot_allow_list", "rivwq.validation.oot_sealed_build"}
OUT_OF_TIME_JOB = {
    "rivwq.validation.oot_ledger",
    "rivwq.validation.oot_test_rows",
    "rivwq.validation.oot_run",
}
OUT_OF_TIME_ENTRY_POINTS = {"out_of_time.py", "out_of_time_scoring.py"}
WORDS = re.compile(r"\b(pre-?)?" + "regis" + r"tered\b", re.IGNORECASE)


def read(name: str) -> dict:
    return yaml.safe_load((REPO / name).read_text(encoding="utf-8"))


def test_overpass_entry_is_the_configured_out_of_time_table_with_the_06e_hash():
    unit = read("config/overpass_unit.yaml")["paths"]
    gee_run = read("config/data.yaml")["current_runs"]["gee"]
    entry = CONFIG["allowed"][0]
    assert entry["name"] == "overpass_table"
    assert entry["path"] == f"{unit['input_root']}/{gee_run}/{unit['sealed_file']}"
    assert entry["sha256"] == SEALED_SHA256
    assert entry["rows"] == 6081


def test_gee_pattern_comes_from_the_band_source_config():
    audit = read("config/gate_table_audit.yaml")
    expected = f"{audit['gee_tidy_dir']}/{{site_no}}/{audit['gee_file_pattern']}"
    assert CONFIG["patterns"]["gee_tidy"]["path"] == expected


def test_usgs_pattern_comes_from_the_matching_and_covariate_configs():
    matching = read("config/matching.yaml")
    covariates = read("config/covariates_overpass.yaml")
    expected = f"{matching['usgs_run_dir']}/tidy/{{site_no}}/{covariates['tidy_file_pattern']}"
    assert CONFIG["patterns"]["usgs_tidy"]["path"] == expected


def test_years_come_from_the_validation_scope():
    scope = read("config/validation.yaml")["scope"]
    assert CONFIG["first_year"] == scope["sealed_first_year"] == 2025
    for name in ("gee_tidy", "usgs_tidy"):
        assert CONFIG["patterns"][name]["years"] == [2025, 2026]
    plain = CONFIG["patterns"]["usgs_tidy"]["plain_years"]
    assert plain == list(range(scope["training_first_year"], scope["training_last_year"] + 1))


def test_patterns_are_never_entries_of_the_allow_list():
    allow = oal.AllowList.from_config(CONFIG, REPO, oal.CONFIG_PATH)
    assert len(allow.entries) == 1 + 84
    assert CONFIG["patterns"]["patterns_are_opened"] is False
    assert all("{" not in str(path) for path in allow.entries)


def test_new_files_avoid_the_words_registered_and_pre_registered():
    for name in NEW_FILES:
        assert not WORDS.search((REPO / name).read_text(encoding="utf-8")), name


def module_name(path) -> str:
    relative = path.relative_to(REPO / "src").with_suffix("")
    return ".".join(relative.parts)


def imports_of(path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return found


def package_modules() -> dict[str, set[str]]:
    return {module_name(path): imports_of(path) for path in sorted((REPO / "src").rglob("*.py"))}


def reachable(start: set[str], graph: dict[str, set[str]]) -> set[str]:
    seen, todo = set(), list(start)
    while todo:
        name = todo.pop()
        if name in seen or name not in graph:
            continue
        seen.add(name)
        todo += list(graph[name])
    return seen


def test_no_existing_entry_point_reaches_the_out_of_time_wrappers():
    graph = package_modules()
    for path in sorted((REPO / "pipeline").glob("*.py")):
        if path.name in OUT_OF_TIME_ENTRY_POINTS:
            continue
        start = {name for name in imports_of(path) if name in graph}
        assert not (reachable(start, graph) & NEW_MODULES), path.name


def test_no_other_package_module_imports_the_wrappers():
    graph = package_modules()
    importers = sorted(
        name
        for name, imports in graph.items()
        if imports & NEW_MODULES and name not in NEW_MODULES | OUT_OF_TIME_JOB
    )
    assert importers == []
