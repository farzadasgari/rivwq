import copy
import re
import shutil

import pytest
import yaml

from rivwq.validation import ext_config as ec
from rivwq.validation import splits as sp

REPO = sp.REPO_ROOT
CONFIG = ec.load_config()
HEX64 = re.compile(r"\b[0-9a-f]{64}\b")
FORBIDDEN_WORD = re.compile(r"\b(pre-?)?" + "regis" + r"tered\b", re.IGNORECASE)
ALLOWED_PHRASE = "not " + "regis" + "tered with an external registry"
OLD_TAG_NAME = "prereg" + "-extension"


def fresh() -> dict:
    return copy.deepcopy(CONFIG)


def problems_after(change) -> list[str]:
    config = fresh()
    change(config)
    return ec.config_problems(config)


def pointer_root(tmp_path, file_name: str, change) -> object:
    for pointer in CONFIG["pointers"].values():
        target = tmp_path / pointer["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / pointer["file"], target)
    path = tmp_path / file_name
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return tmp_path


def test_the_committed_config_passes_every_check():
    assert ec.config_problems(CONFIG) == []
    values = ec.assert_config(CONFIG)
    assert set(values) == set(ec.POINTER_NAMES)


def test_every_pointer_resolves_against_a_real_file():
    values, problems = ec.pointer_values(CONFIG)
    assert problems == []
    for section, names in ec.POINTER_NAMES.items():
        assert (REPO / CONFIG["pointers"][section]["file"]).is_file()
        assert set(values[section]) == set(names)


def test_values_come_from_their_own_files_not_from_this_config():
    values, _ = ec.pointer_values(CONFIG)
    out_of_time = yaml.safe_load((REPO / "config/out_of_time.yaml").read_text(encoding="utf-8"))
    assert values["out_of_time"]["labels_sha256"] == out_of_time["labels"]["sha256"]
    validation = sp.load_config()
    assert values["validation"]["bootstrap_seed"] == validation["bootstrap"]["seed"]
    assert (
        values["validation"]["reflectance_divisor"]
        == (validation["features"]["optical"]["reflectance_divisor"])
    )


def test_no_hash_is_typed_into_the_config():
    text = (REPO / ec.CONFIG_NAME).read_text(encoding="utf-8")
    assert HEX64.findall(text) == []


@pytest.mark.parametrize(
    ("change", "fragment"),
    [
        (lambda c: c["extension"].update(extra=1), "unknown key extension.extra"),
        (lambda c: c["e1"]["forms"].update(F5={"name": "x"}), "unknown key e1.forms.F5"),
        (lambda c: c["e1"].pop("comparators"), "missing key e1.comparators"),
        (lambda c: c["pointers"]["validation"]["names"].update(x="y"), "unknown key pointers"),
        (lambda c: c["outputs"]["e5"].update(plot="x.csv"), "unknown key outputs.e5.plot"),
    ],
)
def test_unknown_and_missing_keys_are_refused(change, fragment):
    problems = problems_after(change)
    assert any(fragment in problem for problem in problems), problems


D37_CHANGES = [
    (lambda c: c["release"].update(tag=OLD_TAG_NAME + "-v1"), "release tag"),
    (lambda c: c["extension"].update(status_line="extension analysis"), "status line"),
    (lambda c: c["extension"].update(out_of_time_run_mode="descriptive"), "run mode"),
    (lambda c: c["e1"]["forms"]["F3"].update(lower_reflectance=0.051), "F3 thresholds"),
    (lambda c: c["e1"]["forms"]["F3"].update(upper_reflectance=0.08), "F3 thresholds"),
    (lambda c: c["e1"]["forms"]["F3"].update(weight_space="log10"), "F3 weight space"),
    (lambda c: c["e1"]["forms"]["F3"].update(thresholds_tuned=True), "F3 thresholds tuned"),
    (lambda c: c["e1"]["forms"]["F4"].update(bands=["B3", "B4"]), "F4 bands"),
    (lambda c: c["e3"]["thresholds"]["turbidity"].update(values=[20, 200]), "turbidity thr"),
    (lambda c: c["e3"]["thresholds"]["dissolved_oxygen"].update(values=[4.0]), "oxygen thr"),
    (lambda c: c["e3"].update(min_events=9), "e3 min events"),
    (lambda c: c["e3"].update(min_non_events=9), "e3 min non-events"),
    (lambda c: c["e3"].update(thresholds_from_data=True), "e3 thresholds from data"),
    (lambda c: c["e3"].update(interval="bootstrap"), "e3 interval"),
    (lambda c: c["e4"].update(bins=4), "e4 bins"),
    (lambda c: c["e4"].update(nominal_coverage=[0.8, 0.95]), "e4 nominal coverage"),
    (lambda c: c["e4"].update(method="normalised_split_conformal"), "e4 method"),
    (lambda c: c["e4"].update(calibration="stored_out_of_fold"), "e4 calibration"),
    (lambda c: c["e4"].update(sets=["R"]), "e4 sets"),
    (lambda c: c["e4"].update(scale_model=True), "e4 scale model"),
    (lambda c: c["e2"]["descriptors"]["regulated"].update(zeros=["free_flowing"]), "mixed"),
    (lambda c: c["e2"].update(full_plus_descriptors=True), "e2 full plus"),
    (lambda c: c["e5"].update(second_correlation_without=["taku"]), "e5 second correlation"),
    (lambda c: c["e5"].update(p_value=True), "e5 p-value"),
    (lambda c: c["packages"]["machines"].update(e1=["laptop", "pc"]), "machines"),
    (lambda c: c["packages"]["machines"].update(e3_oot=["laptop", "pc"]), "machines"),
    (lambda c: c["common"].update(learners=["random_forest"]), "common learners"),
    (lambda c: c["extension"].update(label_assigned=True), "label assigned"),
]


@pytest.mark.parametrize(("change", "fragment"), D37_CHANGES)
def test_every_d37_constant_is_asserted(change, fragment):
    problems = problems_after(change)
    assert problems, fragment
    words = fragment.split()
    assert any(all(word in problem for word in words) for problem in problems), problems


@pytest.mark.parametrize(
    ("file_name", "change", "fragment"),
    [
        (
            "config/validation.yaml",
            lambda d: d["bootstrap"].update(seed=1),
            "bootstrap seed",
        ),
        (
            "config/validation.yaml",
            lambda d: d["bootstrap"].update(resamples=1000),
            "bootstrap resamples",
        ),
        (
            "config/validation.yaml",
            lambda d: d["bootstrap"].update(confidence_level=0.9),
            "bootstrap confidence",
        ),
        (
            "config/validation.yaml",
            lambda d: d["metrics"].update(min_rows_for_macro_average=20),
            "min rows",
        ),
        (
            "config/validation.yaml",
            lambda d: d["features"]["optical"].update(reflectance_divisor=1),
            "reflectance divisor",
        ),
        (
            "config/validation.yaml",
            lambda d: d["learners"].update(seeds=[0, 1, 2]),
            "learner seeds",
        ),
        (
            "config/out_of_time.yaml",
            lambda d: d["labels"].update(sha256="a68dd5f0"),
            "labels sha256",
        ),
        (
            "config/data.yaml",
            lambda d: d["current_runs"].update(gee="gee_other"),
            "splits run",
        ),
    ],
)
def test_values_read_by_pointer_are_checked(tmp_path, file_name, change, fragment):
    root = pointer_root(tmp_path, file_name, change)
    problems = ec.config_problems(fresh(), root)
    assert any(fragment in problem for problem in problems), problems


def test_a_pointer_to_a_missing_key_is_refused(tmp_path):
    config = fresh()
    config["pointers"]["validation"]["names"]["min_rows"] = "metrics.no_such_key"
    problems = ec.config_problems(config)
    assert problems == [
        "pointer validation.min_rows: config/validation.yaml has no metrics.no_such_key"
    ]


def test_a_pointer_to_a_missing_file_is_refused():
    config = fresh()
    config["pointers"]["fold_scores"]["file"] = "config/no_such_file.yaml"
    problems = ec.config_problems(config)
    assert len(problems) == 1 and "config/no_such_file.yaml cannot be read" in problems[0]


def test_package_lists_must_split_into_refit_and_deterministic():
    problems = problems_after(lambda c: c["failure_policy"].update(deterministic_packages=["e1"]))
    assert "refit and deterministic packages must split the package list" in problems


def test_out_dir_inside_a_protected_folder_is_refused():
    problems = problems_after(lambda c: c["paths"].update(out_dir="data/interim/out_of_time/x"))
    assert any("is inside the protected folder data/interim/out_of_time" in p for p in problems)


def test_message_lines_need_one_placeholder_each():
    problems = problems_after(lambda c: c["release"]["message_lines"].update(splits="no value"))
    assert "message line splits needs exactly one {sha256}" in problems


def test_configured_paths_follow_the_pointers():
    values = ec.assert_config(CONFIG)
    paths = ec.configured_paths(REPO, CONFIG, values)
    assert paths.oot_ledger == REPO / "data/interim/out_of_time/ledgers/prereg-oot-v1.json"
    assert paths.oot_run_dir == REPO / "data/interim/out_of_time/oot_v1"
    assert paths.fold_scores == REPO / "data/interim/gate_b_scoring/models_v1/fold_scores.csv"
    assert paths.labels == REPO / "data/interim/gate_b_scoring/models_v1/labels.csv"
    assert paths.models_run_dir == REPO / "data/interim/validation_runner/runs/models_v1"
    assert paths.splits_dir == REPO / "data/interim/validation_splits/gee_20261109"
    assert paths.out_dir == REPO / "data/interim/extension/ext_v1"
    assert paths.ledger_dir == REPO / "data/interim/extension/ledgers"


def test_machine_rules_follow_the_answer_to_q6():
    assert CONFIG["packages"]["machines"] == {
        "e1": ["laptop"],
        "e2": ["laptop"],
        "e3": ["laptop", "pc"],
        "e3_oot": ["pc"],
        "e4": ["laptop"],
        "e4_oot": ["pc"],
        "e5": ["laptop", "pc"],
    }
    assert ec.allowed_machines(CONFIG, "e4_oot") == ["pc"]
    assert CONFIG["ledger"]["machine_values"] == ["laptop", "pc"]


def test_status_columns_name_the_out_of_time_items():
    assert ec.status_columns(CONFIG, out_of_time=False) == {
        "status_line": "extension analysis, rules written after the headline, ladder, "
        "sensitivity and out-of-time results were read"
    }
    assert ec.status_columns(CONFIG, out_of_time=True)["run_mode"] == (
        "out-of-time descriptive, exploratory"
    )


def test_f5_is_dropped_and_f3_is_named_plainly():
    forms = CONFIG["e1"]["forms"]
    assert list(forms) == ["F1", "F2", "F3", "F4"]
    assert "F5" in CONFIG["e1"]["dropped_forms"]
    assert forms["F3"]["name"] == "red/NIR switching blend with Dogliotti 2015 weights"
    assert forms["F3"]["published_algorithm"] is False
    assert forms["F4"]["name"] == "NDTI index of Lacaux 2007 with our own calibration"
    assert forms["F4"]["turbidity_algorithm"] is False


def test_e2_never_reads_target_derived_fields():
    fields = [entry["field"] for entry in CONFIG["e2"]["descriptors"].values()]
    assert fields == ["drainage_area_sqmi", "strata.regulation_class", "pixels_across"]
    assert "strata.turbidity_class" in CONFIG["e2"]["never_read"]
    assert not set(fields) & set(CONFIG["e2"]["never_read"])


def new_files() -> list:
    found = [REPO / ec.CONFIG_NAME, REPO / "pipeline" / "extension.py"]
    found += sorted((REPO / "src" / "rivwq" / "validation").glob("ext_*.py"))
    found += sorted((REPO / "tests").glob("test_ext_*.py"))
    found += sorted((REPO / "tests").glob("support_extension*.py"))
    return found


def test_new_files_avoid_the_forbidden_words_and_the_old_tag_name():
    assert all(path.is_file() for path in new_files())
    for path in new_files():
        text = path.read_text(encoding="utf-8").replace(ALLOWED_PHRASE, "")
        assert not FORBIDDEN_WORD.search(text), path
        assert OLD_TAG_NAME not in text, path


def test_the_e5_tables_are_listed_in_the_reading_order():
    assert list(CONFIG["outputs"]["e5"]) == ["distance", "plot_data", "spearman"]


def test_the_ledger_wording_names_what_the_input_check_parses():
    text = CONFIG["ledger"]["written"]
    assert "before the first prediction file, target value or out-of-time file" in text
    assert "done-marker summaries and row_index columns" in text


def test_the_tag_name_is_frozen_extension_v1():
    assert CONFIG["release"]["tag"] == "frozen-extension-v1"
    assert ec.D37["tag"] == "frozen-extension-v1"
