import yaml

from rivwq.validation import features as ft
from rivwq.validation import rating_baseline as rb
from rivwq.validation import rating_baseline_run as rbr
from tests import support_rating_baseline as srb

CONFIG = srb.config()
REPO = srb.REPO_ROOT


def read(name: str) -> dict:
    return yaml.safe_load((REPO / name).read_text(encoding="utf-8"))


def test_config_has_no_problems_against_its_sources():
    assert rbr.config_problems(CONFIG, srb.inputs()) == []


def test_targets_are_the_frozen_bo_targets():
    assert CONFIG["targets"] == read("config/models.yaml")["bo_runs"]["frozen"]["targets"]
    assert CONFIG["targets"] == ["turbidity", "dissolved_oxygen", "fchl"]


def test_rows_used_equal_the_sensitivity_config_frozen_bo_rows():
    rows = read("config/sensitivity_scoring.yaml")["frozen_bo"]["rows_used"]
    assert CONFIG["training_rows"]["rows_used_final"] == rows
    assert rows == {"turbidity": 6915, "dissolved_oxygen": 6317, "fchl": 1500}


def test_min_train_rows_equals_the_validation_min_rows():
    settings = read("config/validation.yaml")
    assert CONFIG["min_train_rows"] == settings["metrics"]["min_rows_for_macro_average"] == 30


def test_x_feature_is_the_discharge_per_area_feature_of_h():
    settings = read("config/validation.yaml")
    covariates = read("config/covariates_overpass.yaml")
    assert CONFIG["x_feature"] in settings["features"]["groups"]["H"]
    assert CONFIG["x_feature"] == covariates["derived"]["log_q_spec"]


def test_harmonics_are_the_four_seasonal_columns_of_the_registry():
    settings = read("config/validation.yaml")
    assert CONFIG["harmonics"] == settings["features"]["groups"]["S"]
    assert CONFIG["harmonics"] == ft.seasonal_names(settings)
    assert len(CONFIG["harmonics"]) == 4


def test_options_are_a_main_and_b_supplement_and_c_unused():
    assert CONFIG["options"]["A"]["role"] == "main"
    assert CONFIG["options"]["B"]["role"] == "supplement"
    assert CONFIG["unused_options"] == ["C"]
    assert len(rb.option_features(CONFIG, "B")) + 1 == 6


def test_years_of_both_modes_come_from_the_validation_scope():
    scope = read("config/validation.yaml")["scope"]
    final, rehearsal = CONFIG["modes"]["final"], CONFIG["modes"]["rehearsal"]
    assert [final["first_year"], final["last_year"]] == [
        scope["training_first_year"],
        scope["training_last_year"],
    ]
    assert final["last_year"] == scope["training_last_year"]
    assert rehearsal["last_year"] == scope["training_last_year"] - 1
    assert rehearsal["pseudo_test_year"] == scope["training_last_year"]


def test_out_dirs_are_fixed_and_differ():
    assert CONFIG["modes"]["final"]["out_dir"] == "data/interim/rating_baseline/rating_v1"
    assert (
        CONFIG["modes"]["rehearsal"]["out_dir"]
        == "data/interim/rating_baseline/rating_rehearsal_v1"
    )


def test_splits_dir_belongs_to_the_current_gee_run():
    current = read("config/data.yaml")["current_runs"]["gee"]
    assert CONFIG["training_rows"]["splits_dir"] == f"data/interim/validation_splits/{current}"


def test_wording_matches_the_d30_sentence_and_the_rehearsal_label():
    assert CONFIG["rating_baseline"]["wording"] == (
        "rating baseline, added after the headline and ladder results were known, "
        "before the out-of-time run"
    )
    assert CONFIG["rating_baseline"]["rehearsal_wording"] == "plumbing test, never reported"
    assert rb.wording(CONFIG, "final") == CONFIG["rating_baseline"]["wording"]
    assert rb.wording(CONFIG, "rehearsal") == "plumbing test, never reported"


def test_display_names_of_do_and_fchl_option_a():
    for target in ("dissolved_oxygen", "fchl"):
        assert CONFIG["display_names"][target]["A"] == "discharge-only per-station regression"
    assert CONFIG["discharge_only_name_targets"] == ["dissolved_oxygen", "fchl"]


def test_column_lists_are_complete_and_ordered():
    assert CONFIG["columns"] == rbr.expected_columns(CONFIG)
    assert "x_range" in CONFIG["columns"]["station_status"]
    assert "condition_number" in CONFIG["columns"]["station_status"]


def test_station_lists_come_from_sites_yaml():
    inputs = srb.inputs()
    counts = {target: len(rbr.station_list(inputs, target)) for target in CONFIG["targets"]}
    assert counts == {"turbidity": 21, "dissolved_oxygen": 19, "fchl": 4}
    assert "01463500" not in rbr.station_list(inputs, "fchl")
