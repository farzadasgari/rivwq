import pytest

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_e1, ext_e2, ext_e5
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import runner_engine as engine
from rivwq.validation import runner_plan as rp
from rivwq.validation import splits as sp
from tests import support_extension as sx

CONFIG = sx.config()
VALUES = sx.real_values()
PATHS = ec.configured_paths(sx.REPO_ROOT, CONFIG, VALUES)
CAVEAT = {"01463500", "040851385", "09180500"}


def needs_real_data():
    missing = [
        path
        for path in (PATHS.models_run_dir, PATHS.splits_dir, PATHS.features_dir)
        if not path.is_dir()
    ]
    if missing:
        pytest.skip(f"real 2018-2024 data not present: {missing}")


def markers_and_summaries(units) -> dict:
    found = {}
    for unit in units:
        folder = engine.unit_directory(PATHS.models_run_dir, sx.runner(), unit.unit_id)
        found[unit.unit_id] = lg.marked_summary(folder, unit.unit_id, sx.runner())
    return found


def summaries(units) -> dict:
    return {unit_id: summary for unit_id, (_, summary) in markers_and_summaries(units).items()}


@pytest.fixture(scope="module")
def groups():
    needs_real_data()
    return ech.needed_units(rp.build_plan(sx.inputs()).units, CONFIG)


@pytest.fixture(scope="module")
def marked(groups):
    return {name: summaries(units) for name, units in groups.items()}


def context() -> ech.Context:
    return ech.Context(PATHS, sx.inputs(), CONFIG, VALUES, run_real=True)


def test_the_needed_unit_counts_on_the_real_plan(groups):
    assert {name: len(units) for name, units in groups.items()} == {
        ech.HEADLINE_REFIT: 122,
        ech.HEADLINE_BO: 96,
        ech.LEAVE_YEAR_OUT: 42,
    }
    counts = ech.package_counts(groups, CONFIG, VALUES)
    assert (counts["e2_units"], counts["e4_units"], counts["e4_inner_folds"]) == (48, 96, 1064)


def test_the_done_markers_list_the_files_the_check_only_hashes(groups):
    listed = {}
    for name, units in groups.items():
        markers = markers_and_summaries(units).values()
        listed[name] = sum(len(marker["files"]) for marker, _ in markers)
    assert listed == {ech.HEADLINE_REFIT: 244, ech.HEADLINE_BO: 288, ech.LEAVE_YEAR_OUT: 84}


def test_summaries_give_the_headline_rows_in_every_set_and_learner(groups, marked):
    found = ech.summary_row_checks(context(), groups, marked)
    assert found["headline_test_rows"] == VALUES["headline_rows"]["expected_test_rows"]
    assert found["headline_test_rows"] == {"dissolved_oxygen": 6317, "turbidity": 6915}


def test_summary_rows_equal_the_split_files_and_the_full_complete_case_rows(groups, marked):
    found = ech.split_row_checks(context(), groups, marked)
    assert found["complete_case_rows"] == {"turbidity": 6915, "dissolved_oxygen": 6317}
    assert (found["headline_folds"], found["inner_folds"], found["year_folds"]) == (24, 1064, 7)


def test_split_and_complete_case_files_match_their_checksum_lists():
    needs_real_data()
    names = list(ech.split_names(CONFIG, sx.inputs()).values())
    assert len(ech.listed_hashes(context(), PATHS.splits_dir, names)) == 5
    cc_names = list(ech.complete_case_names(CONFIG).values())
    assert len(ech.listed_hashes(context(), PATHS.features_dir, cc_names)) == 2


@pytest.mark.parametrize(
    ("target", "folds", "low", "high"),
    [("turbidity", 13, 16, 20), ("dissolved_oxygen", 11, 14, 18)],
)
def test_e5_training_stations_from_the_real_split_files(target, folds, low, high):
    needs_real_data()
    ctx = sx.package_context_at(PATHS, VALUES)
    stations = ext_e5.fold_stations(ctx, target)
    assert stations["fold"].nunique() == folds
    for fold, part in stations.groupby("fold"):
        training = set(part.loc[part["role"] == sp.TRAIN, sp.SITE])
        assert low <= len(training) <= high
        assert not training & CAVEAT
        assert ("15041200" in training) == (fold != "taku")


def test_the_descriptor_table_from_the_real_sites_config():
    table = ext_e2.descriptor_table(CONFIG, VALUES, sx.inputs()["settings"]["scope"]["layer"])
    assert len(table) == 21
    assert table.set_index(sp.SITE).loc["08069500", "regulated"] == 0.0


def test_e1_plan_counts_cover_the_full_rows_of_every_form():
    needs_real_data()
    counts = ext_e1.plan_counts(sx.package_context_at(PATHS, VALUES))
    assert counts["form"].tolist() == ["F1", "F2", "F3", "F4"]
    assert (counts["rows"] == 6915).all()
    assert (counts["undefined_rows"] == 0).all()
