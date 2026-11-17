import pandas as pd
import pytest

from rivwq.data_runs import current_run, load_config
from rivwq.validation import budget, splits

RUN = current_run(load_config(), "gee")
SPLITS_DIR = budget.REPO_ROOT / "data" / "interim" / "validation_splits" / RUN
FEATURES_DIR = budget.REPO_ROOT / "data" / "interim" / "validation_features" / RUN

pytestmark = pytest.mark.skipif(
    not (SPLITS_DIR.exists() and FEATURES_DIR.exists()),
    reason="split or complete-case files are not on this machine",
)


@pytest.fixture(scope="module")
def shape() -> pd.DataFrame:
    proposal = budget.load_config()["price"]["fchl_inner_proposal"]
    return budget.real_shape(SPLITS_DIR, FEATURES_DIR, splits.load_config(), proposal)


def test_real_inner_fold_totals_match_d11(shape):
    settings = splits.load_config()
    headline = shape[(shape["design"] == "inner") & (shape["scheme"] == budget.HEADLINE_SCHEME)]
    inner = headline.groupby("target").size().to_dict()
    assert inner == {
        "turbidity": budget.expected_inner_folds(settings, "turbidity"),
        "dissolved_oxygen": budget.expected_inner_folds(settings, "dissolved_oxygen"),
    }
    assert inner == {"turbidity": 156, "dissolved_oxygen": 110}


def test_real_outer_folds_and_inner_folds_per_outer(shape):
    shape = shape[shape["target"] != "fchl"]
    settings = splits.load_config()
    for target in splits.headline_targets(settings):
        groups = settings["targets"][target]["cv_groups"]
        outer = shape[(shape["target"] == target) & (shape["design"] == "outer")]
        inner = shape[(shape["target"] == target) & (shape["design"] == "inner")]
        assert len(outer) == groups
        assert set(inner.groupby("outer_fold").size()) == {groups - 1}


def test_real_complete_case_rows_never_exceed_all_rows(shape):
    known = shape[shape["train_rows_all"].notna()]
    assert (known["train_rows"] <= known["train_rows_all"]).all()
    assert (shape["train_rows"] > 0).all()


def test_real_same_date_exclusion_only_shrinks_training_folds(shape):
    for target in ("turbidity", "dissolved_oxygen"):
        outer = shape[(shape["target"] == target) & (shape["design"] == "outer")]
        same = shape[(shape["target"] == target) & (shape["design"] == "outer_same_date")]
        merged = outer.merge(same, on="fold", suffixes=("", "_same"))
        assert len(merged) == len(outer)
        assert (merged["train_rows_all_same"] <= merged["train_rows_all"]).all()


def test_real_fchl_fold_counts_under_the_proposal(shape):
    fchl = shape[shape["target"] == "fchl"].groupby(["scheme", "design"]).size().to_dict()
    assert fchl == {
        ("fchl_leave_one_station_out", "outer"): 4,
        ("fchl_leave_one_station_out", "inner"): 4 * 3,
        ("fchl_leave_year_out", "outer"): 7,
        ("fchl_leave_year_out", "inner"): 7 * 6,
    }
    inner = shape[(shape["target"] == "fchl") & (shape["design"] == "inner")]
    assert set(inner.groupby("outer_fold").size()) == {3, 6}


def test_benchmark_sizes_bracket_every_real_training_size(shape):
    sizes = budget.load_config()["runs"]["full"]["sizes"]
    assert min(sizes) <= shape["train_rows"].min()
    assert max(sizes) >= shape["train_rows"].max()


def test_real_files_are_read_without_target_values(monkeypatch):
    requested = []
    original = pd.read_parquet

    def recording(path, columns=None, **kwargs):
        requested.append(list(columns))
        return original(path, columns=columns, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", recording)
    proposal = budget.load_config()["price"]["fchl_inner_proposal"]
    budget.real_shape(SPLITS_DIR, FEATURES_DIR, splits.load_config(), proposal)
    allowed = set(budget.SPLIT_COLUMNS) | set(budget.COMPLETE_CASE_GROUP_COLUMNS)
    assert requested
    assert all(set(columns) <= allowed for columns in requested)
