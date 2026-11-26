import copy
import inspect

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import ext_e1 as e1
from rivwq.validation import ext_inputs as ei
from rivwq.validation import features as ft
from rivwq.validation import inference
from rivwq.validation import runner_models as rm
from rivwq.validation import splits as sp
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from tests import support_extension as sx

CONFIG = sx.config()
FORMS = CONFIG["e1"]["forms"]


def bands(b3, b4, b8a) -> pd.DataFrame:
    return pd.DataFrame({"B3": b3, "B4": b4, "B8A": b8a})


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return sx.shared(tmp_path_factory)


@pytest.fixture(scope="module")
def tables(synthetic):
    return e1.e1_tables(sx.package_context(synthetic))


def test_least_squares_recovers_the_coefficients_exactly():
    rng = np.random.default_rng(1)
    x = np.log10(rng.uniform(0.01, 0.3, 200))
    fit = e1.fit_line(x, 1.7 + 2.3 * x)
    assert fit["intercept"] == pytest.approx(1.7, abs=1e-12)
    assert fit["slope"] == pytest.approx(2.3, abs=1e-12)
    assert fit["rank"] == 2
    matrix = np.column_stack([np.ones(200), x])
    assert fit["condition_number"] == pytest.approx(np.linalg.cond(matrix))


def test_each_form_recovers_its_own_exact_relation():
    rng = np.random.default_rng(2)
    frame = bands(
        rng.uniform(0.01, 0.1, 300), rng.uniform(0.02, 0.2, 300), rng.uniform(0.01, 0.15, 300)
    )
    for name in ("F1", "F2", "F4"):
        x = e1.predictor(frame, FORMS[name])
        fits, _ = e1.fit_fold(frame, -0.4 + 1.9 * x, frame, CONFIG)
        assert fits[name]["intercept"] == pytest.approx(-0.4, abs=1e-10)
        assert fits[name]["slope"] == pytest.approx(1.9, abs=1e-10)


def test_the_design_has_one_pooled_intercept_and_no_station_term():
    matrix = e1.design(np.array([0.1, 0.2, 0.3]))
    assert matrix.shape == (3, 2)
    assert matrix.dtype == np.float64
    assert (matrix[:, 0] == 1.0).all()


def test_f1_and_f2_use_log10_of_their_own_band():
    frame = bands([0.05], [0.1], [0.01])
    assert e1.predictor(frame, FORMS["F1"])[0] == pytest.approx(-1.0)
    assert e1.predictor(frame, FORMS["F2"])[0] == pytest.approx(-2.0)


def test_f4_is_the_closed_form_ndti_and_equals_the_feature_module():
    b3, b4 = np.array([0.02, 0.05, 0.1]), np.array([0.03, 0.04, 0.2])
    expected = (b4 - b3) / (b4 + b3)
    assert np.array_equal(e1.predictor(bands(b3, b4, b4), FORMS["F4"]), expected)
    above = sx.inputs()["settings"]["features"]["optical"]["denominator_valid_above"]
    values, invalid = ft.normalized_difference(pd.Series(b4), pd.Series(b3), above)
    assert np.array_equal(values.to_numpy(), expected) and invalid == 0


def test_f3_weight_is_zero_at_005_one_half_at_006_and_one_at_007():
    weight = e1.blend_weight(np.array([0.0, 0.05, 0.06, 0.07, 0.2]), 0.05, 0.07)
    assert weight[0] == 0.0 and weight[1] == 0.0
    assert weight[2] == pytest.approx(0.5, abs=1e-12)
    assert weight[3] == 1.0 and weight[4] == 1.0
    assert e1.regime_counts(weight) == {"red": 2, "blend": 1, "nir": 2}


def test_f3_blends_in_fnu_and_then_takes_log10():
    value = e1.blend_prediction(np.array([1.0]), np.array([2.0]), np.array([0.5]))
    assert value[0] == pytest.approx(np.log10(55.0))
    assert abs(value[0] - 1.5) > 0.2


def test_f3_blends_the_f1_and_f2_predictions_with_the_config_thresholds():
    rng = np.random.default_rng(3)
    train = bands(
        rng.uniform(0.01, 0.1, 100), rng.uniform(0.01, 0.12, 100), rng.uniform(0.01, 0.1, 100)
    )
    test = bands([0.03, 0.03, 0.03], [0.04, 0.06, 0.09], [0.02, 0.05, 0.08])
    _, predicted = e1.fit_fold(train, rng.normal(1, 0.3, 100), test, CONFIG)
    weight = e1.blend_weight(test["B4"].to_numpy(), 0.05, 0.07)
    expected = e1.blend_prediction(predicted["F1"].to_numpy(), predicted["F2"].to_numpy(), weight)
    assert np.allclose(predicted["F3"].to_numpy(), expected)
    assert predicted["F3"].iloc[0] == pytest.approx(predicted["F1"].iloc[0])
    assert predicted["F3"].iloc[2] == pytest.approx(predicted["F2"].iloc[2])


def test_the_f3_thresholds_equal_the_config_and_are_never_estimated_from_data():
    assert [FORMS["F3"]["lower_reflectance"], FORMS["F3"]["upper_reflectance"]] == [0.05, 0.07]
    rng = np.random.default_rng(4)
    train = bands(
        rng.uniform(0.01, 0.1, 80), rng.uniform(0.01, 0.12, 80), rng.uniform(0.01, 0.1, 80)
    )
    test = bands(
        rng.uniform(0.01, 0.1, 40), rng.uniform(0.01, 0.12, 40), rng.uniform(0.01, 0.1, 40)
    )
    first = e1.coefficient_rows(
        "headline",
        "g",
        e1.fit_fold(train, rng.normal(size=80), test, CONFIG)[0],
        train,
        test,
        CONFIG,
    )
    second = e1.coefficient_rows(
        "headline",
        "g",
        e1.fit_fold(train, rng.normal(size=80) * 9, test, CONFIG)[0],
        train,
        test,
        CONFIG,
    )
    regimes = [key for key in first[2] if key.endswith(("_red", "_blend", "_nir"))]
    assert regimes and all(first[2][key] == second[2][key] for key in regimes)
    moved = copy.deepcopy(CONFIG)
    moved["e1"]["forms"]["F3"].update(lower_reflectance=0.0, upper_reflectance=1.0)
    weight = e1.form_weight(test, moved["e1"]["forms"]["F3"])
    assert np.allclose(weight, test["B4"].to_numpy())
    source = inspect.getsource(e1)
    for word in ("quantile", "minimize", "optimize", "argmin", "percentile"):
        assert word not in source


def test_a_band_at_or_below_zero_stops_the_run_with_counts_and_drops_no_row():
    frame = bands([0.01, 0.02, -0.03, 0.01], [0.0, 0.02, 0.03, 0.04], [0.05, -0.01, 0.02, 0.03])
    groups = pd.Series(["a", "a", "b", "b"], index=frame.index)
    counts = e1.undefined_counts(frame, groups, CONFIG).set_index(["form", sp.CV_GROUP])
    assert counts.loc[("F1", "a"), "undefined"] == 1
    assert counts.loc[("F2", "a"), "undefined"] == 1
    assert counts.loc[("F3", "a"), "undefined"] == 2
    assert counts.loc[("F4", "a"), "undefined"] == 0
    assert counts.loc[("F4", "b"), "undefined"] == 1
    with pytest.raises(e1.UndefinedValueError, match="rows are never dropped"):
        e1.assert_defined(counts.reset_index(), "test fold")
    assert len(frame) == 4


def test_the_seed_rule_averages_squared_errors_not_predictions():
    observed = pd.Series([1.0, 2.0])
    wide = pd.DataFrame({0: [1.5, 2.0], 1: [0.5, 3.0]})
    equivalent = ei.seed_rule_prediction(observed, wide)
    assert ((equivalent - observed) ** 2).tolist() == pytest.approx([0.25, 0.5])
    averaged = (wide.mean(axis=1) - observed) ** 2
    assert averaged.tolist() == pytest.approx([0.0, 0.25])


def test_reflectance_is_dn_divided_by_the_divisor_of_validation_yaml(synthetic):
    ctx = sx.package_context(synthetic)
    unit = ei.fold_unit(ctx, "headline", "turbidity", ei.headline_folds(ctx, "turbidity")[0])
    data = ei.load_fold(ctx, unit)
    site = str(data.ids[sp.SITE].iloc[0])
    files = sorted((synthetic.sources.tidy_dir / site).glob(f"{site}_*.parquet"))
    years = sx.inputs()["settings"]["scope"]
    allowed = range(years["training_first_year"], years["training_last_year"] + 1)
    tidy = pd.concat(pd.read_parquet(path) for path in files if ft.file_year(path) in allowed)
    chosen = data.ids[data.ids[sp.SITE] == site]
    merged = chosen.join(data.features["B4"]).merge(tidy, on="system_index")
    divisor = sx.real_values()["validation"]["reflectance_divisor"]
    assert len(merged) and np.allclose(merged["B4"], merged["B4_median"] / divisor)


def test_every_table_carries_the_status_line(tables):
    for name, frame in tables.items():
        assert (frame["status_line"] == CONFIG["extension"]["status_line"]).all(), name


def test_comparisons_follow_the_config_pairs_and_the_definitions(tables):
    comparisons = tables["comparisons"]
    assert len(comparisons) == 3 * 4 * 2
    assert set(comparisons["model"]) == {"Full", "O", "R"}
    assert set(comparisons["reference"]) == {"F1", "F2", "F3", "F4"}
    names = set(comparisons["reference_name"])
    assert "red/NIR switching blend with Dogliotti 2015 weights" in names
    assert "NDTI index of Lacaux 2007 with our own calibration" in names
    scores = tables["group_scores"]
    for _, row in comparisons.iterrows():
        part = scores[
            (scores["learner"] == row["learner"])
            & (scores["model"] == row["model"])
            & (scores["reference"] == row["reference"])
        ]
        counted = part[part["included"]]
        assert row["mean_delta"] == pytest.approx(counted["delta"].mean())
        assert row["gain"] == pytest.approx(1.0 - np.exp(row["mean_delta"]))
        replicates = inference.group_bootstrap_replicates(
            counted["delta"].to_numpy(), sx.inputs()["settings"]
        )
        lower, upper = inference.percentile_interval(replicates, 0.95)
        assert (row["interval_lower"], row["interval_upper"]) == pytest.approx((lower, upper))
        assert part["delta"].to_numpy() == pytest.approx(
            np.log(part["mse_model"] / part["mse_reference"])
        )


def test_skill_is_each_form_against_r(tables):
    skill = tables["skill"]
    assert len(skill) == 4 * 2
    assert set(skill["reference"]) == {"R"}
    scores = tables["group_scores"]
    for _, row in skill.iterrows():
        part = scores[
            (scores["learner"] == row["learner"])
            & (scores["model"] == row["model"])
            & (scores["reference"] == "R")
        ]
        assert row["macro_skill"] == pytest.approx(part.loc[part["included"], "skill"].mean())


def test_every_held_out_row_is_scored_once_per_pair(tables, synthetic):
    rows = synthetic.values["headline_rows"]["expected_test_rows"]["turbidity"]
    scores = tables["group_scores"]
    for _, part in scores.groupby(["learner", "model", "reference"]):
        assert part["test_rows"].sum() == rows


def test_leave_year_out_is_scored_per_cv_group_with_the_note(tables):
    for name in ("leave_year_out", "leave_year_out_skill", "leave_year_out_group_scores"):
        frame = tables[name]
        assert (frame["note"] == "the learners' hyperparameters saw the held-out year").all()
        assert (frame["scheme"] == "leave_year_out").all()
    groups = tables["leave_year_out_group_scores"][sp.CV_GROUP]
    assert groups.nunique() == 13


def test_coefficients_and_counts_cover_every_fold(tables):
    coefficients = tables["coefficients"]
    assert len(coefficients) == 4 * (13 + 7)
    f3 = coefficients[coefficients["form"] == "F3"]
    assert f3["intercept"].isna().all()
    for role in ("train", "test"):
        total = f3[[f"{role}_rows_red", f"{role}_rows_blend", f"{role}_rows_nir"]].sum(axis=1)
        assert (total == f3[f"{role}_rows"]).all()
    fitted = coefficients[coefficients["form"] != "F3"]
    assert (fitted["rank"] == 2).all()
    assert (tables["counts"]["undefined"] == 0).all()


def rewrite_predictions(synthetic, unit_id: str) -> None:
    folder = sx.unit_dir(synthetic.paths.models_run_dir, unit_id)
    path = folder / "predictions.parquet"
    frame = pd.read_parquet(path)
    frame = frame[frame[sp.ROW_INDEX] != frame[sp.ROW_INDEX].iloc[0]]
    path.write_bytes(rm.parquet_bytes(frame))
    marker_path = folder / sx.runner()["files"]["done_marker"]
    marker = sx.read_json(marker_path)
    marker["files"]["predictions.parquet"] = sha256_bytes(path.read_bytes())
    marker_path.write_bytes(json_bytes(marker))


def test_comparator_rows_must_equal_the_full_rows_of_the_fold(synthetic, tmp_path):
    own = sx.copied(synthetic, tmp_path / "copy")
    ctx = sx.package_context(own)
    fold = ei.headline_folds(ctx, "turbidity")[0]
    unit = ei.comparator_unit(ctx, "headline", "turbidity", "random_forest", "O", fold)
    rewrite_predictions(own, unit.unit_id)
    with pytest.raises(ei.ExtensionInputError, match="missing_keys"):
        e1.scheme_data(ctx, e1.HEADLINE_SCHEME, "headline")
