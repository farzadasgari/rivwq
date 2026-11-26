import copy
import io

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import ext_e2 as e2
from rivwq.validation import ext_inputs as ei
from rivwq.validation import ladder_rung_job as lj
from rivwq.validation import runner_learners as rl
from rivwq.validation import runner_model_data as md
from rivwq.validation import runner_models as rm
from rivwq.validation import splits as sp
from rivwq.validation.runner_jobs import JobRequest
from rivwq.validation.runner_unit import BO, REFIT
from tests import support_extension as sx

CONFIG = sx.config()
LAYER = sx.inputs()["settings"]["scope"]["layer"]
NAMES = ["log10_drainage_area", "regulated", "log10_pixels_across"]
NEVER_READ = {entry.split(".")[-1] for entry in CONFIG["e2"]["never_read"]}


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    return sx.shared(tmp_path_factory)


@pytest.fixture(scope="module")
def prepared(synthetic):
    ctx = sx.package_context(synthetic)
    table = e2.descriptor_table(CONFIG, ctx.values, LAYER)
    planned = e2.plan(ctx)
    return ctx, table, planned, e2.job(ctx, planned, table)


@pytest.fixture(scope="module")
def full_run(prepared, tmp_path_factory):
    ctx, table, planned, job = prepared
    run_dir = tmp_path_factory.mktemp("e2_run") / "e2.partial"
    sx.run_refits(ctx, run_dir, planned["units"], job, 3)
    return e2.e2_tables(ctx, run_dir, planned, table)


def members() -> dict:
    return {str(member["site_no"]): member for member in sx.real_values()["sites"]["layers"][LAYER]}


def test_descriptor_table_follows_sites_yaml():
    table = e2.descriptor_table(CONFIG, sx.real_values(), LAYER).set_index(sp.SITE)
    found = members()
    assert len(table) == 21 == len(found)
    for site, member in found.items():
        row = table.loc[site]
        assert row["log10_drainage_area"] == pytest.approx(np.log10(member["drainage_area_sqmi"]))
        assert row["log10_pixels_across"] == pytest.approx(np.log10(member["pixels_across"]))
        assert row["regulated"] == float(member["strata"]["regulation_class"] == "regulated")
        assert row[sp.CV_GROUP] == member[sp.CV_GROUP]
    assert list(table.columns[1:]) == [
        "log10_drainage_area",
        "log10_drainage_area_source",
        "regulated",
        "regulated_source",
        "log10_pixels_across",
        "log10_pixels_across_source",
    ]


def test_the_mixed_station_is_coded_zero():
    table = e2.descriptor_table(CONFIG, sx.real_values(), LAYER).set_index(sp.SITE)
    assert members()["08069500"]["strata"]["regulation_class"] == "mixed"
    assert table.loc["08069500", "regulated"] == 0.0


class Guarded(dict):
    def __getitem__(self, key):
        if key in NEVER_READ:
            raise AssertionError(f"{key} was read")
        return super().__getitem__(key)


def test_target_derived_fields_are_never_read():
    values = copy.deepcopy(sx.real_values())
    for member in values["sites"]["layers"][LAYER]:
        member["strata"] = Guarded(member["strata"])
    assert len(e2.descriptor_table(CONFIG, values, LAYER)) == 21


def test_an_unknown_class_or_a_non_positive_value_is_refused():
    values = copy.deepcopy(sx.real_values())
    values["sites"]["layers"][LAYER][0]["strata"]["regulation_class"] = "unknown"
    with pytest.raises(e2.DescriptorError, match="neither list"):
        e2.descriptor_table(CONFIG, values, LAYER)
    values = copy.deepcopy(sx.real_values())
    values["sites"]["layers"][LAYER][0]["drainage_area_sqmi"] = 0
    with pytest.raises(e2.DescriptorError, match="positive"):
        e2.descriptor_table(CONFIG, values, LAYER)


def test_descriptors_are_constant_within_each_station(prepared):
    ctx, _, planned, job = prepared
    unit = planned["units"][0]
    data = md.load_unit_data(planned["data_units"][unit.unit_id], ctx.sources, ctx.inputs)
    features = job.features(data)
    assert list(features.columns) == [*ctx.inputs["registry"]["R"].features, *NAMES]
    per_station = features[NAMES].groupby(data.ids[sp.SITE].to_numpy()).nunique()
    assert (per_station == 1).all().all()


def test_the_plan_has_48_units_with_the_headline_r_hyperparameters_of_the_same_fold(prepared):
    ctx, _, planned, _ = prepared
    assert len(planned["units"]) == (13 + 11) * 2
    for unit in planned["units"]:
        source = planned["data_units"][unit.unit_id]
        bo = planned["bo_units"][unit.unit_id]
        assert (source.kind, bo.kind) == (REFIT, BO)
        for item in (source, bo):
            assert (item.target, item.learner, item.fold, item.feature_set) == (
                unit.target,
                unit.learner,
                unit.fold,
                "R",
            )
        assert unit.feature_set == "R_D" and unit.unit_id.startswith("ext_e2__")
        entry = ei.bo_entry(ctx, bo)
        assert entry["path"].endswith(f"{bo.unit_id}/best_hyperparameters.json")


def test_a_changed_hyperparameter_file_is_refused(synthetic, tmp_path):
    own = sx.copied(synthetic, tmp_path / "copy")
    ctx = sx.package_context(own)
    bo = e2.plan(ctx)["bo_units"]
    unit = next(iter(bo.values()))
    entry = ei.bo_entry(ctx, unit)
    sx.flip_last_byte(
        sx.unit_dir(own.paths.models_run_dir, unit.unit_id) / "best_hyperparameters.json"
    )
    with pytest.raises(ei.ExtensionInputError, match="done-marker hash"):
        ei.bo_entry(ctx, unit)
    with pytest.raises(lj.RungSourceError, match="differs from the hash"):
        lj.frozen_hyperparameters(entry, sx.runner()["bo_best_key"])


def test_refit_predictions_equal_a_direct_fit_with_the_same_settings(prepared):
    ctx, _, planned, job = prepared
    unit = planned["units"][1]
    result = job.run(JobRequest(unit, None, tuple(ctx.seeds())))
    frame = pd.read_parquet(io.BytesIO(result.files["predictions.parquet"]))
    data = md.load_unit_data(planned["data_units"][unit.unit_id], ctx.sources, ctx.inputs)
    (fold,) = data.folds
    features = job.features(data)
    params = lj.frozen_hyperparameters(
        job.hyperparameters[unit.unit_id], sx.runner()["bo_best_key"]
    )
    fixed = rm.fixed_parameters(ctx.inputs, unit.learner)
    for seed in ctx.seeds():
        direct = rl.fit_predict(
            unit.learner,
            fixed,
            params[sx.runner()["bo_best_key"]],
            seed,
            features.loc[fold.train],
            data.values.loc[fold.train].to_numpy(),
            features.loc[fold.test],
        )
        found = frame[frame["seed"] == seed].sort_values(sp.ROW_INDEX)["prediction"].to_numpy()
        assert np.array_equal(found, direct)
    assert result.summary["hyperparameters_from"] == planned["bo_units"][unit.unit_id].unit_id
    assert result.summary["test_rows"] == len(fold.test)
    assert result.summary["seeds"] == ctx.seeds()
    assert list(frame.columns) == rm.PREDICTION_COLUMNS


def test_e2_tables_after_a_full_run(full_run, synthetic):
    comparisons = full_run["comparisons"]
    assert len(comparisons) == 2 * 2 * 2
    assert set(zip(comparisons["role"], comparisons["comparison"], strict=True)) == {
        ("main", "R_D_vs_R"),
        ("secondary", "Full_vs_R_D"),
    }
    main = comparisons[comparisons["role"] == "main"]
    assert set(main["model_name"]) == {"R plus site descriptors"}
    assert (main["gain"] == 1.0 - np.exp(main["mean_delta"])).all()
    rows = synthetic.values["headline_rows"]["expected_test_rows"]
    for (target, _, _, _), part in full_run["group_scores"].groupby(
        ["target", "learner", "model", "reference"]
    ):
        assert part["test_rows"].sum() == rows[target]
    folds = full_run["folds"]
    assert len(folds) == 13 + 11
    assert (folds["distinct_training_descriptor_vectors"] <= folds["training_stations"]).all()
    assert len(full_run["descriptors"]) == 21
    for frame in full_run.values():
        assert (frame["status_line"] == CONFIG["extension"]["status_line"]).all()
