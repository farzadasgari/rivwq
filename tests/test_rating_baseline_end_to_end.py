import hashlib
import json

import pandas as pd
import pytest

from rivwq.validation import rating_baseline_run as rbr
from rivwq.validation import splits as sp
from tests import support_rating_baseline as srb

CONFIG = srb.config()
FORBIDDEN_KEYS = ("rmse", "mae", "r2", "r_squared", "skill", "nse", "residual", "error")


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    return srb.synthetic_sources(tmp_path_factory.mktemp("rating_sources"))


def digests(folder):
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.iterdir())
        if path.name != CONFIG["outputs"]["provenance"]
        and path.name != CONFIG["outputs"]["checksums"]
    }


def test_two_runs_give_identical_coefficient_files(sources, tmp_path):
    srb.run(sources, tmp_path, "rehearsal", "first")
    srb.run(sources, tmp_path, "rehearsal", "second")
    first, second = digests(tmp_path / "first"), digests(tmp_path / "second")
    assert set(first) == {"coefficients_A.csv", "coefficients_B.csv", "station_status.csv"}
    assert first == second


def test_run_writes_every_configured_file_and_a_checksum_list(sources, tmp_path):
    result = srb.run(sources, tmp_path, "rehearsal")
    out = tmp_path / "out"
    outputs = CONFIG["outputs"]
    names = [*outputs["coefficients"].values(), outputs["station_status"], outputs["provenance"]]
    assert sorted(path.name for path in out.iterdir()) == sorted([*names, outputs["checksums"]])
    lines = (out / outputs["checksums"]).read_text(encoding="utf-8").splitlines()
    for line in lines:
        digest, name = line.split("  ")
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == digest
    assert len(lines) == 4
    assert len(result["written"]) == 5


def test_rehearsal_uses_years_up_to_2023_and_labels_everything(sources, tmp_path):
    srb.run(sources, tmp_path, "rehearsal")
    out = tmp_path / "out"
    for name in ("coefficients_A.csv", "coefficients_B.csv", "station_status.csv"):
        frame = pd.read_csv(out / name, dtype=str, keep_default_na=False)
        assert set(frame["mode"]) == {"rehearsal"}
        assert set(frame["wording"]) == {"plumbing test, never reported"}
    record = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert record["wording"] == "plumbing test, never reported"
    assert record["years"] == [2018, 2023]
    assert record["rows_checked_against_frozen_bo"] is False


def test_rehearsal_rows_are_the_full_rows_before_the_pseudo_test_year(sources):
    inputs = srb.inputs()
    for target in CONFIG["targets"]:
        everything, _ = rbr.load_target_rows(sources, inputs, CONFIG, target, "final")
        rehearsal, _ = rbr.load_target_rows(sources, inputs, CONFIG, target, "rehearsal")
        assert everything[sp.YEAR].max() == 2024
        assert rehearsal[sp.YEAR].max() == 2023
        expected = everything[everything[sp.YEAR] <= 2023]
        assert rehearsal["row_index"].tolist() == expected["row_index"].tolist()


def test_training_rows_are_the_frozen_unit_rows_of_the_loader(sources):
    inputs = srb.inputs()
    from rivwq.validation import runner_model_data as md

    for target in CONFIG["targets"]:
        unit = rbr.frozen_unit(inputs, CONFIG, target)
        assert (unit.scenario, unit.feature_set, unit.fold) == ("frozen", "Full", "all")
        data = md.load_unit_data(unit, sources, inputs)
        rows, _ = rbr.load_target_rows(sources, inputs, CONFIG, target, "final")
        assert rows["row_index"].tolist() == sorted(data.rows.tolist())
        assert rows["observed_model_scale"].tolist() == data.values.loc[rows["row_index"]].tolist()


def test_final_mode_refuses_rows_that_differ_from_the_frozen_bo_rows(sources, tmp_path):
    with pytest.raises(rbr.RowCountError, match="frozen BO rows"):
        srb.run(sources, tmp_path, "final")
    assert not (tmp_path / "out").exists()


def test_row_check_passes_only_on_equal_counts_and_only_in_final_mode():
    expected = dict(CONFIG["training_rows"]["rows_used_final"])
    rbr.check_rows_used(expected, CONFIG, "final")
    changed = {**expected, "fchl": expected["fchl"] - 1}
    with pytest.raises(rbr.RowCountError):
        rbr.check_rows_used(changed, CONFIG, "final")
    rbr.check_rows_used(changed, CONFIG, "rehearsal")


def test_provenance_records_git_versions_hashes_and_counts(sources, tmp_path):
    srb.run(sources, tmp_path, "rehearsal")
    record = json.loads((tmp_path / "out" / "provenance.json").read_text(encoding="utf-8"))
    assert len(record["git"]["head"]) == 40
    assert isinstance(record["git"]["dirty"], bool)
    assert set(record["versions"]) == {"python", "numpy", "pandas"}
    assert set(record["config_sha256"]) == set(rbr.HASHED_CONFIGS)
    assert set(record["row_counts"]) == set(CONFIG["targets"])
    assert len(record["inputs"]["modelling_table"]["sha256"]) == 64
    assert record["inputs"]["split_files"]
    for target in CONFIG["targets"]:
        for option in ("A", "B"):
            entry = record["stations"][target][option]
            assert entry["stations"] == len(entry["fitted"]) + len(entry["not_fitted"])
    assert record["computes_error_skill_or_comparison"] is False


def test_no_output_holds_an_error_or_skill_column(sources, tmp_path):
    srb.run(sources, tmp_path, "rehearsal")
    out = tmp_path / "out"
    texts = [(out / name).read_text(encoding="utf-8") for name in ("provenance.json",)]
    headers = [
        (out / name).read_text(encoding="utf-8").splitlines()[0]
        for name in ("coefficients_A.csv", "coefficients_B.csv", "station_status.csv")
    ]
    record_keys = json.dumps(json.loads(texts[0])).lower()
    for word in FORBIDDEN_KEYS:
        assert all(word not in header.split(",") for header in headers), word
    assert '"r2"' not in record_keys
    assert '"skill"' not in record_keys


def test_check_only_prints_counts_and_writes_nothing(sources, tmp_path):
    before = sorted(path.name for path in tmp_path.iterdir())
    lines = rbr.check_only(sources, srb.inputs(), CONFIG, "rehearsal", False)
    assert sorted(path.name for path in tmp_path.iterdir()) == before
    text = "\n".join(lines)
    assert "turbidity:" in text
    assert "with at least 30 rows" in text
    assert "intercept" not in text
    assert "slope" not in text
