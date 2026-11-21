import shutil

import numpy as np
import pandas as pd
import pytest

from rivwq.validation import scoring_inputs as sinp
from rivwq.validation import scoring_run
from rivwq.validation.runner_unit import REFIT
from tests import support_runner
from tests import support_scoring as support
from tests import support_scoring_run as run_support

TARGET_VALUE = 777777.0
PREDICTION_VALUE = 987654.321
FORBIDDEN_TEXT = ["777777", "7.77777", "5.8908", "987654", "9.87654", "5.99460"]


def file_listing(root):
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


@pytest.fixture(scope="module")
def distinctive(tmp_path_factory):
    root = tmp_path_factory.mktemp("check_only")
    tables = support_runner.synthetic_tables()
    rng = np.random.default_rng(1)
    tables["modelling"]["value"] = TARGET_VALUE + rng.random(len(tables["modelling"])) / 1000
    sources = support_runner.write_synthetic_sources(root / "sources", tables)
    run_dir = run_support.write_fake_run(root / "run", sources, constant=PREDICTION_VALUE)
    return root, sources, run_dir


def checked_text(run_dir, sources):
    return "\n".join(scoring_run.check_lines(scoring_run.check_run(run_dir, sources)))


def test_check_only_passes_on_the_fake_run_and_writes_nothing(distinctive, capsys):
    root, sources, run_dir = distinctive
    before = file_listing(root)
    summary = scoring_run.check_run(run_dir, sources)
    assert file_listing(root) == before
    assert summary["units_verified"] == 336
    assert summary["prediction_files_checked"] == 336
    targets = {entry["target"]: entry for entry in summary["targets"]}
    assert targets[support.TURBIDITY]["folds"] == 13
    assert targets[support.DO]["folds"] == 11
    assert all(entry["seeds"] == [[0, 1, 2, 3, 4]] for entry in targets.values())
    assert all(entry["model_sets"] == 12 and entry["floors"] == 2 for entry in targets.values())
    lines = scoring_run.check_lines(summary)
    assert lines[0].startswith("git HEAD ")
    assert lines[-1] == "check only: no score computed, no file written"


def test_check_only_never_prints_a_target_or_prediction_value(distinctive, capsys):
    _, sources, run_dir = distinctive
    print(checked_text(run_dir, sources))
    captured = capsys.readouterr()
    printed = captured.out + captured.err
    assert "OK turbidity" in printed and "PROGRESS" in printed
    for text in FORBIDDEN_TEXT:
        assert text not in printed


def test_check_only_stops_on_a_missing_row(distinctive, tmp_path):
    _, sources, fake_run = distinctive
    run_dir = tmp_path / "run"
    shutil.copytree(fake_run, run_dir)
    units = sinp.scored_units(support_runner.plan().units, support.settings())
    unit = next(unit for unit in units if unit.kind == REFIT)
    frame = pd.read_parquet(sinp.predictions_path(run_dir, unit, support.runner()))
    first_key = (frame[sinp.KEY] == frame[sinp.KEY].iloc[0]).all(axis=1)
    rows = frame["row_index"].nunique()
    run_support.write_unit(run_dir, unit, frame[~first_key], test_rows=rows)
    with pytest.raises(sinp.ScoringInputError, match="missing_keys"):
        scoring_run.check_run(run_dir, sources)


def test_check_only_refuses_real_inputs_without_run_real(distinctive):
    _, sources, _ = distinctive
    real_run = scoring_run.CODE_ROOT / "data" / "interim" / "validation_runner" / "runs" / "x"
    with pytest.raises(scoring_run.RealDataError, match="--run-real"):
        scoring_run.check_run(real_run, sources)
