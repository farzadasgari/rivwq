import ast
from pathlib import Path

import pytest

from rivwq.validation import sensitivity_scoring as ss
from rivwq.validation import sensitivity_scoring_run as ssr
from tests import support_runner as support
from tests import support_sensitivity_scoring as sss

MODULES = [
    "src/rivwq/validation/sensitivity_scoring.py",
    "src/rivwq/validation/sensitivity_regimes.py",
    "src/rivwq/validation/sensitivity_fchl.py",
    "src/rivwq/validation/sensitivity_scoring_inputs.py",
    "src/rivwq/validation/sensitivity_scoring_guards.py",
    "src/rivwq/validation/sensitivity_scoring_run.py",
    "pipeline/sensitivity_scoring.py",
]


@pytest.fixture(scope="module")
def runs(model_sources, tmp_path_factory):
    return sss.shared_runs(tmp_path_factory, model_sources)


def test_no_configured_output_is_named_labels_csv():
    assert "labels.csv" not in sss.config()["outputs"].values()
    assert sss.config()["rule_outcome"]["file_named_labels_csv_written"] is False


def test_write_outputs_refuses_an_output_named_labels_csv(tmp_path):
    config = sss.fresh_config()
    config["outputs"]["rule_outcomes"] = "labels.csv"
    tables = {name: None for name in config["outputs"] if name != ssr.PROVENANCE}
    with pytest.raises(ssr.OutDirError, match="labels.csv"):
        ssr.write_outputs(tmp_path / "out", config, tables, {})
    assert not (tmp_path / "out").exists()


def test_the_settings_check_refuses_labels_csv_as_an_output():
    config = sss.fresh_config()
    config["outputs"]["rule_outcomes"] = "labels.csv"
    with pytest.raises(ss.SensitivityConfigError, match="labels.csv"):
        ss.check_settings(config, sss.inputs(), sss.gate_a())


def test_no_module_names_labels_csv_except_the_guard_constant():
    for name in MODULES:
        text = (support.REPO_ROOT / name).read_text(encoding="utf-8")
        tree = ast.parse(text)
        constants = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value == "labels.csv"
        ]
        allowed = 1 if name == MODULES[0] else 0
        assert len(constants) == allowed, name


def files_named(root: Path, name: str) -> list[Path]:
    return sorted(path for path in root.rglob(name) if path.is_file())


def test_a_full_scoring_never_writes_labels_csv_or_into_the_headline_folder(runs, tmp_path_factory):
    headline = Path(runs.config["inputs"]["headline_scoring"]["dir"])
    before = sss.listing(headline)
    labels_before = files_named(runs.root, "labels.csv")
    out_dir, _ = sss.shared_score(runs, tmp_path_factory)
    assert sss.listing(headline) == before
    assert files_named(runs.root, "labels.csv") == labels_before == [runs.labels]
    assert files_named(out_dir, "labels.csv") == []
    assert not any(path.name == "labels.csv" for path in out_dir.iterdir())


def test_an_out_dir_inside_the_headline_scoring_folder_is_refused(runs):
    inside = Path(runs.config["inputs"]["headline_scoring"]["dir"]) / "sensitivity"
    with pytest.raises(ssr.OutDirError, match="overlaps"):
        ssr.check_out_dir(
            inside,
            [*ssr.input_folders(runs.paths(inside), support.REPO_ROOT, runs.config), inside.parent],
            runs.config,
        )
    real = support.REPO_ROOT / sss.config()["inputs"]["headline_scoring"]["dir"] / "x"
    with pytest.raises(ssr.OutDirError, match="overlaps"):
        ssr.check_out_dir(
            real, ssr.input_folders(runs.paths(real), support.REPO_ROOT, sss.config()), sss.config()
        )
