import ast

import pytest

from rivwq.validation import inference, label, out_of_time, scoring
from tests import support_ladder_scoring as sls
from tests import support_runner as support

LADDER_FILES = [
    "src/rivwq/validation/ladder_scoring.py",
    "src/rivwq/validation/ladder_conventional.py",
    "src/rivwq/validation/ladder_consistency.py",
    "src/rivwq/validation/ladder_scoring_inputs.py",
    "src/rivwq/validation/ladder_scoring_guards.py",
    "src/rivwq/validation/ladder_scoring_run.py",
    "pipeline/ladder_scoring.py",
]
FORBIDDEN_NAMES = {"gate_b_label", "label_table", "agreement_tag", "sign_flip_p_value", "compare"}
FORBIDDEN_MODULES = {"label", "out_of_time"}


def imported_names(tree: ast.AST) -> set[str]:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.rsplit(".", 1)[-1] for alias in node.names}
        if isinstance(node, ast.ImportFrom):
            names |= {alias.name for alias in node.names}
            names.add((node.module or "").rsplit(".", 1)[-1])
    return names


def attribute_names(tree: ast.AST) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            found.add(node.attr)
        if isinstance(node, ast.Name):
            found.add(node.id)
    return found


@pytest.mark.parametrize("path", LADDER_FILES)
def test_ladder_code_imports_no_label_or_out_of_time_module(path):
    tree = ast.parse((support.REPO_ROOT / path).read_text(encoding="utf-8"))
    assert not imported_names(tree) & FORBIDDEN_MODULES


@pytest.mark.parametrize("path", LADDER_FILES)
def test_ladder_code_names_no_label_tag_or_test_function(path):
    tree = ast.parse((support.REPO_ROOT / path).read_text(encoding="utf-8"))
    assert not attribute_names(tree) & FORBIDDEN_NAMES


def refuse(*args, **kwargs):
    raise AssertionError("the ladder scoring called a label, tag or test function")


def test_ladder_scoring_never_calls_the_label_function(
    model_sources, tmp_path_factory, monkeypatch
):
    runs = sls.shared_runs(tmp_path_factory, model_sources)
    monkeypatch.setattr(label, "gate_b_label", refuse)
    monkeypatch.setattr(scoring, "label_table", refuse)
    monkeypatch.setattr(scoring, "score_target", refuse)
    monkeypatch.setattr(scoring, "score_targets", refuse)
    monkeypatch.setattr(out_of_time, "agreement_tag", refuse)
    monkeypatch.setattr(inference, "sign_flip_p_value", refuse)
    monkeypatch.setattr(inference, "compare", refuse)
    out_dir = tmp_path_factory.mktemp("label_guard") / "out"
    result = sls.score(runs, out_dir)
    assert (out_dir / "inflation.csv").exists()
    for table in result["tables"].values():
        assert not any("label" in column for column in table.columns)
