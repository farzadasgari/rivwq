import ast
import re

import pytest

from rivwq.validation import rating_baseline as rb
from rivwq.validation import rating_baseline_run as rbr
from rivwq.validation import runner_data as rd
from rivwq.validation import runner_guards as guards
from tests import support_rating_baseline as srb
from tests import support_runner as support

CONFIG = srb.config()
REPO = srb.REPO_ROOT
NEW_FILES = [
    "config/rating_baseline.yaml",
    "src/rivwq/validation/rating_baseline.py",
    "src/rivwq/validation/rating_baseline_run.py",
    "pipeline/rating_baseline.py",
]
RATING_MODULES = NEW_FILES[1:]
WORDS = re.compile(r"\b(pre-?)?" + "regis" + r"tered\b", re.IGNORECASE)


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    return srb.synthetic_sources(tmp_path_factory.mktemp("rating_guard_sources"))


def test_existing_out_dir_is_refused(sources, tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(rbr.OutDirError, match="exists"):
        srb.run(sources, tmp_path, "rehearsal")


def test_out_dir_inside_an_input_is_refused(sources):
    with pytest.raises(rbr.OutDirError, match="overlaps"):
        rbr.run(sources, srb.inputs(), CONFIG, "rehearsal", sources.splits_dir / "x", False)


def test_out_dir_under_raw_data_is_refused(sources):
    target = rbr.sp.RAW_DATA_DIR / "rating_out"
    with pytest.raises(rbr.OutDirError, match="overlaps"):
        rbr.run(sources, srb.inputs(), CONFIG, "rehearsal", target, False)
    assert not target.exists()


def test_unknown_mode_is_refused(sources, tmp_path):
    with pytest.raises(rb.RatingConfigError, match="mode"):
        srb.run(sources, tmp_path, "trial")


def test_real_tables_need_run_real_before_anything_is_read(tmp_path, monkeypatch):
    inputs = srb.inputs()
    sources = rbr.real_sources(REPO, REPO / CONFIG["training_rows"]["splits_dir"], inputs)

    def refuse(*args, **kwargs):
        raise AssertionError("a table was read")

    monkeypatch.setattr(rbr.md, "load_unit_data", refuse)
    with pytest.raises(rbr.RealDataError, match="--run-real"):
        rbr.run(sources, inputs, CONFIG, "final", tmp_path / "out", False)
    with pytest.raises(rbr.RealDataError, match="--run-real"):
        rbr.check_only(sources, inputs, CONFIG, "final", False)
    assert not (tmp_path / "out").exists()


def test_real_run_refuses_an_out_dir_other_than_the_configured_one(tmp_path, monkeypatch):
    inputs = srb.inputs()
    sources = rbr.real_sources(REPO, REPO / CONFIG["training_rows"]["splits_dir"], inputs)
    monkeypatch.setattr(rbr.md, "load_unit_data", lambda *a, **k: pytest.fail("read"))
    with pytest.raises(rbr.OutDirError, match="rating_v1"):
        rbr.run(sources, inputs, CONFIG, "final", tmp_path / "out", True)
    with pytest.raises(rbr.OutDirError, match="rating_rehearsal_v1"):
        rbr.run(sources, inputs, CONFIG, "rehearsal", tmp_path / "out", True)


def test_real_run_refuses_a_splits_dir_other_than_the_configured_one(tmp_path):
    sources = rd.Sources(
        tmp_path / "m.parquet", tmp_path / "c.parquet", tmp_path, tmp_path / "s", {}, None, None
    )
    out = REPO / CONFIG["modes"]["final"]["out_dir"]
    with pytest.raises(rbr.OutDirError, match="splits dir"):
        rbr.assert_configured(REPO, CONFIG, "final", out, sources)


def test_dirty_repository_is_refused(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo")
    (repo / "untracked.txt").write_text("x", encoding="utf-8")
    with pytest.raises(guards.DirtyRepoError):
        rbr.assert_clean(repo)


def test_clean_repository_passes(tmp_path):
    repo = support.tagged_repo(tmp_path / "repo")
    state = rbr.assert_clean(repo)
    assert state["dirty"] is False
    assert len(state["head"]) == 40


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("min_train_rows",), 29, "min train rows"),
        (("x_feature",), "dlogq_24h", "option A"),
        (("harmonics",), ["doy_sin_1", "doy_cos_1"], "harmonics"),
        (("training_rows", "rows_used_final", "fchl"), 1499, "rows used"),
        (("modes", "rehearsal", "last_year"), 2024, "rehearsal years"),
        (("modes", "final", "last_year"), 2025, "final years"),
        (("modes", "final", "check_rows_used"), False, "row checks"),
        (("display_names", "fchl", "A"), "rating curve", "discharge-only"),
        (("training_rows", "splits_dir"), "data/interim/validation_splits/other", "splits dir"),
        (("fit", "rcond"), 1e-10, "rcond"),
        (("targets",), ["turbidity", "dissolved_oxygen"], "targets"),
    ],
)
def test_config_changes_are_reported(path, value, message):
    config = srb.config_copy()
    node = config
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    problems = rbr.config_problems(config, srb.inputs())
    assert any(message in problem for problem in problems), problems
    with pytest.raises(rb.RatingConfigError):
        rbr.assert_config(config, srb.inputs())


def test_new_files_avoid_the_words_registered_and_pre_registered():
    for name in NEW_FILES:
        text = (REPO / name).read_text(encoding="utf-8")
        assert not WORDS.search(text), name


def imported_names(name: str) -> set[str]:
    tree = ast.parse((REPO / name).read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return found


def attribute_names(name: str) -> set[str]:
    tree = ast.parse((REPO / name).read_text(encoding="utf-8"))
    return {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}


def test_rating_code_uses_no_metric_inference_or_label_module():
    for name in RATING_MODULES:
        modules = imported_names(name)
        for banned in ("metrics", "inference", "label", "out_of_time", "sklearn"):
            assert not any(module.endswith(banned) for module in modules), (name, banned)


def test_rating_code_reads_no_reflectance_or_band_column():
    band_pattern = re.compile(r"\bB(1|2|3|4|5|6|7|8|8A|9|11|12)(_median|_mean)?\b")
    for name in RATING_MODULES:
        text = (REPO / name).read_text(encoding="utf-8")
        assert not band_pattern.search(text), name
        assert "optical" not in text, name
        assert "reflectance" not in text.replace("no reflectance", ""), name
    used = set(CONFIG["x_feature"].split()) | set(CONFIG["harmonics"])
    assert used == {"log_q_spec", "doy_sin_1", "doy_cos_1", "doy_sin_2", "doy_cos_2"}
    assert CONFIG["rating_baseline"]["uses_reflectance"] is False


def test_rating_code_calls_no_error_or_score_function():
    banned = {"mean_squared_error", "r2_score", "group_scores", "skill_summary", "compare"}
    for name in RATING_MODULES:
        assert not (attribute_names(name) & banned), name


def test_real_sources_are_the_configured_real_table_paths(tmp_path):
    sources = rbr.real_sources(REPO, tmp_path / "splits", srb.inputs())
    assert (sources.modelling_table, sources.covariates_table) == rbr.md.real_table_paths(REPO)
    assert sources.splits_dir == tmp_path / "splits"
    assert sources.expected_sha256_prefix is not None
