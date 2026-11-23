import copy
import json
import stat
from dataclasses import replace

import pytest

from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_config as oc
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_run as orun
from rivwq.validation import runner_guards as guards
from tests import support_out_of_time as sot
from tests import support_runner as support

CONFIG = sot.config()
RUNNER = sot.inputs()["runner"]


class BuilderCalled(AssertionError):
    pass


def refusing_builder(*args, **kwargs):
    raise BuilderCalled("no out-of-time input may be read after a refusal")


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return sot.build(tmp_path_factory.mktemp("oot_guard_base"))


@pytest.fixture
def synthetic(base, tmp_path):
    return sot.copied(base, tmp_path / "copy")


def ledger_of(synthetic) -> object:
    return ol.ledger_path(synthetic.paths, CONFIG)


def refused(synthetic, error, match=None, **values):
    with pytest.raises(error, match=match):
        orun.run(sot.context(synthetic, **values), builder=refusing_builder)
    assert not ledger_of(synthetic).exists()
    assert not synthetic.paths.out_dir.exists()


def test_missing_tag_is_refused_before_any_read(synthetic):
    refused(synthetic, guards.MissingTagError)


def test_lightweight_tag_is_refused(synthetic):
    sot.tag(synthetic, annotated=False)
    refused(synthetic, guards.FrozenFileError, "not an annotated tag")


@pytest.mark.parametrize("key", list(CONFIG["release"]["message_lines"]))
def test_tag_message_value_that_differs_from_now_is_refused(synthetic, key):
    values = dict(sot.current_values(synthetic))
    values[key] = "f" * 64
    sot.tag(synthetic, values)
    refused(synthetic, ol.TagMessageError, key)


def test_tag_message_without_a_line_is_refused(synthetic):
    repo = synthetic.paths.repo_root
    lines = ol.tag_message_lines(CONFIG, sot.current_values(synthetic))[1:]
    support.git(repo, "tag", "-a", CONFIG["release"]["tag"], "-m", "\n".join(["x", "", *lines]))
    refused(synthetic, ol.TagMessageError, "exactly one line")


def test_dirty_tree_is_refused(synthetic):
    sot.tag(synthetic)
    (synthetic.paths.repo_root / "untracked.txt").write_text("x\n", encoding="utf-8")
    refused(synthetic, guards.DirtyRepoError)


def test_head_after_the_tag_is_refused(synthetic):
    sot.tag(synthetic)
    repo = synthetic.paths.repo_root
    (repo / "later.txt").write_text("x\n", encoding="utf-8")
    support.git(repo, "add", "later.txt")
    support.git(repo, "commit", "--quiet", "-m", "later")
    refused(synthetic, ol.HeadNotTaggedError)


def test_existing_out_dir_is_refused(synthetic):
    sot.tag(synthetic)
    synthetic.paths.out_dir.mkdir(parents=True)
    with pytest.raises(ol.OutDirError, match="exists"):
        orun.run(sot.context(synthetic), builder=refusing_builder)
    assert not ledger_of(synthetic).exists()


@pytest.mark.parametrize("inside", ["models_run_dir", "rating_final_dir", "ledger_dir"])
def test_out_dir_overlapping_an_input_folder_is_refused(synthetic, inside):
    sot.tag(synthetic)
    moved = sot.with_out_dir(synthetic, getattr(synthetic.paths, inside) / "out")
    with pytest.raises(ol.OutDirError, match="overlaps"):
        orun.run(sot.context(moved), builder=refusing_builder)
    assert not ledger_of(moved).exists()


def test_changed_out_of_time_file_is_refused_before_the_tag_is_read(synthetic):
    path = synthetic.root / "gee" / sot.soi.SITES[0] / f"{sot.soi.SITES[0]}_2025.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    refused(synthetic, ol.InputHashError)


def test_changed_rating_file_is_refused(synthetic):
    path = synthetic.paths.rating_final_dir / "coefficients_A.csv"
    path.chmod(stat.S_IWUSR | stat.S_IRUSR)
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    refused(synthetic, ol.InputHashError, "rating")


def test_changed_frozen_bo_file_is_refused(synthetic):
    unit = ol.frozen_units(sot.inputs(), CONFIG)[0]
    path = synthetic.paths.models_run_dir / "units" / unit.unit_id / "best_hyperparameters.json"
    path.write_text("{}", encoding="utf-8")
    refused(synthetic, ol.FrozenBoError)


def test_config_problem_is_refused_first(synthetic):
    config = copy.deepcopy(CONFIG)
    config["interval"]["seed"] = 1
    synthetic.paths.out_dir.mkdir(parents=True)
    with pytest.raises(oc.OotConfigError):
        orun.run(sot.context(synthetic, config=config), builder=refusing_builder)


def test_real_data_without_run_real_is_refused_first(synthetic):
    real = replace(synthetic.sources, splits_dir=sot.REPO_ROOT / "data" / "x")
    with pytest.raises(ol.RealDataError, match="--run-real"):
        orun.run(sot.context(synthetic, sources=real), builder=refusing_builder)


def test_real_data_needs_the_configured_paths(synthetic):
    real = replace(synthetic.sources, splits_dir=sot.REPO_ROOT / "data" / "x")
    with pytest.raises(ol.OutDirError, match="configured paths"):
        orun.run(sot.context(synthetic, sources=real, run_real=True), builder=refusing_builder)


def test_order_of_checks(synthetic, monkeypatch):
    sot.tag(synthetic)
    seen = []

    def recorder(module, name, label):
        original = getattr(module, name)

        def wrapped(*args, **kwargs):
            seen.append(label)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapped)

    recorder(orun, "assert_real_allowed", "mode")
    recorder(orun.oc, "assert_config", "config")
    recorder(orun.ol, "check_allowed_hashes", "inputs")
    recorder(orun.ol, "frozen_bo_check", "frozen")
    recorder(orun.ol, "rating_hashes", "rating")
    recorder(orun.ol, "assert_tag", "tag")
    recorder(orun.ol, "assert_clean_at_tag", "clean")
    recorder(orun.ol, "assert_out_dir_free", "out dir")
    recorder(orun.ol, "assert_failure_policy", "failure policy")
    recorder(orun.ol, "write_ledger", "ledger")
    recorder(orun.ol, "permit", "permit")

    def stopping_builder(*args, **kwargs):
        seen.append("read")
        raise BuilderCalled("stop after the order is known")

    with pytest.raises(BuilderCalled):
        orun.run(sot.context(synthetic), builder=stopping_builder)
    expected = ["mode", "config", "inputs", "frozen", "rating", "tag", "clean", "out dir"]
    assert seen == [*expected, "failure policy", "ledger", "permit", "read"]


def test_ledger_is_written_read_only_before_the_permit_and_the_first_read(synthetic):
    sot.tag(synthetic)
    found = {}

    def checking_builder(paths, config, inputs, permit):
        ledger = ol.ledger_path(paths, config)
        found["mode"] = stat.S_IMODE(ledger.stat().st_mode)
        ol.allow_list(paths).check_permit(permit)
        found["record"] = json.loads(ledger.read_text(encoding="utf-8"))
        raise BuilderCalled("stop")

    with pytest.raises(BuilderCalled):
        orun.run(sot.context(synthetic), builder=checking_builder)
    assert found["mode"] == ol.READ_ONLY
    assert found["record"]["tag"] == CONFIG["release"]["tag"]
    assert found["record"]["values"] == sot.current_values(synthetic)
    assert found["record"]["git_dirty"] is False


def test_failed_run_before_any_prediction_file_is_void(synthetic):
    sot.tag(synthetic)
    with pytest.raises(BuilderCalled):
        orun.run(sot.context(synthetic), builder=refusing_builder)
    assert ledger_of(synthetic).exists()
    assert ol.prediction_files(synthetic.paths.out_dir, RUNNER, CONFIG) == []
    with pytest.raises(ol.LedgerError, match="second run"):
        orun.run(sot.context(sot.with_out_dir(synthetic, synthetic.root / "out" / "again")))
    synthetic.paths.out_dir.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ol.LedgerError, match="manifest"):
        orun.run(sot.context(synthetic), resume=True)


def write_other_ledger(synthetic, tag: str, out_dir: str) -> None:
    path = ol.ledger_path(synthetic.paths, CONFIG, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"tag": tag, "out_dir": out_dir}), encoding="utf-8")


def test_failure_policy_for_runs_at_other_tags(synthetic):
    write_other_ledger(synthetic, "prereg-oot-v0", "out/old")
    with pytest.raises(ol.FailurePolicyError, match="not listed as void"):
        ol.assert_failure_policy(synthetic.paths, CONFIG, RUNNER)
    config = copy.deepcopy(CONFIG)
    config["failure_policy"]["void_tags"] = ["prereg-oot-v0"]
    ol.assert_failure_policy(synthetic.paths, config, RUNNER)
    unit_dir = synthetic.paths.repo_root / "out" / "old" / "units" / "u"
    unit_dir.mkdir(parents=True)
    (unit_dir / "predictions.parquet").write_bytes(b"x")
    with pytest.raises(ol.FailurePolicyError, match="no repeat"):
        ol.assert_failure_policy(synthetic.paths, config, RUNNER)


def test_permit_needs_the_ledger_and_the_ledger_is_written_once(tmp_path):
    paths = replace(ol.RunPaths(*[tmp_path] * 14), ledger_dir=tmp_path / "l")
    with pytest.raises(ol.LedgerError, match="only after"):
        ol.permit(paths, CONFIG, "0" * 64)
    path = ol.ledger_path(paths, CONFIG)
    digest = ol.write_ledger(path, {"a": 1})
    assert digest == sot.sha256(path)
    with pytest.raises(ol.LedgerError, match="second run"):
        ol.write_ledger(path, {"a": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1}
    assert not path.with_name(path.name + ol.TEMPORARY_SUFFIX).exists()


def test_permit_is_refused_by_the_allow_list_after_the_ledger_changes(synthetic):
    sot.tag(synthetic)
    found = {}

    def changing_builder(paths, config, inputs, permit):
        ledger = ol.ledger_path(paths, config)
        ledger.chmod(stat.S_IWUSR | stat.S_IRUSR)
        ledger.write_text("{}", encoding="utf-8")
        with pytest.raises(oal.PermitError):
            ol.allow_list(paths).check_permit(permit)
        found["refused"] = True
        raise BuilderCalled("stop")

    with pytest.raises(BuilderCalled):
        orun.run(sot.context(synthetic), builder=changing_builder)
    assert found["refused"]
