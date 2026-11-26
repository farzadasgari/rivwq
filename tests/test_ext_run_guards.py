import stat

import pytest

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_e2, ext_e4, ext_e5, ext_run
from rivwq.validation import ext_guards as eg
from rivwq.validation import runner_guards as guards
from tests import support_extension as sx

CONFIG = sx.config()
context = sx.run_context


@pytest.fixture
def own(tmp_path_factory):
    return sx.tagged_copy(sx.shared(tmp_path_factory), tmp_path_factory.mktemp("guards") / "copy")


def nothing_written(own) -> bool:
    return not own.paths.out_dir.exists() and not own.paths.ledger_dir.exists()


def refuse_inputs(*args, **kwargs):
    raise AssertionError("no input may be hashed or parsed")


def test_real_data_without_run_real_is_refused_first(own, monkeypatch):
    monkeypatch.setattr(ech, "inputs_check", refuse_inputs)
    values = sx.real_values()
    paths = ec.configured_paths(sx.REPO_ROOT, CONFIG, values)
    found = context(own, "e5", "laptop", paths=paths, values=values)
    with pytest.raises(eg.RealDataError, match="--run-real"):
        ext_run.run(found)


def test_sources_are_not_loaded_for_real_paths_without_run_real(monkeypatch):
    monkeypatch.setattr(ext_run.rd, "real_sources", refuse_inputs)
    values = sx.real_values()
    paths = ec.configured_paths(sx.REPO_ROOT, CONFIG, values)
    with pytest.raises(eg.RealDataError, match="--run-real"):
        ext_run.real_sources(paths, sx.inputs(), CONFIG, run_real=False)


@pytest.mark.parametrize(("package", "machine"), [("e1", None), ("e1", "pc"), ("e4_oot", "laptop")])
def test_the_machine_rule_comes_before_any_input(own, monkeypatch, package, machine):
    monkeypatch.setattr(ech, "inputs_check", refuse_inputs)
    with pytest.raises(eg.MachineError):
        ext_run.run(context(own, package, machine))
    assert nothing_written(own)


def test_a_missing_tag_is_refused_and_nothing_is_written(own):
    sx.git(own.repo, "tag", "-d", CONFIG["release"]["tag"])
    with pytest.raises(guards.MissingTagError):
        ext_run.run(context(own, "e5", "laptop"))
    assert nothing_written(own)


def test_a_tag_line_that_differs_from_the_inputs_now_is_refused(own):
    sx.flip_last_byte(own.paths.fold_scores)
    with pytest.raises(eg.TagMessageError, match="fold_scores"):
        ext_run.run(context(own, "e5", "laptop"))
    assert nothing_written(own)


def test_a_dirty_tree_or_a_head_after_the_tag_is_refused(own):
    (own.repo / "untracked.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(guards.DirtyRepoError):
        ext_run.run(context(own, "e5", "laptop"))
    (own.repo / "untracked.txt").unlink()
    sx.commit_after_tag(own.repo)
    with pytest.raises(eg.HeadNotTaggedError):
        ext_run.run(context(own, "e5", "laptop"))
    assert nothing_written(own)


def test_the_ledger_is_written_read_only_before_the_package_parses_anything(own, monkeypatch):
    original = ext_e5.e5_tables
    seen = []

    def check_then_compute(ctx):
        ledgers = list(own.paths.ledger_dir.glob("*.json"))
        seen.append([stat.S_IMODE(path.stat().st_mode) for path in ledgers])
        return original(ctx)

    monkeypatch.setattr(ext_e5, "e5_tables", check_then_compute)
    ext_run.run(context(own, "e5", "laptop"))
    assert seen == [[0o444]]


def test_a_leftover_partial_is_removed_after_the_ledger_lists_it(own):
    _, partial = eg.package_dirs(own.paths.out_dir, CONFIG, "e5")
    partial.mkdir(parents=True)
    (partial / "half_written.tmp").write_text("x\n", encoding="utf-8")
    result = ext_run.run(context(own, "e5", "laptop"))
    record = sx.read_json(result["ledger"]["path"])
    assert record["removed_partial"].endswith("e5.partial")
    assert (own.paths.out_dir / "e5").is_dir() and not partial.exists()


def test_a_partial_with_a_table_is_refused_without_a_ledger(own):
    _, partial = eg.package_dirs(own.paths.out_dir, CONFIG, "e5")
    partial.mkdir(parents=True)
    (partial / CONFIG["outputs"]["e5"]["distance"]).write_text("x\n", encoding="utf-8")
    with pytest.raises(eg.OutDirError, match="holds an output table"):
        ext_run.run(context(own, "e5", "laptop"))
    assert not own.paths.ledger_dir.exists()


def test_a_failure_while_writing_leaves_no_table_and_the_attempt_is_void(own, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(ext_run, "write_checksums", broken)
    with pytest.raises(OSError, match="disk full"):
        ext_run.run(context(own, "e5", "laptop"))
    assert not (own.paths.out_dir / "e5").exists()
    assert not (own.paths.out_dir / "e5.partial").exists()
    monkeypatch.undo()
    result = ext_run.run(context(own, "e5", "laptop"))
    record = sx.read_json(result["ledger"]["path"])
    assert record["attempt"] == 2
    assert record["void_attempts"] == ["frozen-extension-v1__e5__laptop__1.json"]


def test_e4_oot_with_a_wrong_sha256_is_refused_before_the_tag_check(own, monkeypatch):
    monkeypatch.setattr(ech, "inputs_check", refuse_inputs)
    with pytest.raises(ext_e4.OutputCopyError):
        ext_run.run(context(own, "e4_oot", "pc", e4_sha256="0" * 64))
    assert not own.paths.ledger_dir.exists()


def test_resume_of_e2_after_a_crash_reuses_the_ledger_and_the_finished_units(own, monkeypatch):
    calls = []
    original = ext_e2.e2_tables

    def crash(*args, **kwargs):
        calls.append(1)
        raise OSError("crash after the units")

    monkeypatch.setattr(ext_e2, "e2_tables", crash)
    with pytest.raises(OSError, match="crash after the units"):
        ext_run.run(context(own, "e2", "laptop"))
    monkeypatch.setattr(ext_e2, "e2_tables", original)
    first = sorted(own.paths.ledger_dir.glob("*.json"))
    with pytest.raises(eg.OutDirError, match="finished units; resume"):
        ext_run.run(context(own, "e2", "laptop"))
    result = ext_run.run(context(own, "e2", "laptop", resume=True))
    assert sorted(own.paths.ledger_dir.glob("*.json")) == first
    assert result["ledger"]["path"] == first[0]
    manifest = sx.read_json(own.paths.out_dir / "e2" / sx.runner()["files"]["manifest"])
    assert [session["extension"]["resume"] for session in manifest["sessions"]] == [False, True]
    assert manifest["sessions"][1]["units_completed"] == 0
    assert calls == [1]
