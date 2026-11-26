import ast
import stat
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from rivwq.validation import ext_config as ec
from rivwq.validation import ext_guards as eg
from rivwq.validation import runner_guards as guards
from rivwq.validation import runner_model_data as md
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from tests import support_extension as sx

CONFIG = sx.config()
RULES = sx.runner()["forbidden_inputs"]
VALUES = {key: f"{number + 1:064x}" for number, key in enumerate(ec.MESSAGE_KEYS)}
OOT_LINES = list(CONFIG["release"]["out_of_time_lines"])
MARKER = sx.runner()["files"]["done_marker"]
WRAPPERS = {"rivwq.validation.oot_allow_list", "rivwq.validation.oot_sealed_build"}


def paths_at(root: Path, repo: Path | None = None, **changes) -> ec.ExtensionPaths:
    values = sx.real_values()
    found = ec.configured_paths(repo or root, CONFIG, values)
    return replace(found, **changes)


@pytest.mark.parametrize("package", ec.PACKAGES)
@pytest.mark.parametrize("machine", ["laptop", "pc"])
def test_each_package_runs_only_on_its_machines(package, machine):
    allowed = CONFIG["packages"]["machines"][package]
    if machine in allowed:
        assert eg.assert_machine(CONFIG, package, machine) == machine
    else:
        with pytest.raises(eg.MachineError, match="runs only on"):
            eg.assert_machine(CONFIG, package, machine)


def test_a_real_run_needs_a_machine_name():
    with pytest.raises(eg.MachineError, match="--machine pc or --machine laptop"):
        eg.assert_machine(CONFIG, "e5", None)
    with pytest.raises(eg.MachineError, match="unknown machine"):
        eg.assert_machine(CONFIG, "e5", "FeriX")
    with pytest.raises(eg.MachineError, match="unknown package"):
        eg.assert_machine(CONFIG, "e6", "pc")


def test_machine_record_names_the_host_the_platform_and_python():
    record = eg.machine_record("pc")
    assert record["machine"] == "pc"
    assert set(record) == {"machine", "hostname", "platform", "python"}
    assert record["hostname"] and record["python"]


def test_tag_lines_name_every_value_and_mark_missing_ones():
    lines = eg.tag_message_lines(CONFIG, {**VALUES, "oot_checksums": None, "oot_ledger": None})
    assert lines[0] == f"config/extension.yaml sha256 {VALUES['config']}"
    assert lines[-2] == "out-of-time run sha256sums.txt sha256 not on this machine"
    assert lines[-1] == "out-of-time ledger sha256 not on this machine"
    assert len(lines) == len(ec.MESSAGE_KEYS)


@pytest.fixture
def repo(tmp_path):
    return sx.plain_repo(tmp_path / "repo")


def test_a_missing_tag_is_refused(repo):
    with pytest.raises(guards.MissingTagError):
        eg.assert_tag(repo, CONFIG, VALUES, OOT_LINES)


def test_a_lightweight_tag_is_refused(repo):
    sx.tag(repo, VALUES, annotated=False)
    with pytest.raises(guards.FrozenFileError, match="not an annotated tag"):
        eg.assert_tag(repo, CONFIG, VALUES, OOT_LINES)


def test_the_tag_passes_when_every_line_equals_the_value_now(repo):
    sx.tag(repo, VALUES)
    release = eg.assert_tag(repo, CONFIG, VALUES, OOT_LINES)
    assert release["tag"] == "frozen-extension-v1"
    assert release["lines_not_on_this_machine"] == []
    assert release["tag_commit"] == sx.git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.mark.parametrize("key", ec.MESSAGE_KEYS)
def test_each_line_that_differs_is_refused(repo, key):
    sx.tag(repo, VALUES)
    changed = {**VALUES, key: "f" * 64}
    with pytest.raises(eg.TagMessageError, match=key):
        eg.assert_tag(repo, CONFIG, changed, OOT_LINES)


def test_a_missing_or_repeated_line_is_refused(repo, tmp_path):
    lines = eg.tag_message_lines(CONFIG, VALUES)
    sx.tag(repo, VALUES, lines=lines[1:])
    with pytest.raises(eg.TagMessageError, match="found 0"):
        eg.assert_tag(repo, CONFIG, VALUES, OOT_LINES)
    other = sx.plain_repo(tmp_path / "other")
    sx.tag(other, VALUES, lines=[*lines, lines[2]])
    with pytest.raises(eg.TagMessageError, match="found 2"):
        eg.assert_tag(other, CONFIG, VALUES, OOT_LINES)


def test_out_of_time_lines_may_be_missing_only_for_packages_that_do_not_need_them(repo):
    sx.tag(repo, VALUES)
    absent = {**VALUES, "oot_checksums": None, "oot_ledger": None}
    release = eg.assert_tag(repo, CONFIG, absent, [])
    assert release["lines_not_on_this_machine"] == OOT_LINES
    with pytest.raises(eg.TagMessageError, match="not on this machine"):
        eg.assert_tag(repo, CONFIG, absent, OOT_LINES)


def test_a_missing_value_of_another_line_is_refused(repo):
    sx.tag(repo, VALUES)
    with pytest.raises(eg.TagMessageError, match="splits"):
        eg.assert_tag(repo, CONFIG, {**VALUES, "splits": None}, [])


def test_clean_tree_at_the_tag_commit_is_required(repo):
    sx.tag(repo, VALUES)
    release = eg.assert_tag(repo, CONFIG, VALUES, OOT_LINES)
    assert eg.assert_clean_at_tag(repo, release)["dirty"] is False
    (repo / "untracked.txt").write_text("x\n", encoding="utf-8")
    with pytest.raises(guards.DirtyRepoError):
        eg.assert_clean_at_tag(repo, release)
    (repo / "untracked.txt").unlink()
    sx.commit_after_tag(repo)
    with pytest.raises(eg.HeadNotTaggedError, match="is not the commit of tag"):
        eg.assert_clean_at_tag(repo, release)


@pytest.mark.parametrize("protected", CONFIG["paths"]["protected"])
def test_out_dir_overlapping_a_protected_folder_is_refused(tmp_path, protected):
    paths = paths_at(tmp_path, out_dir=tmp_path / protected / "extension")
    with pytest.raises(eg.OutDirError, match="overlaps"):
        eg.assert_package_dirs(paths, CONFIG, "e5", False, MARKER)


def test_a_protected_folder_inside_the_out_dir_is_refused(tmp_path):
    paths = paths_at(tmp_path, out_dir=tmp_path / "data")
    with pytest.raises(eg.OutDirError, match="overlaps"):
        eg.assert_package_dirs(paths, CONFIG, "e5", False, MARKER)


def test_package_folders_follow_the_failure_policy(tmp_path):
    paths = paths_at(tmp_path, out_dir=tmp_path / "ext")
    found = eg.assert_package_dirs(paths, CONFIG, "e2", False, MARKER)
    assert found["leftover_partial"] is None
    final, partial = eg.package_dirs(paths.out_dir, CONFIG, "e2")
    assert partial.name == "e2.partial"
    with pytest.raises(eg.OutDirError, match="nothing to resume"):
        eg.assert_package_dirs(paths, CONFIG, "e2", True, MARKER)
    (partial / "units" / "a").mkdir(parents=True)
    (partial / "units" / "a" / MARKER).write_text("{}", encoding="utf-8")
    assert eg.assert_package_dirs(paths, CONFIG, "e2", True, MARKER)["leftover_partial"] is None
    with pytest.raises(eg.OutDirError, match="finished units; resume"):
        eg.assert_package_dirs(paths, CONFIG, "e2", False, MARKER)
    with pytest.raises(eg.OutDirError, match="cannot resume"):
        eg.assert_package_dirs(paths, CONFIG, "e1", True, MARKER)
    final.mkdir()
    with pytest.raises(eg.OutDirError, match="never written again"):
        eg.assert_package_dirs(paths, CONFIG, "e2", True, MARKER)


@pytest.mark.parametrize("package", ["e1", "e3", "e5", "e3_oot", "e4_oot"])
def test_a_leftover_partial_without_table_or_marker_is_removed_and_listed(tmp_path, package):
    paths = paths_at(tmp_path, out_dir=tmp_path / "ext", ledger_dir=tmp_path / "ledgers")
    attempt(paths, package, "pc")
    _, partial = eg.package_dirs(paths.out_dir, CONFIG, package)
    partial.mkdir(parents=True)
    (partial / "half_written.tmp").write_text("x\n", encoding="utf-8")
    found = eg.assert_package_dirs(paths, CONFIG, package, False, MARKER)
    assert found["leftover_partial"] == partial
    second = eg.new_attempt(paths, CONFIG, package, "pc")
    assert second["void_attempts"] == [f"frozen-extension-v1__{package}__pc__1.json"]
    removed = eg.remove_leftover_partial(found)
    assert removed == str(partial) and not partial.exists()
    assert eg.remove_leftover_partial({"leftover_partial": None}) is None


@pytest.mark.parametrize("package", ["e1", "e3", "e5"])
def test_a_leftover_partial_with_a_table_is_refused(tmp_path, package):
    paths = paths_at(tmp_path, out_dir=tmp_path / "ext", ledger_dir=tmp_path / "ledgers")
    _, partial = eg.package_dirs(paths.out_dir, CONFIG, package)
    partial.mkdir(parents=True)
    table = next(iter(CONFIG["outputs"][package].values()))
    (partial / table).write_text("x\n", encoding="utf-8")
    with pytest.raises(eg.OutDirError, match="holds an output table"):
        eg.assert_package_dirs(paths, CONFIG, package, False, MARKER)
    assert partial.exists()


def test_a_real_run_writes_only_to_the_configured_out_dir(tmp_path):
    paths = paths_at(tmp_path, out_dir=tmp_path / "elsewhere")
    with pytest.raises(eg.OutDirError, match="writes only to"):
        eg.assert_configured_out_dir(paths, CONFIG)
    eg.assert_configured_out_dir(paths_at(tmp_path), CONFIG)


def test_real_inputs_need_run_real():
    paths = ec.configured_paths(sx.REPO_ROOT, CONFIG, sx.real_values())
    with pytest.raises(eg.RealDataError, match="--run-real"):
        eg.assert_real_allowed(paths, CONFIG, False, sx.REPO_ROOT)
    assert eg.assert_real_allowed(paths, CONFIG, True, sx.REPO_ROOT)


def test_a_real_run_uses_the_configured_paths_of_the_code_root(tmp_path):
    values = sx.real_values()
    paths = ec.configured_paths(sx.REPO_ROOT, CONFIG, values)
    eg.assert_configured(paths, CONFIG, values, sx.REPO_ROOT)
    moved = replace(paths, splits_dir=tmp_path / "splits")
    with pytest.raises(eg.OutDirError, match="configured paths"):
        eg.assert_configured(moved, CONFIG, values, sx.REPO_ROOT)
    other = ec.configured_paths(tmp_path, CONFIG, values)
    with pytest.raises(eg.OutDirError, match="configured paths of"):
        eg.assert_configured(other, CONFIG, values, sx.REPO_ROOT)


REFUSED = [
    "data/interim/matched_full/gee_20261109/matched_overpass_sealed_2025_plus.parquet",
    "data/interim/matched_full/gee_20261109/dropped_overpass_2018_2024.parquet",
    "data/raw/gee/gee_20261109_old_backup/tidy/x.parquet",
    "data/raw/gee/gee_pilot_20261108/tidy/x.parquet",
    "results/numbers_for_text.csv",
    "transfer/drive_copy.zip",
    "data/interim/out_of_time/oot_v1/test_rows.parquet",
    "data/interim/out_of_time/ledgers/prereg-oot-v1.json",
    "data/interim/out_of_time_scoring/oot_v1/results.csv",
    "data/raw/gee/gee_20261109/tidy/06887500/06887500_2025.parquet",
    "data/raw/usgs/iv_20261104/tidy/06887500/06887500_2026.parquet",
]


@pytest.mark.parametrize("relative", REFUSED)
def test_the_read_guard_refuses_the_listed_inputs(tmp_path, relative):
    with pytest.raises(guards.ForbiddenInputError):
        eg.assert_read_allowed(tmp_path / relative, CONFIG, RULES, tmp_path)


def test_the_read_guard_passes_2018_to_2024_inputs(tmp_path):
    for relative in [
        "data/interim/validation_splits/gee_20261109/headline_leave_one_cv_group_out__turbidity.parquet",
        "data/interim/validation_runner/runs/models_v1/units/x/predictions.parquet",
        "data/raw/gee/gee_20261109/tidy/06887500/06887500_2024.parquet",
    ]:
        eg.assert_read_allowed(tmp_path / relative, CONFIG, RULES, tmp_path)


def test_only_the_exact_allowed_out_of_time_files_pass(tmp_path):
    allowed = {tmp_path / "data/interim/out_of_time/oot_v1/test_rows.parquet"}
    eg.assert_read_allowed(next(iter(allowed)), CONFIG, RULES, tmp_path, allowed)
    sibling = tmp_path / "data/interim/out_of_time/oot_v1/counts.json"
    with pytest.raises(eg.ForbiddenReadError, match="out_of_time"):
        eg.assert_read_allowed(sibling, CONFIG, RULES, tmp_path, allowed)


def test_the_extension_read_guard_wraps_the_pandas_readers(tmp_path):
    refused = tmp_path / "data/interim/out_of_time/oot_v1/test_rows.parquet"
    with eg.ExtensionReadGuard(CONFIG, RULES, tmp_path) as guard:
        with pytest.raises(eg.ForbiddenReadError):
            pd.read_parquet(refused)
        with pytest.raises(guards.ForbiddenInputError, match="2025"):
            pd.read_csv(tmp_path / "x_2025.csv")
    assert guard.reads == []
    assert pd.read_parquet.__name__ == "read_parquet"


def test_the_unchanged_runner_guard_still_refuses_2025_inputs(tmp_path):
    with md.guarded_reads(sx.inputs()):
        with pytest.raises(guards.ForbiddenInputError, match="2025"):
            pd.read_parquet(tmp_path / "x_2025.parquet", columns=["a"])


def test_the_ledger_is_written_once_atomically_and_read_only(tmp_path):
    path = tmp_path / "ledgers" / "x.json"
    record = {"tag": "frozen-extension-v1", "package": "e5"}
    digest = eg.write_ledger(path, record)
    assert digest == sha256_bytes(json_bytes(record))
    assert path.read_bytes() == json_bytes(record)
    assert stat.S_IMODE(path.stat().st_mode) == 0o444
    assert not path.with_name(path.name + ".tmp").exists()
    with pytest.raises(eg.LedgerError, match="exists"):
        eg.write_ledger(path, record)


def test_ledger_names_hold_tag_package_machine_and_attempt():
    name = eg.ledger_name(CONFIG, "e4_oot", "pc", 2)
    assert name == "frozen-extension-v1__e4_oot__pc__2.json"


def attempt(paths: ec.ExtensionPaths, package: str, machine: str) -> dict:
    found = eg.new_attempt(paths, CONFIG, package, machine)
    record = {
        "out_dir": eg.display_path(paths.out_dir, paths.repo_root),
        "attempt": found["attempt"],
    }
    eg.write_ledger(found["path"], record)
    return found


def test_a_void_attempt_allows_a_new_attempt_that_lists_it(tmp_path):
    paths = paths_at(tmp_path, out_dir=tmp_path / "ext", ledger_dir=tmp_path / "ledgers")
    first = attempt(paths, "e5", "pc")
    assert (first["attempt"], first["void_attempts"]) == (1, [])
    second = eg.new_attempt(paths, CONFIG, "e5", "pc")
    assert second["attempt"] == 2
    assert second["void_attempts"] == ["frozen-extension-v1__e5__pc__1.json"]
    assert eg.new_attempt(paths, CONFIG, "e5", "laptop")["attempt"] == 1
    assert eg.new_attempt(paths, CONFIG, "e3", "pc")["attempt"] == 1


def test_no_new_attempt_after_a_table_was_written(tmp_path):
    paths = paths_at(tmp_path, out_dir=tmp_path / "ext", ledger_dir=tmp_path / "ledgers")
    attempt(paths, "e5", "pc")
    final, partial = eg.package_dirs(paths.out_dir, CONFIG, "e5")
    partial.mkdir(parents=True)
    (partial / "units").mkdir()
    assert eg.new_attempt(paths, CONFIG, "e5", "pc")["attempt"] == 2
    (partial / CONFIG["outputs"]["e5"]["distance"]).write_text("x\n", encoding="utf-8")
    with pytest.raises(eg.FailurePolicyError, match="wrote an output table"):
        eg.new_attempt(paths, CONFIG, "e5", "pc")
    (partial / CONFIG["outputs"]["e5"]["distance"]).unlink()
    final.mkdir()
    with pytest.raises(eg.FailurePolicyError, match="new tag"):
        eg.new_attempt(paths, CONFIG, "e5", "pc")


def test_resume_finds_the_ledger_named_by_the_manifest(tmp_path):
    paths = paths_at(tmp_path, out_dir=tmp_path / "ext", ledger_dir=tmp_path / "ledgers")
    found = attempt(paths, "e4", "laptop")
    digest = sha256_bytes(found["path"].read_bytes())
    assert eg.ledger_for_resume(paths, CONFIG, "e4", "laptop", digest) == found["path"]
    with pytest.raises(eg.LedgerError, match="no resume"):
        eg.ledger_for_resume(paths, CONFIG, "e4", "laptop", "0" * 64)
    with pytest.raises(eg.LedgerError):
        eg.ledger_for_resume(paths, CONFIG, "e4", "pc", digest)


def test_the_ledger_record_holds_the_machine_and_the_values(tmp_path):
    paths = paths_at(tmp_path, out_dir=tmp_path / "ext")
    release = {"tag": "t", "tag_commit": "c", "values": VALUES, "lines_not_on_this_machine": []}
    state = {"head": "c", "dirty": False}
    found = {"attempt": 1, "void_attempts": []}
    record = eg.ledger_record(
        paths, CONFIG, "e4_oot", "pc", release, state, found, 2, {"e4_sha256": "a"}
    )
    for key in ("hostname", "platform", "python", "machine", "package", "attempt", "versions"):
        assert key in record
    assert record["machine"] == "pc" and record["package"] == "e4_oot"
    assert record["e4_sha256"] == "a" and record["values"] == VALUES
    assert record["workers"] == 2


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(sx.REPO_ROOT / "src").with_suffix("").parts)


def imports_of(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return found


def reachable(start: set[str], graph: dict[str, set[str]]) -> set[str]:
    seen, todo = set(), list(start)
    while todo:
        name = todo.pop()
        if name in seen or name not in graph:
            continue
        seen.add(name)
        todo += list(graph[name])
    return seen


def extension_files() -> list[Path]:
    found = sorted((sx.REPO_ROOT / "src/rivwq/validation").glob("ext_*.py"))
    entry = sx.REPO_ROOT / "pipeline" / "extension.py"
    return [*found, entry] if entry.is_file() else found


def test_no_extension_module_imports_the_sealed_input_wrappers():
    for path in extension_files():
        assert not imports_of(path) & WRAPPERS, path.name


def test_no_extension_module_reaches_the_sealed_input_wrappers():
    graph = {
        module_name(path): imports_of(path) for path in sorted((sx.REPO_ROOT / "src").rglob("*.py"))
    }
    for path in extension_files():
        start = {name for name in imports_of(path) if name in graph}
        if path.parent.name == "validation":
            start.add(module_name(path))
        assert not reachable(start, graph) & WRAPPERS, path.name
