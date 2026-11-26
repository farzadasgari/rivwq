import json
import shutil
import stat
from pathlib import Path

import pytest

from rivwq.validation import ext_guards as eg
from rivwq.validation import ladder_rung_guards as lg
from rivwq.validation import oot_config as oc
from rivwq.validation import oot_job as oj
from rivwq.validation import oot_ledger as ol
from rivwq.validation import out_of_time_scoring_run as ost
from rivwq.validation.runner_jobs import json_bytes, sha256_bytes
from tests import support_extension as sx

OOT_CONFIG = oc.load_config(sx.REPO_ROOT / oc.CONFIG_NAME)
RUNNER = sx.runner()
OOT_VALUES = {
    key: f"{number + 10:064x}" for number, key in enumerate(OOT_CONFIG["release"]["message_lines"])
}


def run_paths(root: Path, repo: Path, out_dir: Path) -> ol.RunPaths:
    return ol.RunPaths(
        repo,
        repo / oc.CONFIG_NAME,
        root / "inputs.yaml",
        root,
        root / "scenarios.yaml",
        root / "rating.yaml",
        root / "usgs",
        root / "models_v1",
        root / "rating_final",
        root / "rating_rehearsal",
        root / "labels.csv",
        root / "ledgers",
        out_dir,
        root / "sibling.parquet",
    )


def comparable(call) -> tuple:
    try:
        return ("ok", call())
    except Exception as error:
        return (type(error).__name__, str(error))


def same_outcome(original, rewritten) -> None:
    first, second = comparable(original), comparable(rewritten)
    assert first == second


MESSAGES = [
    "title\n\nconfig/x.yaml sha256 " + "a" * 64 + "\n",
    "title\n\n  config/x.yaml sha256 " + "b" * 64 + "  \n",
    "title\n\nconfig/x.yaml sha256 " + "a" * 63 + "\n",
    "title\n\nconfig/x.yaml sha256 " + "a" * 64 + "\nconfig/x.yaml sha256 " + "c" * 64 + "\n",
    "",
]


@pytest.mark.parametrize("message", MESSAGES)
def test_recorded_value_equals_the_oot_ledger_original(message):
    template = "config/x.yaml sha256 {sha256}"
    original = comparable(lambda: ol.recorded_value(message, template))
    rewritten = comparable(lambda: eg.recorded_value(message, template))
    assert original[0] in ("ok", "TagMessageError") and original == rewritten


def test_display_path_equals_the_oot_ledger_original(tmp_path):
    for path in [tmp_path / "a" / "b", tmp_path.parent / "c", tmp_path]:
        assert eg.display_path(path, tmp_path) == ol.display_path(path, tmp_path)


def test_out_dir_rule_equals_the_oot_ledger_original(tmp_path):
    folders = [tmp_path / "protected", tmp_path / "other" / "deep"]
    (tmp_path / "exists").mkdir()
    cases = [
        (tmp_path / "new", False),
        (tmp_path / "exists", False),
        (tmp_path / "exists", True),
        (tmp_path / "missing", True),
        (tmp_path / "protected" / "x", False),
        (tmp_path / "other", False),
    ]
    for out_dir, must_exist in cases:
        same_outcome(
            lambda o=out_dir, m=must_exist: ol.assert_out_dir_free(o, folders, m),
            lambda o=out_dir, m=must_exist: eg.assert_out_dir_free(o, folders, m),
        )


def test_write_ledger_equals_the_oot_ledger_original(tmp_path):
    record = {"tag": "x", "values": {"a": "b"}}
    first = ol.write_ledger(tmp_path / "one" / "ledger.json", record)
    second = eg.write_ledger(tmp_path / "two" / "ledger.json", record)
    assert first == second == sha256_bytes(json_bytes(record))
    one, two = tmp_path / "one" / "ledger.json", tmp_path / "two" / "ledger.json"
    assert one.read_bytes() == two.read_bytes()
    assert stat.S_IMODE(one.stat().st_mode) == stat.S_IMODE(two.stat().st_mode) == 0o444
    same_outcome(lambda: ol.write_ledger(one, record), lambda: eg.write_ledger(one, record))


def tagged_oot_repo(root: Path) -> tuple[Path, dict]:
    repo = root / "repo"
    repo.mkdir(parents=True)
    sx.git(repo, "init", "--quiet")
    target = repo / oc.CONFIG_NAME
    target.parent.mkdir(parents=True)
    shutil.copyfile(sx.REPO_ROOT / oc.CONFIG_NAME, target)
    sx.git(repo, "add", "config")
    sx.git(repo, "commit", "--quiet", "-m", "add out-of-time config")
    values = {**OOT_VALUES, "config": ol.file_sha256(target)}
    message = "\n".join(["out-of-time test", "", *ol.tag_message_lines(OOT_CONFIG, values)])
    sx.git(repo, "tag", "-a", OOT_CONFIG["release"]["tag"], "-m", message + "\n")
    return repo, values


def test_clean_at_tag_equals_the_oot_ledger_original(tmp_path):
    repo, values = tagged_oot_repo(tmp_path)
    release = ol.assert_tag(repo, OOT_CONFIG, values)
    same_outcome(
        lambda: ol.assert_clean_at_tag(repo, release)["head"],
        lambda: eg.assert_clean_at_tag(repo, release)["head"],
    )
    (repo / "dirty.txt").write_text("x\n", encoding="utf-8")
    same_outcome(
        lambda: ol.assert_clean_at_tag(repo, release), lambda: eg.assert_clean_at_tag(repo, release)
    )
    (repo / "dirty.txt").unlink()
    sx.commit_after_tag(repo)
    same_outcome(
        lambda: ol.assert_clean_at_tag(repo, release), lambda: eg.assert_clean_at_tag(repo, release)
    )
    assert comparable(lambda: eg.assert_clean_at_tag(repo, release))[0] == "HeadNotTaggedError"


def full_oot_run(run_dir: Path, ledger: Path) -> list[str]:
    units, _, _ = oj.plan_units(sx.inputs(), OOT_CONFIG)
    outputs = OOT_CONFIG["outputs"]
    names = [outputs["test_rows"], outputs["rating_predictions"], outputs["counts"]]
    names += [
        f"{RUNNER['files']['units_dir']}/{unit.unit_id}/{outputs['unit_predictions']}"
        for unit in units
    ]
    files = {name: f"synthetic {name}\n".encode() for name in names}
    sx.write_oot_run(run_dir, ledger, files)
    for name, data in files.items():
        path = run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    listed = sorted(
        path.relative_to(run_dir).as_posix()
        for path in run_dir.rglob("*")
        if path.is_file() and path.name != outputs["checksums"]
    )
    sx.write_checksum_list_named(run_dir, listed, outputs["checksums"])
    return [*names, RUNNER["files"]["manifest"]]


def test_out_of_time_run_checks_equal_the_scoring_run_originals(tmp_path):
    run_dir, ledger = tmp_path / "oot_v1", tmp_path / "ledgers" / "prereg-oot-v1.json"
    needed = full_oot_run(run_dir, ledger)
    paths = run_paths(tmp_path, tmp_path, run_dir)
    units, _, _ = oj.plan_units(sx.inputs(), OOT_CONFIG)
    manifest = ost.read_manifest(paths, RUNNER)
    assert manifest == eg.read_manifest(run_dir, RUNNER)
    assert ost.assert_manifest(manifest, "final", 42) == eg.assert_manifest(manifest, "final", 42)
    checksums = run_dir / OOT_CONFIG["outputs"]["checksums"]
    assert ost.checksum_lines(paths, OOT_CONFIG) == eg.checksum_lines(checksums)
    original = ost.assert_checksums(paths, OOT_CONFIG, RUNNER, units)
    rewritten = eg.assert_checksums(run_dir, OOT_CONFIG["outputs"]["checksums"], needed)
    assert original == rewritten
    sx.flip_last_byte(run_dir / OOT_CONFIG["outputs"]["test_rows"])
    same_outcome(
        lambda: ost.assert_checksums(paths, OOT_CONFIG, RUNNER, units),
        lambda: eg.assert_checksums(run_dir, OOT_CONFIG["outputs"]["checksums"], needed),
    )
    rehearsal = {**manifest, "sessions": [{"out_of_time": {"mode": "rehearsal"}}]}
    same_outcome(
        lambda: ost.assert_manifest(rehearsal, "final", 42),
        lambda: eg.assert_manifest(rehearsal, "final", 42),
    )


def test_a_malformed_checksum_line_is_refused_like_the_original(tmp_path):
    run_dir = tmp_path / "oot_v1"
    run_dir.mkdir()
    (run_dir / OOT_CONFIG["outputs"]["checksums"]).write_text("not a line\n", encoding="utf-8")
    paths = run_paths(tmp_path, tmp_path, run_dir)
    same_outcome(
        lambda: ost.checksum_lines(paths, OOT_CONFIG),
        lambda: eg.checksum_lines(run_dir / OOT_CONFIG["outputs"]["checksums"]),
    )


def test_assert_final_release_needs_head_at_the_out_of_time_tag_and_the_extension_does_not(
    tmp_path,
):
    repo, values = tagged_oot_repo(tmp_path)
    ledger_dir = tmp_path / "ledgers"
    run_dir = tmp_path / "oot_v1"
    paths = run_paths(tmp_path, repo, run_dir)
    tag = OOT_CONFIG["release"]["tag"]
    record = {"tag": tag, "tag_commit": lg.tag_commit(repo, tag), "values": values}
    ledger = ledger_dir / f"{tag}.json"
    full_oot_run(run_dir, tmp_path / "unused" / "ledger.json")
    ledger_dir.mkdir(exist_ok=True)
    ledger.write_bytes(json_bytes(record))
    manifest_path = run_dir / RUNNER["files"]["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sessions"][0]["out_of_time"]["ledger_sha256"] = sha256_bytes(ledger.read_bytes())
    ctx = ost.ScoringContext(paths, sx.inputs(), OOT_CONFIG, "final", True, tmp_path / "scoring")
    assert ost.assert_final_release(ctx, manifest)["tag"] == tag
    eg.assert_manifest_ledger(manifest, sha256_bytes(ledger.read_bytes()))
    sx.commit_after_tag(repo)
    with pytest.raises(ol.HeadNotTaggedError, match="is not the commit of tag prereg-oot-v1"):
        ost.assert_final_release(ctx, manifest)
    eg.assert_manifest_ledger(manifest, sha256_bytes(ledger.read_bytes()))
    assert eg.assert_manifest(manifest, "final", 8)["status"] == "finished"
