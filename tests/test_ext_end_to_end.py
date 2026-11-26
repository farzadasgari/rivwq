import json
import re
import stat

import pandas as pd
import pytest

from rivwq.validation import ext_check as ech
from rivwq.validation import ext_config as ec
from rivwq.validation import ext_guards as eg
from rivwq.validation import ext_run
from tests import support_extension as sx

CONFIG = sx.config()
LAPTOP = ["e5", "e3", "e1", "e2", "e4"]
PC = ["e3_oot", "e4_oot"]
OOT_LINES = list(CONFIG["release"]["out_of_time_lines"])


def tagged(synthetic, root, with_out_of_time: bool = True):
    return sx.tagged_copy(synthetic, root, with_out_of_time)


def context(own, package: str, machine: str | None, **changes) -> ext_run.RunContext:
    return sx.run_context(own, package, machine, **changes)


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    synthetic = sx.shared(tmp_path_factory)
    own = tagged(synthetic, tmp_path_factory.mktemp("e2e") / "copy")
    results = {}
    for package in LAPTOP:
        results[package] = ext_run.run(context(own, package, "laptop"))
    results["e3_oot"] = ext_run.run(context(own, "e3_oot", "pc"))
    digest = results["e4"]["checksums_sha256"]
    results["e4_oot"] = ext_run.run(context(own, "e4_oot", "pc", e4_sha256=digest))
    return own, results


def test_every_package_writes_its_tables_index_provenance_and_checksums(e2e):
    own, results = e2e
    for package in [*LAPTOP, *PC]:
        folder = own.paths.out_dir / package
        assert folder.is_dir() and not (own.paths.out_dir / f"{package}.partial").exists()
        for name in CONFIG["outputs"][package].values():
            assert (folder / name).is_file(), (package, name)
        for name in (CONFIG["outputs"]["index"], CONFIG["outputs"]["provenance"]):
            assert (folder / name).is_file()
        listed = dict(eg.checksum_lines(folder / CONFIG["outputs"]["checksums"]))
        for path in folder.rglob("*"):
            relative = path.relative_to(folder).as_posix()
            if path.is_file() and relative not in ("sha256sums.txt", "progress.json", "run.lock"):
                assert relative in listed, (package, relative)
    assert (own.paths.out_dir / "e4" / CONFIG["e4"]["pool_file"]).is_file()


def test_output_files_are_read_only(e2e):
    own, _ = e2e
    for package in [*LAPTOP, *PC]:
        for path in (own.paths.out_dir / package).rglob("*"):
            if path.is_file():
                assert stat.S_IMODE(path.stat().st_mode) == 0o444, path


def test_status_line_on_every_table_and_run_mode_on_out_of_time_tables(e2e):
    own, _ = e2e
    for package in [*LAPTOP, *PC]:
        for name in [*CONFIG["outputs"][package].values(), CONFIG["outputs"]["index"]]:
            frame = pd.read_csv(own.paths.out_dir / package / name)
            assert (frame["status_line"] == CONFIG["extension"]["status_line"]).all()
            if package in PC:
                assert (frame["run_mode"] == "out-of-time descriptive, exploratory").all()
            else:
                assert "run_mode" not in frame.columns


def test_ledgers_name_package_machine_and_attempt_and_record_the_workers(e2e):
    own, results = e2e
    for package in [*LAPTOP, *PC]:
        machine = "pc" if package in PC else "laptop"
        path = own.paths.ledger_dir / f"frozen-extension-v1__{package}__{machine}__1.json"
        assert results[package]["ledger"]["path"] == path
        assert stat.S_IMODE(path.stat().st_mode) == 0o444
        record = sx.read_json(path)
        assert (record["package"], record["machine"], record["workers"]) == (package, machine, 3)
        assert record["void_attempts"] == [] and record["removed_partial"] is None
        assert record["tag"] == "frozen-extension-v1"
    record = sx.read_json(own.paths.ledger_dir / "frozen-extension-v1__e4_oot__pc__1.json")
    assert record["e4_sha256"] == results["e4"]["checksums_sha256"]


def test_provenance_records_head_dirty_tag_machine_versions_and_the_access_wording(e2e):
    own, results = e2e
    head = sx.git(own.repo, "rev-parse", "HEAD").stdout.strip()
    for package in [*LAPTOP, *PC]:
        record = sx.read_json(own.paths.out_dir / package / CONFIG["outputs"]["provenance"])
        assert record["git"]["head"] == head and record["git"]["dirty"] is False
        assert record["tag"] == "frozen-extension-v1" and record["tag_commit"] == head
        for key in ("hostname", "platform", "python", "machine", "versions", "config_sha256"):
            assert record[key]
        assert record["ledger_sha256"] == results[package]["ledger"]["sha256"]
    for package in PC:
        record = sx.read_json(own.paths.out_dir / package / CONFIG["outputs"]["provenance"])
        assert record["out_of_time"]["access"].startswith("hashed all ")
        assert "parsed only these" in record["out_of_time"]["access"]
        assert "read only" not in json.dumps(record)


def test_the_index_lists_the_tables_in_the_reading_order(e2e):
    own, _ = e2e
    for package in [*LAPTOP, *PC]:
        index = pd.read_csv(own.paths.out_dir / package / CONFIG["outputs"]["index"])
        expected = [CONFIG["outputs"]["provenance"], *CONFIG["outputs"][package].values()]
        assert index["file"].tolist()[: len(expected)] == expected


def test_a_finished_package_is_never_written_again(e2e):
    own, _ = e2e
    before = sorted(path.name for path in own.paths.ledger_dir.iterdir())
    with pytest.raises(eg.OutDirError, match="never written again"):
        ext_run.run(context(own, "e5", "laptop"))
    assert sorted(path.name for path in own.paths.ledger_dir.iterdir()) == before


def test_printed_lines_hold_counts_file_names_and_hashes_only(e2e):
    own, results = e2e
    patterns = [
        re.compile(r"^ledger \S+ sha256 [0-9a-f]{64}$"),
        re.compile(r"^[a-z_]+: \d+ rows$"),
        re.compile(r"^written \S+ sha256 [0-9a-f]{64}$"),
        re.compile(r"^\S+sha256sums\.txt sha256 [0-9a-f]{64}$"),
        re.compile(r"^give this value to the pc as --e4-sha256: [0-9a-f]{64}$"),
        re.compile(r"^counts, file names and hashes only; no score is printed$"),
    ]
    for package in [*LAPTOP, *PC]:
        for line in ext_run.result_lines(results[package], context(own, package, "pc")):
            assert any(pattern.match(line) for pattern in patterns), (package, line)
    lines = ext_run.result_lines(results["e4"], context(own, "e4", "laptop"))
    assert lines[-2].endswith(results["e4"]["checksums_sha256"])


def test_e5_e3_and_e1_tables_are_deterministic(e2e, tmp_path_factory):
    own, _ = e2e
    second = tagged(sx.shared(tmp_path_factory), tmp_path_factory.mktemp("again") / "copy")
    for package in ("e5", "e3", "e1"):
        ext_run.run(context(second, package, "laptop"))
        for name in CONFIG["outputs"][package].values():
            first = (own.paths.out_dir / package / name).read_bytes()
            assert first == (second.paths.out_dir / package / name).read_bytes(), name


def test_a_laptop_without_the_out_of_time_folder_skips_only_those_two_lines(tmp_path_factory):
    own = tagged(sx.shared(tmp_path_factory), tmp_path_factory.mktemp("laptop") / "copy", False)
    result = ext_run.run(context(own, "e5", "laptop"))
    record = sx.read_json(result["ledger"]["path"])
    assert record["lines_not_on_this_machine"] == OOT_LINES
    with pytest.raises(eg.TagMessageError, match="not on this machine"):
        ext_run.run(context(own, "e3_oot", "pc"))


def test_check_only_lines_report_the_release_files(e2e):
    own, _ = e2e
    lines = ech.check_lines(ech.check_only(own.context()))
    assert f"release files: {len(CONFIG['release']['files'])} present" in lines
    assert ec.CONFIG_NAME in CONFIG["release"]["files"]
