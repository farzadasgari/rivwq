import copy
import os
import shutil

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rivwq.validation import oot_allow_list as oal
from rivwq.validation import oot_ledger as ol
from rivwq.validation import oot_run as orun
from rivwq.validation import runner_guards as guards
from tests import support_out_of_time as sot

CONFIG = sot.config()
REAL_SCHEMA = pq.read_schema


class ParseCalled(AssertionError):
    pass


def failing(*args, **kwargs):
    raise ParseCalled("check-only must not parse any parquet content")


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return sot.build(tmp_path_factory.mktemp("oot_check_base"))


@pytest.fixture
def synthetic(base, tmp_path):
    return sot.copied(base, tmp_path / "copy")


@pytest.fixture
def no_parse(monkeypatch):
    monkeypatch.setattr(pd, "read_parquet", failing)
    monkeypatch.setattr(pq, "read_table", failing)
    monkeypatch.setattr(oal, "parquet_reader", failing)
    monkeypatch.setattr(oal.AllowList, "read_parquet", failing)
    read = []

    def schema_reader(path):
        read.append(str(path))
        if "sealed" in str(path):
            raise ParseCalled("the out-of-time table must not be schema-read")
        return REAL_SCHEMA(path)

    return read, schema_reader


def listing(root) -> dict:
    return {
        str(path): os.stat(path).st_mtime_ns
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".git" not in path.parts
    }


def test_check_only_hashes_everything_without_parsing_and_writes_nothing(synthetic, no_parse):
    read, reader = no_parse
    before = listing(synthetic.root)
    summary = orun.check_only(sot.context(synthetic), reader)
    assert listing(synthetic.root) == before
    assert read == [str(synthetic.paths.sibling_table)]
    assert summary["allowed_files"] == len(synthetic.sealed["allowed"])
    assert summary["paths_checked"]["allowed_checked"] == len(synthetic.sealed["allowed"])
    assert summary["plain_files"] == 2
    assert summary["frozen_bo"]["units"] == 36
    assert summary["frozen_bo"]["files"] == 108
    assert not summary["ledger"]["exists"] and not summary["out_dir"]["exists"]
    lines = orun.check_lines(summary)
    assert any(line.startswith(f"digest {summary['digest']}") for line in lines)
    assert len(summary["tag_message_lines"]) == 9


def test_check_only_digest_is_stable(synthetic, no_parse):
    _, reader = no_parse
    first = orun.check_only(sot.context(synthetic), reader)
    second = orun.check_only(sot.context(synthetic), reader)
    assert first["digest"] == second["digest"]


def test_check_only_tag_lines_equal_the_values_a_run_checks(synthetic, no_parse):
    _, reader = no_parse
    summary = orun.check_only(sot.context(synthetic), reader)
    assert summary["tag_message_lines"] == ol.tag_message_lines(
        CONFIG, sot.current_values(synthetic)
    )


def test_check_only_refuses_an_existing_ledger(synthetic, no_parse):
    _, reader = no_parse
    ol.write_ledger(ol.ledger_path(synthetic.paths, CONFIG), {"tag": CONFIG["release"]["tag"]})
    with pytest.raises(ol.LedgerError):
        orun.check_only(sot.context(synthetic), reader)


def test_check_only_refuses_an_existing_out_dir(synthetic, no_parse):
    _, reader = no_parse
    synthetic.paths.out_dir.mkdir(parents=True)
    with pytest.raises(ol.OutDirError):
        orun.check_only(sot.context(synthetic), reader)


def test_check_only_refuses_a_changed_file(synthetic, no_parse):
    _, reader = no_parse
    table = synthetic.root / "matched" / "matched_overpass_sealed_2025_plus.parquet"
    table.write_bytes(table.read_bytes() + b"x")
    with pytest.raises(ol.InputHashError):
        orun.check_only(sot.context(synthetic), reader)


def test_check_only_refuses_a_symlinked_allowed_file(synthetic, no_parse):
    _, reader = no_parse
    site = sot.soi.SITES[0]
    path = synthetic.root / "gee" / site / f"{site}_2026.parquet"
    target = synthetic.root / "elsewhere.parquet"
    path.rename(target)
    path.symlink_to(target)
    with pytest.raises(oal.PathRefusedError, match="symlink"):
        orun.check_only(sot.context(synthetic), reader)


def test_check_only_refuses_a_plain_file_that_the_runner_guard_refuses(synthetic, no_parse):
    _, reader = no_parse
    copied = synthetic.paths.usgs_tidy_dir.parent / "tidy_sealed"
    shutil.copytree(synthetic.paths.usgs_tidy_dir, copied)
    moved = sot.replace(synthetic, paths=sot.replace(synthetic.paths, usgs_tidy_dir=copied))
    with pytest.raises(guards.ForbiddenInputError):
        orun.check_only(sot.context(moved), reader)


def test_schema_check_on_a_synthetic_sibling(tmp_path):
    rules = sot.inputs()["runner"]["forbidden_inputs"]
    table = sot.sealed_table()
    good = tmp_path / "sibling.parquet"
    table.to_parquet(good, index=False)
    assert set(orun.schema_check(good, CONFIG, rules)) == set(CONFIG["inputs"]["schema_columns"])
    wrong = tmp_path / "wrong.parquet"
    table.assign(value=table["value"].astype(str)).to_parquet(wrong, index=False)
    with pytest.raises(orun.SchemaError, match="value"):
        orun.schema_check(wrong, CONFIG, rules)
    missing = tmp_path / "missing.parquet"
    table.drop(columns="spacecraft").to_parquet(missing, index=False)
    with pytest.raises(orun.SchemaError, match="spacecraft is missing"):
        orun.schema_check(missing, CONFIG, rules)
    assert pa.types.is_timestamp(REAL_SCHEMA(good).field("time_utc").type)


def test_schema_check_never_opens_a_path_the_runner_guard_refuses(tmp_path):
    rules = sot.inputs()["runner"]["forbidden_inputs"]
    path = tmp_path / "matched_overpass_sealed_2025_plus.parquet"
    path.write_bytes(b"not read")
    with pytest.raises(guards.ForbiddenInputError):
        orun.schema_check(path, CONFIG, rules, failing)


def config_with_hash_file(path) -> dict:
    config = copy.deepcopy(CONFIG)
    config["inputs"]["hash_file"] = str(path)
    return config


def test_missing_hash_file_is_reported_as_not_present_without_error(tmp_path):
    state = orun.hash_file_state(config_with_hash_file(tmp_path / "absent.txt"))
    assert state["present"] is False
    assert orun.hash_file_text(state).endswith("absent.txt: not present here")


def test_present_hash_file_that_differs_is_refused(tmp_path):
    path = tmp_path / "hashes.txt"
    path.write_text(f"{'0' * 64}  data/x.parquet\n", encoding="utf-8")
    with pytest.raises(ol.InputHashError):
        orun.hash_file_state(config_with_hash_file(path))


def test_present_hash_file_equal_to_the_config_passes(tmp_path):
    path = tmp_path / "hashes.txt"
    sealed = CONFIG["inputs"]["sealed_table"]
    lines = [f"{sealed['sha256']}  {sealed['path']}"]
    lines += [f"{entry['sha256']}  {entry['path']}" for entry in CONFIG["inputs"]["tidy_entries"]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert orun.hash_file_state(config_with_hash_file(path))["present"] is True
