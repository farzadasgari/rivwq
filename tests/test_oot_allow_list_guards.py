import os

import pandas as pd
import pytest

from rivwq.validation import oot_allow_list as oal
from tests import support_oot_inputs as soi


@pytest.fixture
def allowed(tmp_path):
    path = soi.write_sealed_table(tmp_path)
    allow = soi.allow_list(tmp_path, [path])
    return tmp_path, path, allow, soi.permit(allow, tmp_path)


def failing_reader(*args, **kwargs):
    raise AssertionError("the parser was called")


def test_exact_allow_listed_path_is_read_with_its_digest(allowed):
    _, path, allow, permit = allowed
    frame, digest = allow.read_parquet(path, permit, columns=["site_no"])
    assert len(frame) == len(soi.sealed_table())
    assert digest == soi.sha256(path)


def test_wrong_hash_refuses_before_any_parse(allowed):
    root, path, allow, permit = allowed
    table = soi.sealed_table()
    table.loc[0, "value"] = 99.0
    table.to_parquet(path, index=False)
    with pytest.raises(oal.HashMismatchError, match="differs"):
        allow.read_parquet(path, permit, reader=failing_reader)


def test_reader_parses_exactly_the_hashed_bytes(allowed):
    _, path, allow, permit = allowed
    seen = {}

    def reader(source, columns=None, filters=None):
        seen["bytes"] = source.getvalue()
        return pd.DataFrame()

    allow.read_parquet(path, permit, reader=reader)
    assert seen["bytes"] == path.read_bytes()


def test_relative_path_is_refused(allowed, monkeypatch):
    root, path, allow, permit = allowed
    monkeypatch.chdir(root)
    with pytest.raises(oal.PathRefusedError, match="not an absolute path"):
        allow.read_parquet(path.relative_to(root), permit, reader=failing_reader)


def test_parent_reference_is_refused(allowed):
    root, path, allow, permit = allowed
    tricky = path.parent / ".." / path.parent.name / path.name
    with pytest.raises(oal.PathRefusedError, match="parent reference"):
        allow.read_parquet(tricky, permit, reader=failing_reader)


def test_symlink_to_the_allowed_file_is_refused(allowed):
    root, path, allow, permit = allowed
    link = root / "link.parquet"
    link.symlink_to(path)
    with pytest.raises(oal.PathRefusedError):
        allow.read_parquet(link, permit, reader=failing_reader)


def test_allowed_name_reached_through_a_symlinked_folder_is_refused(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    path = soi.write_sealed_table(real)
    (tmp_path / "matched").symlink_to(path.parent)
    linked = tmp_path / "matched" / path.name
    allow = soi.allow_list(tmp_path, [linked])
    with pytest.raises(oal.PathRefusedError, match="symlink"):
        allow.read_parquet(linked, soi.permit(allow, tmp_path), reader=failing_reader)


def test_a_copy_at_another_path_is_refused(allowed):
    root, path, allow, permit = allowed
    copy = root / "copy" / path.name
    copy.parent.mkdir()
    copy.write_bytes(path.read_bytes())
    with pytest.raises(oal.PathRefusedError, match="not an exact allow-listed path"):
        allow.read_parquet(copy, permit, reader=failing_reader)


def test_entry_without_sha256_is_never_opened(tmp_path):
    path = soi.write_sealed_table(tmp_path)
    allow = soi.allow_list(
        tmp_path, [], extra=[{"name": "x", "path": str(path.relative_to(tmp_path)), "sha256": None}]
    )
    assert allow.entries == {}
    with pytest.raises(oal.PathRefusedError):
        allow.read_parquet(path, soi.permit(allow, tmp_path), reader=failing_reader)


@pytest.mark.parametrize("bad", [None, {"ledger_path": "x"}, "permit", object()])
def test_missing_or_wrong_permit_type_is_refused(allowed, bad):
    _, path, allow, _ = allowed
    with pytest.raises(oal.PermitError, match="SealedPermit"):
        allow.read_parquet(path, bad, reader=failing_reader)


def test_missing_ledger_is_refused(allowed):
    root, path, allow, permit = allowed
    os.remove(permit.ledger_path)
    with pytest.raises(oal.PermitError, match="does not exist"):
        allow.read_parquet(path, permit, reader=failing_reader)


def test_changed_ledger_is_refused(allowed):
    root, path, allow, permit = allowed
    permit.ledger_path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(oal.PermitError, match="ledger"):
        allow.read_parquet(path, permit, reader=failing_reader)


def test_changed_allow_list_config_is_refused(allowed):
    root, path, allow, permit = allowed
    allow.config_path.write_text(allow.config_path.read_text() + "extra: 1\n", encoding="utf-8")
    with pytest.raises(oal.PermitError, match="allow-list config"):
        allow.read_parquet(path, permit, reader=failing_reader)


def test_permit_is_checked_before_the_path(allowed):
    root, path, allow, _ = allowed
    with pytest.raises(oal.PermitError):
        allow.read_parquet("relative.parquet", None, reader=failing_reader)
