import pytest

from rivwq.viz import inputs
from tests import support_viz as sv


@pytest.fixture
def world(tmp_path):
    config, tables = sv.write_world(tmp_path)
    return tmp_path, config, tables


def test_guard_parses_a_file_whose_hash_matches(world):
    root, config, tables = world
    frame = sv.guard(root, config).csv("headline", "comparisons.csv")
    assert list(frame["comparison"]) == list(tables["headline"]["comparisons.csv"]["comparison"])


def test_guard_refuses_a_wrong_file_hash(world):
    root, config, _ = world
    config["inputs"]["headline"]["files_sha256"]["comparisons.csv"] = "0" * 64
    with pytest.raises(inputs.InputHashError):
        sv.guard(root, config).csv("headline", "comparisons.csv")


def test_guard_refuses_a_changed_file(world):
    root, config, _ = world
    path = root / "frozen" / "headline" / "comparisons.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(inputs.InputHashError):
        sv.guard(root, config).csv("headline", "comparisons.csv")


def test_guard_refuses_a_missing_file(world):
    root, config, _ = world
    (root / "frozen" / "headline" / "comparisons.csv").unlink()
    with pytest.raises(inputs.MissingInputError):
        sv.guard(root, config).csv("headline", "comparisons.csv")


def test_guard_refuses_a_wrong_list_hash_before_any_file(world):
    root, config, _ = world
    config["inputs"]["e1"]["list_sha256"] = "1" * 64
    with pytest.raises(inputs.InputHashError, match="sha256sums.txt"):
        sv.guard(root, config).csv("e1", "ext_e1_comparisons.csv")


def test_guard_refuses_a_file_that_differs_from_its_list_entry(world):
    root, config, _ = world
    path = root / "frozen" / "e1" / "ext_e1_comparisons.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(inputs.InputHashError, match="ext_e1_comparisons.csv"):
        sv.guard(root, config).csv("e1", "ext_e1_comparisons.csv")


def test_guard_refuses_an_unconfigured_file(world):
    root, config, _ = world
    with pytest.raises(inputs.UnknownInputError):
        sv.guard(root, config).csv("headline", "labels.csv")


@pytest.mark.parametrize(
    "name",
    [
        "data/interim/out_of_time/oot_v1/test_rows.parquet",
        "data/raw/usgs/file.csv",
        "data/interim/matched_overpass_sealed_2025_plus.csv",
        "x/gee_20261109_old_backup/a.csv",
        "drive.zip",
    ],
)
def test_refused_paths_are_never_opened(tmp_path, name):
    config, _ = sv.write_world(tmp_path)
    with pytest.raises(inputs.RefusedReadError):
        inputs.assert_read_allowed(tmp_path / name, config["refused_reads"], tmp_path)


def test_real_config_lists_a_hash_for_every_tier_a_file():
    config = sv.settings.load()
    for source in config["inputs"].values():
        hashes = source.get("files_sha256", {})
        assert all(len(digest) == 64 for digest in hashes.values())
        if "list" in source:
            assert len(source["list_sha256"]) == 64 and source["files"]
