import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from rivwq.matching import primary as primary_module
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import splits as sp

SETTINGS = sp.load_config()
AUDIT = audit.load_config()
SCOPE = SETTINGS["scope"]
LADDER = SETTINGS["splits"]["leakage_ladder"]
SENSITIVITIES = SETTINGS["splits"]["sensitivities"]
KEYS = SCOPE["join_keys"]
TARGET = sp.headline_targets(SETTINGS)[0]
TABLE_PATH = sp.REPO_ROOT / AUDIT["table_path"]
ENTRY_POINT = sp.REPO_ROOT / "pipeline" / "validation_splits.py"
SYNTHETIC_GROUPS = 5
STATIONS_PER_GROUP = 2
DATES_PER_STATION = 40
DATE_POOL = 60
FIXTURE_SEED = 7
SHUFFLE_SEED = 11
needs_table = pytest.mark.skipif(not TABLE_PATH.exists(), reason="modelling table not present")


def synthetic_sites() -> dict[str, dict]:
    sites = {}
    for group in range(SYNTHETIC_GROUPS):
        for station in range(STATIONS_PER_GROUP):
            sites[f"s{group}{station}"] = {
                "layer": SCOPE["layer"],
                "cv_group": f"g{group}",
                "river_group": f"r{group}{station}",
                "basin_group": f"b{group}",
                "targets": {TARGET: True},
            }
    return sites


def synthetic_frame() -> pd.DataFrame:
    rng = np.random.default_rng(FIXTURE_SEED)
    first = pd.Timestamp(f"{SCOPE['training_first_year']}-01-01", tz="UTC")
    last = pd.Timestamp(f"{SCOPE['training_last_year']}-12-31", tz="UTC")
    pool = pd.date_range(first, last, periods=DATE_POOL).normalize()
    rows = []
    for site_no, info in synthetic_sites().items():
        for date in rng.choice(pool, size=DATES_PER_STATION, replace=False):
            rows.append(
                {
                    sp.SITE: site_no,
                    sp.TARGET: TARGET,
                    sp.DATE: pd.Timestamp(date),
                    "system_index": f"scene_{pd.Timestamp(date):%Y%m%d}",
                    sp.LAYER: SCOPE["layer"],
                    sp.CV_GROUP: info["cv_group"],
                    sp.QC_LEVEL: SCOPE["qc_level"],
                }
            )
    frame = pd.DataFrame(rows)
    frame.insert(0, sp.ROW_INDEX, np.arange(len(frame), dtype="int64"))
    return sp.prepare_metadata(frame, SETTINGS)


def shuffled(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sample(frac=1.0, random_state=SHUFFLE_SEED)


def logo(frame: pd.DataFrame, column: str = sp.CV_GROUP) -> sp.Split:
    return sp.logo_split(frame, "logo", TARGET, column)


def same_folds(first: list[sp.Fold], second: list[sp.Fold]) -> bool:
    if len(first) != len(second):
        return False
    return all(
        a.name == b.name
        and a.outer == b.outer
        and np.array_equal(a.train, b.train)
        and np.array_equal(a.test, b.test)
        for a, b in zip(first, second, strict=True)
    )


def labels_of(frame: pd.DataFrame, rows: np.ndarray, column: str) -> set:
    return set(frame.set_index(sp.ROW_INDEX).loc[rows, column])


def test_metadata_columns_hold_no_target_values_or_features():
    feature_names = {name for names in SETTINGS["features"]["sets"].values() for name in names}
    covariate_names = {"value", "temp_c", "q_cfs", "log_q_spec", "dlogq_24h", "stage_ft"}
    columns = set(sp.metadata_columns(SETTINGS))
    assert columns.isdisjoint(feature_names | covariate_names)
    assert set(KEYS) <= columns


def test_read_metadata_selects_columns_at_read_time(tmp_path):
    frame = synthetic_frame().drop(columns=[sp.ROW_INDEX, sp.YEAR])
    frame["value"] = 1.0
    frame["B4"] = 2.0
    path = tmp_path / "table.parquet"
    frame.to_parquet(path, index=False)
    read = sp.read_metadata(path, SETTINGS)
    assert "value" not in read.columns
    assert "B4" not in read.columns
    assert read[sp.ROW_INDEX].tolist() == list(range(len(frame)))


def test_duplicate_row_id_stops():
    frame = synthetic_frame()
    doubled = pd.concat([frame, frame.iloc[:1]]).drop(columns=sp.YEAR)
    with pytest.raises(sp.RowIdError):
        sp.prepare_metadata(doubled, SETTINGS)


def test_year_outside_training_period_stops():
    frame = synthetic_frame().drop(columns=sp.YEAR)
    frame.loc[frame.index[0], sp.DATE] = pd.Timestamp(
        f"{SCOPE['sealed_first_year']}-01-01", tz="UTC"
    )
    with pytest.raises(audit.DateRangeError):
        sp.prepare_metadata(frame, SETTINGS)


def test_leave_one_group_out_keeps_groups_apart():
    frame = synthetic_frame()
    split = logo(frame)
    sp.check_split(frame, split)
    assert len(split.folds) == SYNTHETIC_GROUPS
    for fold in split.folds:
        assert labels_of(frame, fold.test, sp.CV_GROUP) == {fold.name}
        assert fold.name not in labels_of(frame, fold.train, sp.CV_GROUP)


def test_leave_year_out_keeps_years_apart():
    frame = synthetic_frame()
    split = logo(frame, sp.YEAR)
    sp.check_split(frame, split)
    assert len(split.folds) == len(sp.training_years(SETTINGS))
    for fold in split.folds:
        assert labels_of(frame, fold.test, sp.YEAR).isdisjoint(
            labels_of(frame, fold.train, sp.YEAR)
        )


def test_synthetic_groups_share_dates_so_exclusion_is_tested():
    frame = synthetic_frame()
    with pytest.raises(sp.LeakageError):
        sp.assert_no_shared_dates(frame, logo(frame))


def test_same_date_exclusion_removes_every_shared_date():
    frame = synthetic_frame()
    headline = logo(frame)
    folds = sp.exclude_same_date(frame, headline.folds)
    split = sp.Split("same_date", TARGET, None, folds, headline.rows, sp.CV_GROUP)
    sp.check_split(frame, split)
    sp.assert_no_shared_dates(frame, split)
    dates = frame.set_index(sp.ROW_INDEX)[sp.DATE]
    for before, after in zip(headline.folds, folds, strict=True):
        dropped = np.setdiff1d(before.train, after.train)
        assert dates.loc[dropped].isin(dates.loc[before.test].unique()).all()
        assert np.array_equal(before.test, after.test)


def test_inner_folds_use_only_outer_training_rows():
    frame = synthetic_frame()
    outer = logo(frame)
    inner = sp.Split(
        "inner",
        TARGET,
        None,
        sp.inner_folds(frame, outer.folds, sp.CV_GROUP),
        outer.rows,
        sp.CV_GROUP,
        nested=True,
    )
    sp.assert_inner_within_outer(outer, inner)
    sp.assert_disjoint_rows(inner)
    sp.assert_disjoint_groups(frame, inner)
    assert len(inner.folds) == SYNTHETIC_GROUPS * (SYNTHETIC_GROUPS - 1)


@pytest.mark.parametrize("column", [sp.CV_GROUP, sp.YEAR, sp.SITE])
def test_group_splits_stable_under_row_reordering(column):
    frame = synthetic_frame()
    assert same_folds(logo(frame, column).folds, logo(shuffled(frame), column).folds)


def test_inner_and_same_date_stable_under_row_reordering():
    frame = synthetic_frame()
    other = shuffled(frame)
    outer = logo(frame).folds
    assert same_folds(
        sp.inner_folds(frame, outer, sp.CV_GROUP), sp.inner_folds(other, outer, sp.CV_GROUP)
    )
    assert same_folds(sp.exclude_same_date(frame, outer), sp.exclude_same_date(other, outer))


@pytest.mark.parametrize("seed", LADDER["seeds"])
def test_random_folds_stable_under_row_reordering_and_deterministic(seed):
    frame = synthetic_frame()
    folds = sp.random_k_fold(frame, LADDER["random_folds"], seed, KEYS)
    assert same_folds(folds, sp.random_k_fold(shuffled(frame), LADDER["random_folds"], seed, KEYS))
    assert same_folds(folds, sp.random_k_fold(frame, LADDER["random_folds"], seed, KEYS))


def test_random_folds_differ_between_ladder_seeds():
    frame = synthetic_frame()
    built = [
        sp.random_k_fold(frame, LADDER["random_folds"], seed, KEYS) for seed in LADDER["seeds"]
    ]
    for first in range(len(built)):
        for second in range(first + 1, len(built)):
            assert not same_folds(built[first], built[second])


def test_random_folds_partition_rows_with_config_fold_count():
    frame = synthetic_frame()
    folds = sp.random_k_fold(frame, LADDER["random_folds"], LADDER["seeds"][0], KEYS)
    split = sp.Split("random", TARGET, LADDER["seeds"][0], folds, sp.row_ids(frame), None)
    sp.check_split(frame, split)
    sp.assert_fold_count(split, LADDER["random_folds"])


def test_row_filters_remove_exactly_the_named_rows():
    frame = synthetic_frame()
    without_group = sp.without_values(frame, sp.CV_GROUP, ["g0"])
    assert set(frame[sp.CV_GROUP]) - set(without_group[sp.CV_GROUP]) == {"g0"}
    assert len(frame) - len(without_group) == int((frame[sp.CV_GROUP] == "g0").sum())
    without_site = sp.without_values(frame, sp.SITE, ["s11"])
    assert set(frame[sp.SITE]) - set(without_site[sp.SITE]) == {"s11"}
    assert len(frame) - len(without_site) == int((frame[sp.SITE] == "s11").sum())


def test_with_stations_adds_exactly_the_named_station():
    frame = synthetic_frame()
    base = frame[frame[sp.SITE] != "s40"]
    added = sp.with_stations(base, frame, ["s40"], SETTINGS, TARGET)
    extra = np.setdiff1d(sp.row_ids(added), sp.row_ids(base))
    assert np.array_equal(extra, sp.row_ids(frame[frame[sp.SITE] == "s40"]))
    assert np.array_equal(
        sp.row_ids(sp.with_stations(frame, frame, ["s40"], SETTINGS, TARGET)), sp.row_ids(frame)
    )


@pytest.mark.parametrize("field", list(sp.GROUPING_FIELDS.values()))
def test_river_and_basin_groupings_keep_groups_apart(field):
    frame = sp.with_site_field(synthetic_frame(), synthetic_sites(), field)
    split = logo(frame, field)
    sp.check_split(frame, split)
    assert len(split.folds) == frame[field].nunique()


def test_missing_site_field_stops():
    sites = synthetic_sites()
    del sites["s00"]["basin_group"]
    with pytest.raises(sp.MissingSiteField):
        sp.with_site_field(synthetic_frame(), sites, "basin_group")


def test_group_count_mismatch_stops():
    with pytest.raises(sp.GroupCountError):
        sp.assert_group_count(synthetic_frame(), SYNTHETIC_GROUPS + 1, TARGET)


def test_station_set_must_match_config_count():
    settings = {
        "scope": SCOPE,
        "targets": {
            TARGET: {
                "stations": f"{SCOPE['layer']}_g0",
                "station_count": 3,
                "excluded_stations": [],
            }
        },
    }
    sites = {key: value for key, value in synthetic_sites().items() if value["cv_group"] == "g0"}
    with pytest.raises(sp.StationSetError):
        sp.target_stations(sites, settings, TARGET)


def test_out_dir_inside_raw_data_is_refused():
    with pytest.raises(sp.OutDirError):
        sp.assert_out_dir_allowed(sp.RAW_DATA_DIR / "splits")


def leaky_group_split(frame: pd.DataFrame) -> sp.Split:
    folds = sp.random_k_fold(frame, LADDER["random_folds"], LADDER["seeds"][0], KEYS)
    return sp.Split("leaky", TARGET, None, folds, sp.row_ids(frame), sp.CV_GROUP)


def test_leaky_group_split_is_caught():
    frame = synthetic_frame()
    with pytest.raises(sp.LeakageError):
        sp.check_split(frame, leaky_group_split(frame))


def test_leaky_row_overlap_is_caught():
    frame = synthetic_frame()
    split = logo(frame)
    first = split.folds[0]
    leaky = sp.Fold(first.name, np.union1d(first.train, first.test[:1]), first.test)
    with pytest.raises(sp.LeakageError):
        sp.assert_disjoint_rows(sp.Split("leaky", TARGET, None, [leaky], split.rows, None))


def test_missing_test_row_is_caught():
    frame = synthetic_frame()
    split = logo(frame)
    first = split.folds[0]
    short = [sp.Fold(first.name, first.train, first.test[1:]), *split.folds[1:]]
    with pytest.raises(sp.LeakageError):
        sp.assert_test_partition(sp.Split("leaky", TARGET, None, short, split.rows, None))


def test_leaky_inner_folds_are_caught():
    frame = synthetic_frame()
    outer = logo(frame)
    leaky = [
        sp.Fold(fold.name, fold.train, fold.test, outer_fold.name)
        for outer_fold in outer.folds
        for fold in sp.leave_one_out(frame, sp.CV_GROUP)
    ]
    inner = sp.Split("leaky", TARGET, None, leaky, outer.rows, sp.CV_GROUP, nested=True)
    with pytest.raises(sp.LeakageError):
        sp.assert_inner_within_outer(outer, inner)


def test_wrong_fold_count_is_caught():
    with pytest.raises(sp.FoldCountError):
        sp.assert_fold_count(logo(synthetic_frame()), SYNTHETIC_GROUPS + 1)


def test_split_table_keeps_row_ids_next_to_positions():
    frame = synthetic_frame()
    table = sp.split_table(logo(frame), frame, KEYS)
    merged = table.merge(frame[[sp.ROW_INDEX, *KEYS]], on=sp.ROW_INDEX, suffixes=("", "_frame"))
    assert len(merged) == len(table)
    for key in KEYS:
        assert merged[key].equals(merged[f"{key}_frame"])
    assert set(table["role"]) == {sp.TRAIN, sp.TEST}


def test_entry_point_help_runs_nothing(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ENTRY_POINT), "--help"], capture_output=True, text=True, cwd=tmp_path
    )
    assert result.returncode == 0
    assert "--out-dir" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_entry_point_requires_out_dir(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ENTRY_POINT)], capture_output=True, text=True, cwd=tmp_path
    )
    assert result.returncode != 0
    assert "--out-dir" in result.stderr


@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    if not TABLE_PATH.exists():
        pytest.skip("modelling table not present")
    out_dir = tmp_path_factory.mktemp("splits")
    return {**sp.run(out_dir), "out_dir": out_dir}


def splits_named(run: dict, splitter: str, target: str) -> list[sp.Split]:
    return [s for s in run["splits"] if s.splitter == splitter and s.target == target]


@needs_table
def test_real_group_counts_match_config(real_run):
    for target in sp.headline_targets(SETTINGS):
        groups = real_run["universes"][target][sp.CV_GROUP].nunique()
        assert groups == SETTINGS["targets"][target]["cv_groups"]


@needs_table
def test_real_splits_pass_every_leakage_check(real_run):
    frame = real_run["frame"]
    for split in real_run["splits"]:
        sp.assert_disjoint_rows(split)
        if split.nested:
            continue
        labelled = frame
        if split.group_column in sp.GROUPING_FIELDS.values():
            labelled = sp.with_site_field(frame, real_run["sites"], split.group_column)
        sp.check_split(labelled, split)


@needs_table
def test_real_inner_folds_stay_inside_outer_training_rows(real_run):
    headline = f"headline_{SETTINGS['splits']['headline']['scheme']}"
    inner = f"inner_{SETTINGS['splits']['inner']['scheme']}"
    for target in sp.headline_targets(SETTINGS):
        [outer] = splits_named(real_run, headline, target)
        [nested] = splits_named(real_run, inner, target)
        sp.assert_inner_within_outer(outer, nested)
        expected = SETTINGS["targets"][target]["cv_groups"]
        assert len(nested.folds) == expected * (expected - 1)


@needs_table
def test_real_same_date_variant_shares_no_dates(real_run):
    for target in sp.headline_targets(SETTINGS):
        [split] = splits_named(real_run, "sensitivity_same_date_exclusion", target)
        sp.assert_no_shared_dates(real_run["frame"], split)


@needs_table
def test_real_fold_counts_match_config(real_run):
    years = len(sp.training_years(SETTINGS))
    for target in sp.headline_targets(SETTINGS):
        [headline] = splits_named(
            real_run, f"headline_{SETTINGS['splits']['headline']['scheme']}", target
        )
        assert len(headline.folds) == SETTINGS["targets"][target]["cv_groups"]
        randoms = splits_named(real_run, "leakage_ladder_random_5_fold", target)
        assert sorted(s.seed for s in randoms) == LADDER["seeds"]
        assert all(len(s.folds) == LADDER["random_folds"] for s in randoms)
        [year_out] = splits_named(real_run, "leakage_ladder_leave_year_out", target)
        assert len(year_out.folds) == years
    for target in sp.station_targets(SETTINGS):
        [station_out] = splits_named(real_run, f"{target}_leave_one_station_out", target)
        assert len(station_out.folds) == SETTINGS["splits"][target]["station_folds"]
        [year_out] = splits_named(real_run, f"{target}_leave_year_out", target)
        assert len(year_out.folds) == years


@needs_table
def test_real_station_target_uses_only_configured_stations(real_run):
    frame = real_run["frame"]
    core = sp.scope_rows(frame, SETTINGS)
    for target in sp.station_targets(SETTINGS):
        stations = sp.target_stations(real_run["sites"], SETTINGS, target)
        expected = sp.row_ids(core[(core[sp.TARGET] == target) & core[sp.SITE].isin(stations)])
        all_core = sp.row_ids(core[core[sp.TARGET] == target])
        assert np.array_equal(expected, all_core)
        assert len(stations) == SETTINGS["targets"][target]["station_count"]
        assert set(stations).isdisjoint(SETTINGS["targets"][target]["excluded_stations"])
        for split in [s for s in real_run["splits"] if s.target == target]:
            assert np.array_equal(split.rows, expected)
            assert labels_of(frame, split.rows, sp.SITE) == set(stations)


@needs_table
def test_real_row_filters_change_exactly_the_named_stations(real_run):
    frame = real_run["frame"]
    for target in sp.headline_targets(SETTINGS):
        base = real_run["universes"][target]
        for group in SENSITIVITIES["without_cv_groups"]:
            [split] = splits_named(real_run, f"sensitivity_without_cv_groups_{group}", target)
            removed = np.setdiff1d(sp.row_ids(base), split.rows)
            assert np.array_equal(removed, sp.row_ids(base[base[sp.CV_GROUP] == group]))
            assert group not in labels_of(frame, split.rows, sp.CV_GROUP)
        for station in SENSITIVITIES["without_stations"]:
            [split] = splits_named(real_run, f"sensitivity_without_stations_{station}", target)
            removed = np.setdiff1d(sp.row_ids(base), split.rows)
            assert np.array_equal(removed, sp.row_ids(base[base[sp.SITE] == station]))
        for station in SENSITIVITIES["with_stations"]:
            [split] = splits_named(real_run, f"sensitivity_with_stations_{station}", target)
            added = np.setdiff1d(split.rows, sp.row_ids(base))
            wanted = frame[
                (frame[sp.SITE] == station)
                & (frame[sp.TARGET] == target)
                & (frame[sp.QC_LEVEL] == SCOPE["qc_level"])
            ]
            assert np.array_equal(added, sp.row_ids(wanted))
            assert np.isin(sp.row_ids(base), split.rows).all()


@needs_table
def test_real_headline_stable_under_row_reordering(real_run):
    frame = shuffled(real_run["frame"])
    core = sp.scope_rows(frame, SETTINGS)
    for target in sp.headline_targets(SETTINGS):
        universe = core[core[sp.TARGET] == target]
        [headline] = splits_named(
            real_run, f"headline_{SETTINGS['splits']['headline']['scheme']}", target
        )
        assert same_folds(headline.folds, sp.leave_one_out(universe, sp.CV_GROUP))
        for split in splits_named(real_run, "leakage_ladder_random_5_fold", target):
            again = sp.random_k_fold(universe, LADDER["random_folds"], split.seed, KEYS)
            assert same_folds(split.folds, again)


@needs_table
def test_real_manifest_records_provenance_and_hashes(real_run):
    manifest = json.loads(real_run["manifest_path"].read_text(encoding="utf-8"))
    assert set(manifest["git"]) >= {"head", "dirty"}
    assert manifest["validation_config_sha256"] == primary_module.file_sha256(sp.CONFIG_PATH)
    [table_input] = manifest["inputs"]
    assert table_input["sha256"].startswith(AUDIT["expected_sha256_prefix"])
    assert "value" not in table_input["columns_read"]
    assert len(manifest["splits"]) == len(real_run["splits"])
    for entry in manifest["splits"]:
        assert primary_module.file_sha256(real_run["out_dir"] / entry["file"]) == entry["sha256"]
    lines = real_run["checksum_path"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(manifest["splits"])
