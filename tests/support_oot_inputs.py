from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rivwq.matching import table
from rivwq.usgs import qc_rules
from rivwq.validation import amendments as am
from rivwq.validation import covariates_overpass as cov
from rivwq.validation import gate_table_audit as audit
from rivwq.validation import oot_allow_list as oal
from tests import support_runner as support
from tests.support_matching import regular

REPO_ROOT = support.REPO_ROOT
COVARIATES = cov.load_config()
AUDIT = audit.load_config()
MATCHING = table.read_yaml(audit.MATCHING_PATH)
QC = qc_rules.load_config()
CODES = COVARIATES["series"]
SITES = ["06888990", "06892350"]
SCENES_PER_SITE = 14
SCENE_STEP_DAYS = 35
FIRST_DAYS = {"06888990": "2025-01-01", "06892350": "2025-01-20"}
SCENE_HOUR = 17


def scene_days(site_no: str) -> list[str]:
    first = pd.Timestamp(FIRST_DAYS[site_no])
    return [
        f"{first + pd.Timedelta(days=SCENE_STEP_DAYS * k):%Y-%m-%d}" for k in range(SCENES_PER_SITE)
    ]


SCENE_DAYS = {site_no: scene_days(site_no) for site_no in SITES}
FLAGGED_SCENE = ("06892350", SCENE_DAYS["06892350"][4])
NO_USGS_SCENE = ("06888990", SCENE_DAYS["06888990"][-1])
BOUNDARY_SCENE = ("06888990", SCENE_DAYS["06888990"][0])
BANDS = support.BANDS


def inputs() -> dict:
    return support.inputs()


def settings() -> dict:
    return inputs()["settings"]


def band_settings() -> dict:
    return am.band_source_settings(inputs()["amendments"], REPO_ROOT)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def allow_list(root: Path, paths: list[Path], extra: list[dict] | None = None) -> oal.AllowList:
    entries = [
        {"name": path.name, "path": str(path.relative_to(root)), "sha256": sha256(path)}
        for path in paths
    ]
    config = {"allowed": entries + (extra or [])}
    config_path = root / "allow.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return oal.AllowList.from_config(config, root, config_path)


def permit(allow: oal.AllowList, root: Path) -> oal.SealedPermit:
    ledger = root / "ledger.json"
    ledger.write_text('{"run": "synthetic"}\n', encoding="utf-8")
    return oal.SealedPermit(ledger, sha256(ledger), allow.config_sha256())


def scene_id(site_no: str, day: str) -> str:
    return f"S2_{site_no}_{day.replace('-', '')}"


def sealed_table() -> pd.DataFrame:
    sites = inputs()["sites"]
    rows = []
    for site_no in SITES:
        info = sites[site_no]
        for position, day in enumerate(SCENE_DAYS[site_no]):
            date = pd.Timestamp(day)
            rows.append(
                {
                    "site_no": site_no,
                    "target": "turbidity",
                    "utc_date": date,
                    "system_index": scene_id(site_no, day),
                    "site_layer": info["layer"],
                    "cv_group": info["cv_group"],
                    "qc_level": settings()["scope"]["qc_level"],
                    "time_utc": pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=SCENE_HOUR),
                    "approval": "provisional" if position % 3 == 0 else "approved",
                    "value": 10.0 + position,
                }
            )
    return pd.DataFrame(rows)


def write_sealed_table(root: Path) -> Path:
    path = root / "matched" / "matched_overpass_sealed_2025_plus.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    sealed_table().to_parquet(path, index=False)
    return path


def band_rows(site_no: str, day: str) -> dict:
    rng = np.random.default_rng(int(day.replace("-", "")) + int(site_no))
    row = {"site_no": site_no, "system_index": scene_id(site_no, day)}
    for band in BANDS:
        row[f"{band}_median"] = float(rng.uniform(200, 2000))
        row[f"{band}_mean"] = float(rng.uniform(200, 2000))
    if (site_no, day) == FLAGGED_SCENE:
        row["B4_median"] = 20000.0
    return row


def write_band_files(root: Path) -> list[Path]:
    band = band_settings()
    paths = []
    for site_no in SITES:
        frame = pd.DataFrame([band_rows(site_no, day) for day in SCENE_DAYS[site_no]])
        frame["year"] = frame["system_index"].str[-8:-4].astype(int)
        for key, value in band["variant"].items():
            frame[key] = value
        frame[band["offset_check_column"]] = "05.11"
        for year, part in frame.groupby("year"):
            folder = root / "gee" / site_no
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / band["file_pattern"].format(site_no=site_no, year=year)
            part.drop(columns="year").to_parquet(path, index=False)
            paths.append(path)
    return sorted(paths)


def site_series(site_no: str, days: list[str]) -> pd.DataFrame:
    parts = []
    for day in days:
        start = pd.Timestamp(day, tz="UTC") - pd.Timedelta(days=2)
        count = 4 * 24 * 4
        base = np.arange(count, dtype=float)
        for name, offset in (("temperature", 10.0), ("discharge", 500.0), ("stage", 4.0)):
            parts.append(
                regular(start, count, "15min", code=CODES[name], site=site_no, values=offset + base)
            )
    return pd.concat(parts, ignore_index=True)


def write_usgs_files(root: Path) -> dict[str, list[Path]]:
    written = {}
    for site_no in SITES:
        days = [day for day in SCENE_DAYS[site_no] if (site_no, day) != NO_USGS_SCENE]
        series = site_series(site_no, days)
        years = series["datetime_utc"].dt.year
        folder = root / "usgs" / "tidy" / site_no
        folder.mkdir(parents=True, exist_ok=True)
        written[site_no] = []
        for year in sorted(set(years) | {2024}):
            path = folder / COVARIATES["tidy_file_pattern"].format(site_no=site_no, year=year)
            series[years == year].to_parquet(path, index=False)
            written[site_no].append(path)
    return written
