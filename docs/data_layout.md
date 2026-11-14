# Data layout

All data live under `data/`. `data/raw/` and `data/interim/` are not in git (`.gitignore`).

## Folders

| Folder | What it holds | Who writes it |
| --- | --- | --- |
| `data/raw/gee/<run_id>/` | Sentinel-2 extraction runs: `tidy/` parquet per site-year, `responses/`, `roi_geometries/`, `roi_areas.parquet`, `manifest.json`, `run_state.json` | `make gee-full` / `make gee-start` only; immutable once verified |
| `data/raw/usgs/<run_id>/` | USGS instantaneous values: `tidy/` parquet per site-year, `responses/`, `series_catalog.csv`, `missing_series.csv`, `manifest.json`, `run_state.json` | `make download-iv` only; immutable |
| `data/interim/` | Derived, rebuildable outputs: `gee_verify/<run_id>/`, `gee_logs/<run_id>.{log,pid}`, `matched/<run_id>/`, `gate_c/`, `usgs_scout/`, `width_cloud/`, `roi_connectivity/` | pipeline steps |
| `data/processed/` | Small frozen tables: `gate_c_table.csv`, `gate_c_table_iv.csv` | pipeline steps, through logged decisions |
| `data/external/` | Third-party inputs (empty at present) | by hand |

## Current runs

The current run per source is named in `config/data.yaml` (`current_runs`). Read-only make targets (`verify-gee`, `gee-status`, `gee-checks`, `match`, `gate-a`) use it unless `RUN_ID=` (or `GEE_RUN_ID=` for `match` and `gate-a`) is given. Targets that write (`gee-full`, `gee-start`, `gee-stop`, `harden-manifest`) and the USGS QC targets (`qc-iv`, `qc-rules`, which overwrite report tables) have no default and need an explicit `RUN_ID=`.

| Source | Current run | Folder |
| --- | --- | --- |
| Sentinel-2 (Earth Engine) | `gee_20261109` | `data/raw/gee/gee_20261109/` |
| USGS instantaneous values | `iv_20261104` | `data/raw/usgs/iv_20261104/` |

`config/matching.yaml` (`usgs_run_dir`) and `config/site_rules_iv.yaml` (`run_id`) still name `iv_20261104` directly. They are not edited; `tests/test_data_runs.py` fails if either one stops matching `config/data.yaml`.

## Folders the pipeline must not read

| Path | What it is | Why not |
| --- | --- | --- |
| `data/raw/gee/gee_20261109_old_backup/` | Partial copy of run `gee_20261109` taken during phase 1: 13 manifest files (24 sites, years 2025 and 2026), contains a `run.lock` | Its `manifest.json` and `run_state.json` say `run_id: gee_20261109`, not the folder name. `make verify-gee` prints a warning for it. Kept untouched as a backup |
| `data/raw/gee/gee_pilot_20261108/` | Pilot run: 2 sites (03378500, 06887500), years 2023 and 2025, 5 manifest files | Pilot only; read it only with an explicit `RUN_ID=gee_pilot_20261108` for pilot checks |
| `data/raw/gee/gee_20261109-20261113T104908Z-1-001.zip` | Google Drive download of `gee_20261109` (459 entries) | Archive, not a run folder; no code reads it |

## Naming rule for future runs

1. Run id = `<source>_<YYYYMMDD>` with the UTC start date (`gee_`, `iv_`); pilots `<source>_pilot_<YYYYMMDD>` (the default of `--mode pilot`). If two runs start on the same day, add `_b`, `_c`.
2. The folder name always equals `run_id` in `manifest.json` and `run_state.json`. `make verify-gee` fails otherwise.
3. Run ids are provenance ids: a run folder is never renamed and its manifest is never edited to change the id.
4. New backups, copies and archives go outside `data/raw/<source>/` (for example a separate backup disk). Existing ones stay where they are.
5. Code selects a run folder by its id, never by globbing `data/raw/<source>/*`.
6. A new current run is selected only by editing `config/data.yaml`, with a decision logged in `decisions.md`, followed by `make verify-gee`.
7. No symlinks under `data/raw/`.
