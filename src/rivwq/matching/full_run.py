from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rivwq.matching import (
    audits,
    full_counts,
    full_funnel,
    full_selection,
    gate_rule,
    readings,
    table,
)
from rivwq.matching import primary as primary_module
from rivwq.usgs import qc_rules

GEE_KEY_COLUMNS = [
    "system_index",
    "time_utc",
    "spacecraft",
    "mgrs_tile",
    "site_no",
    "roi",
    "erosion_px",
    "cloud_variant",
    "total_count",
    "valid_count",
    "valid_fraction",
    "has_cloud_score",
]
SENSITIVITY_COLUMNS = [
    "site_no",
    "site_layer",
    "cv_group",
    "target",
    "system_index",
    "time_utc",
    "utc_date",
    "value",
    "approval",
]
SENSITIVITY_NAME = "valid_gt_0"
PRIMARY_NAME = "primary"


def read_gee_site(gee_dir: Path, site_no: str, full: dict) -> pd.DataFrame:
    bands = [
        f"{b}_{r}"
        for b in full["reflectance_flag"]["bands"]
        for r in full["reflectance_flag"]["reducers"]
    ]
    paths = sorted((gee_dir / "tidy" / site_no).glob("*.parquet"))
    frames = [pd.read_parquet(path, columns=[*GEE_KEY_COLUMNS, *bands]) for path in paths]
    return pd.concat(frames, ignore_index=True)


def primary_mask(gee: pd.DataFrame, primary: dict) -> pd.Series:
    return (
        (gee["roi"] == primary["roi"])
        & (gee["erosion_px"] == primary["erosion_px"])
        & (gee["cloud_variant"] == primary["cloud_variant"])
    )


def verified_outputs(primary_dir: Path, full: dict, repo_root: Path) -> dict:
    manifest = json.loads(
        (primary_dir / full["paths"]["manifest_file"]).read_text(encoding="utf-8")
    )
    for name in ("gate", "sealed"):
        entry = manifest["outputs"][name]
        if primary_module.file_sha256(repo_root / entry["path"]) != entry["sha256"]:
            raise primary_module.IntegrityError(f"{name} file does not match the manifest")
    return manifest


def verdict_rows(label: str, gate: pd.DataFrame, sites: dict[str, dict], rule: dict) -> list[dict]:
    rows = []
    for target in rule["turbidity_do"]["targets"]:
        core_groups = sorted(
            {
                info["cv_group"]
                for info in sites.values()
                if info["layer"] == "core" and info["targets"].get(target)
            }
        )
        core = gate[(gate["site_layer"] == "core") & (gate["target"] == target)]
        by_group = core.groupby("cv_group").size().reindex(core_groups, fill_value=0)
        result = gate_rule.turbidity_do_verdict(by_group, len(core_groups), rule)
        rows.append({"configuration": label, "target": target, "kind": "core", **result})
    fchl = gate[gate["target"] == "fchl"].groupby("site_no").size()
    rows.append(
        {
            "configuration": label,
            "target": "fchl",
            "kind": "kansas_within_river",
            **gate_rule.fchl_verdict(fchl, rule),
        }
    )
    return rows


def regime_rows(label: str, gate: pd.DataFrame, rule: dict) -> list[dict]:
    threshold = rule["regime"]["turbidity_threshold_fnu"]
    turbidity = gate[gate["target"] == "turbidity"]
    rows = []
    for layer in ("core", "extended_caveat"):
        part = turbidity[turbidity["site_layer"] == layer]
        above = int((part["value"] > threshold).sum())
        rows.append(
            {
                "configuration": label,
                "site_layer": layer,
                "turbidity_rows": len(part),
                **gate_rule.regime_check(above, rule),
            }
        )
    return rows


def out_of_time_rows(sealed: pd.DataFrame, rule: dict) -> pd.DataFrame:
    scenarios = full_counts.approval_scenarios(sealed, rule)
    rows = []
    approved = scenarios[scenarios["scenario"] == "b_approved_only"]
    for target, part in approved.groupby("target"):
        core = int(part.loc[part["site_layer"] == "core", "rows"].sum())
        pooled = int(part["rows"].sum())
        rows.append(
            {
                "target": target,
                "approved_only_core_rows": core,
                **gate_rule.out_of_time_adequacy(pooled, rule),
            }
        )
    return pd.DataFrame(rows)


def read_levels(level_root: Path, site_no: str, levels: list[str], targets: list[str]) -> dict:
    columns = primary_module.matched_columns(targets)
    return {
        level: primary_module.read_matched(level_root / level, site_no, columns) for level in levels
    }


def collect_site(
    site: dict,
    context: dict,
    gate_rows: pd.DataFrame,
    sealed_rows: pd.DataFrame,
) -> dict:
    config, full, rule = context["config"], context["full"], context["rule"]
    primary = rule["primary"]
    valid_rule = primary["valid_fraction"]
    site_no = site["site_no"]
    gee = read_gee_site(context["gee_dir"], site_no, full)
    scenes = full_funnel.headline_scenes(gee, primary, valid_rule)
    mask = primary_mask(gee, primary)
    flags = full["reflectance_flag"]
    out = {
        "site_no": site_no,
        "scene_months": full_funnel.scene_months(scenes).assign(site_no=site_no),
        "flag_counts": full_funnel.reflectance_flag_counts(gee, flags, mask),
        "flagged_ids": full_funnel.flagged_scene_ids(gee, flags, mask),
        "scene_count": scenes["system_index"].nunique(),
        "scenes_outside_run": len(
            (set(gate_rows["system_index"]) | set(sealed_rows["system_index"]))
            - set(scenes["system_index"])
        ),
    }
    tidy = qc_rules.read_site(context["usgs_dir"], site_no)
    qc_config = context["qc_config"]
    level = primary["qc_level"]
    qc_none = full_funnel.with_no_qc_level(qc_config)
    parameters = table.site_parameters(site, config)
    summary, detail = [], full_funnel.scene_mask_reasons(scenes, site, rule)
    for target in context["targets"]:
        if not site["targets"].get(target):
            continue
        code = parameters[target]
        pre = full_funnel.nearest_matches(
            tidy, config, qc_none, full_funnel.NO_QC, code, scenes["time_utc"]
        )
        post = full_funnel.nearest_matches(tidy, config, qc_config, level, code, scenes["time_utc"])
        reasons = full_funnel.reading_reasons(tidy, qc_config, level, code)
        part_summary, part_detail = full_funnel.target_funnel(
            scenes, pre, post, reasons, site, target, config, rule
        )
        summary += part_summary
        detail += part_detail
    out["funnel"] = pd.DataFrame(summary)
    out["reasons"] = pd.DataFrame(detail)
    out.update(selection_for_site(site, context, tidy, scenes, gate_rows))
    out.update(variants_for_site(site, context))
    return out


def selection_for_site(
    site: dict, context: dict, tidy: pd.DataFrame, scenes: pd.DataFrame, gate_rows: pd.DataFrame
) -> dict:
    config, full, rule = context["config"], context["full"], context["rule"]
    settings = full["selection_audit"]
    level = rule["primary"]["qc_level"]
    discharge = full_selection.daily_values(
        tidy, context["qc_config"], level, config["parameters"]["discharge"], rule
    )
    rows, frames, loss = [], {}, pd.DataFrame()
    for target in rule["turbidity_do"]["targets"]:
        if not site["targets"].get(target):
            continue
        values = full_selection.daily_values(
            tidy, context["qc_config"], level, config["parameters"][target], rule
        )
        matched = gate_rows.loc[gate_rows["target"] == target, "utc_date"]
        dates = full_selection.stage_dates(scenes, matched, rule)
        threshold = rule["regime"]["turbidity_threshold_fnu"] if target == "turbidity" else None
        part_rows, frames[target] = full_selection.selection_rows(
            site, target, values, discharge, dates, settings, threshold
        )
        rows += part_rows
        if target == "turbidity":
            loss = full_selection.pixel_loss_by_decile(
                scenes, values, settings["decile_count"], rule
            )
            loss.insert(0, "site_no", site["site_no"])
            loss.insert(1, "site_layer", site["layer"])
    return {"selection": pd.DataFrame(rows), "selection_frames": frames, "pixel_loss": loss}


def variants_for_site(site: dict, context: dict) -> dict:
    full, rule = context["full"], context["rule"]
    targets = context["targets"]
    frames = read_levels(
        context["level_root"], site["site_no"], full["variants"]["qc_levels"], targets
    )
    counts = full_counts.variant_count_rows(frames, site, context["specs"], targets, rule)
    differences = full_counts.window_differences(
        frames[rule["primary"]["qc_level"]], rule, targets, full["variants"]["windows"]
    )
    sensitivity = primary_module.primary_rows(
        frames[rule["primary"]["qc_level"]],
        rule["primary"],
        rule["sensitivity"][SENSITIVITY_NAME]["valid_fraction"],
        targets,
    )
    sealed_start = pd.Timestamp(rule["periods"]["sealed_start"], tz="UTC")
    sensitivity = sensitivity[SENSITIVITY_COLUMNS] if not sensitivity.empty else sensitivity
    gate_part = (
        sensitivity[sensitivity["time_utc"] < sealed_start] if len(sensitivity) else sensitivity
    )
    scene_count = frames[rule["primary"]["qc_level"]]["system_index"].nunique()
    return {
        "variant_counts": counts,
        "window_differences": differences,
        "sensitivity_gate": gate_part,
        "interim_scene_count": scene_count,
    }


def concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [part for part in parts if part is not None and len(part)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def provisional_readings(context: dict, sites: dict[str, dict]) -> pd.DataFrame:
    config, rule = context["config"], context["rule"]
    year = config["audit"]["report_year"]
    rows = []
    for site_no, site in sorted(sites.items()):
        tidy = qc_rules.read_site(context["usgs_dir"], site_no)
        tidy = tidy[tidy["datetime_utc"].dt.year == year]
        flags = qc_rules.apply_level(tidy, context["qc_config"], rule["primary"]["qc_level"])
        counts = audits.provisional_counts(tidy, flags, config["provisional_status"])
        for target, code in table.site_parameters(site, config).items():
            if target not in context["targets"]:
                continue
            part = counts[counts["parameter_code"] == code]
            readings_total = int(part["rows"].sum())
            provisional = int(part["provisional_rows"].sum())
            rows.append(
                {
                    "site_no": site_no,
                    "target": target,
                    "year": year,
                    "readings_kept": readings_total,
                    "readings_provisional": provisional,
                    "provisional_share_readings": provisional / readings_total
                    if readings_total
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def run_reports(
    config: dict,
    full: dict,
    rule: dict,
    gee_run_id: str,
    primary_dir: Path,
    report_dir: Path,
    repo_root: Path,
    only_sites: list[str] | None = None,
) -> list[Path]:
    manifest = verified_outputs(primary_dir, full, repo_root)
    gate = pd.read_parquet(repo_root / manifest["outputs"]["gate"]["path"])
    sealed = full_counts.read_sealed_counts(repo_root / manifest["outputs"]["sealed"]["path"])
    sites = primary_module.site_infos(repo_root, config)
    targets = list(config["targets"])
    context = {
        "config": config,
        "full": full,
        "rule": rule,
        "targets": targets,
        "qc_config": qc_rules.load_config(),
        "gee_dir": repo_root / config["gee_root"] / gee_run_id,
        "usgs_dir": repo_root / config["usgs_run_dir"],
        "level_root": repo_root / config["output_root"] / gee_run_id,
        "specs": full_counts.variant_specs(rule, full),
    }
    selected = sorted(only_sites or sites)
    collected: dict[str, list] = {}
    for site_no in selected:
        site = sites[site_no]
        part = collect_site(
            site,
            context,
            gate[gate["site_no"] == site_no],
            sealed[sealed["site_no"] == site_no],
        )
        for key, value in part.items():
            collected.setdefault(key, []).append(value)
    return write_reports(
        config, full, rule, manifest, gate, sealed, sites, collected, context, report_dir
    )


def manifest_scene_total(manifest: dict) -> int:
    return int(sum(entry.get("scenes") or 0 for entry in manifest["files"]))


def funnel_file_mismatches(funnel: pd.DataFrame, gate: pd.DataFrame, sealed: pd.DataFrame) -> int:
    file_counts = pd.concat(
        [
            gate.groupby(["site_no", "target"])
            .size()
            .rename("file_rows")
            .reset_index()
            .assign(period="gate"),
            sealed.groupby(["site_no", "target"])
            .size()
            .rename("file_rows")
            .reset_index()
            .assign(period="sealed"),
        ]
    )
    merged = funnel.merge(file_counts, on=["site_no", "target", "period"], how="left")
    merged["file_rows"] = merged["file_rows"].fillna(0).astype(int)
    return int((merged["scenes_valid_target"] != merged["file_rows"]).sum())


def write_reports(
    config: dict,
    full: dict,
    rule: dict,
    manifest: dict,
    gate: pd.DataFrame,
    sealed: pd.DataFrame,
    sites: dict[str, dict],
    collected: dict,
    context: dict,
    report_dir: Path,
) -> list[Path]:
    prefix = full["paths"]["report_prefix"]
    targets = context["targets"]
    funnel = concat(collected["funnel"])
    mismatches = funnel_file_mismatches(funnel, gate, sealed)
    gee_manifest = json.loads((context["gee_dir"] / "manifest.json").read_text(encoding="utf-8"))
    checks = pd.DataFrame(
        [
            {"check": "funnel_final_rows_differ_from_file_rows", "violations": mismatches},
            {
                "check": "file_scenes_not_in_current_run",
                "violations": int(sum(collected["scenes_outside_run"])),
            },
            {
                "check": "scene_total_differs_from_gee_manifest",
                "violations": abs(
                    int(sum(collected["scene_count"])) - manifest_scene_total(gee_manifest)
                ),
            },
            {
                "check": "interim_scene_total_differs_from_gee_manifest",
                "violations": abs(
                    int(sum(collected["interim_scene_count"])) - manifest_scene_total(gee_manifest)
                ),
            },
        ]
    )
    if int(checks["violations"].sum()):
        raise primary_module.IntegrityError(checks.to_dict("records"))
    skeleton = full_counts.station_skeleton(sites, targets)
    tables = {
        "checks": checks,
        "counts_station_target": full_counts.counts_by_station(gate, sealed, skeleton),
        "counts_station_target_year": pd.concat(
            [
                full_counts.counts_by_year(gate).assign(period="gate"),
                full_counts.counts_by_year(sealed).assign(period="sealed"),
            ],
            ignore_index=True,
        ),
        "counts_cv_group": full_counts.group_counts(gate, rule),
        "counts_pooled": full_counts.pooled_counts(gate, rule),
        "estimated_vs_real": full_counts.estimated_versus_real(
            sites, gate, sealed, config["audit"]["report_year"]
        ),
        "funnel": funnel,
        "exclusion_reasons": concat(collected["reasons"]),
        "variant_counts": concat(collected["variant_counts"]),
        "window_differences": concat(collected["window_differences"]),
        "selection_summary": concat(collected["selection"]),
        "pixel_loss": concat(collected["pixel_loss"]),
        "reflectance_flags": concat(collected["flag_counts"]),
        "scene_months": concat(collected["scene_months"]),
        "provisional_2025_readings": provisional_readings(context, sites),
        "provisional_2025_matched": full_counts.provisional_matched(sealed),
        "out_of_time_scenarios": full_counts.approval_scenarios(sealed, rule),
        "out_of_time_scenarios_report_year": full_counts.approval_scenarios(
            sealed[sealed["utc_date"].dt.year == config["audit"]["report_year"]], rule
        ),
        "out_of_time_adequacy": out_of_time_rows(sealed, rule),
        "valid_pixel_distribution": full_counts.valid_pixel_distribution(
            pd.concat(
                [gate[full_counts.SEALED_COUNT_COLUMNS], sealed[full_counts.SEALED_COUNT_COLUMNS]]
            ),
            [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0],
        ),
    }
    tables["variant_summary"] = full_counts.variant_summary(tables["variant_counts"], rule)
    flagged = set().union(*collected["flagged_ids"])
    tables["reflectance_n"] = pd.concat(
        [
            full_funnel.flagged_n(gate, flagged, "gate"),
            full_funnel.flagged_n(sealed, flagged, "sealed"),
        ],
        ignore_index=True,
    )
    frames_by_site = dict(zip(collected["site_no"], collected["selection_frames"], strict=True))
    tables["selection_pooled"] = pooled_selection(frames_by_site, sites, full, rule)
    sensitivity_gate = concat(collected["sensitivity_gate"])
    tables["gate_a_verdict"] = pd.DataFrame(
        verdict_rows(PRIMARY_NAME, gate, sites, rule)
        + verdict_rows(SENSITIVITY_NAME, sensitivity_gate, sites, rule)
    )
    tables["gate_a_regime"] = pd.DataFrame(
        regime_rows(PRIMARY_NAME, gate, rule)
        + regime_rows(SENSITIVITY_NAME, sensitivity_gate, rule)
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, frame in tables.items():
        path = report_dir / f"{prefix}{name}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def pooled_selection(
    frames_by_site: dict[str, dict], sites: dict[str, dict], full: dict, rule: dict
) -> pd.DataFrame:
    rows = []
    settings = full["selection_audit"]
    core = [site_no for site_no in sorted(frames_by_site) if sites[site_no]["layer"] == "core"]
    for target in rule["turbidity_do"]["targets"]:
        parts = {
            site_no: frames_by_site[site_no][target]
            for site_no in core
            if target in frames_by_site[site_no]
        }
        if not parts:
            continue
        threshold = rule["regime"]["turbidity_threshold_fnu"] if target == "turbidity" else None
        rows += full_selection.pooled_rows(parts, target, settings, threshold)
    return pd.DataFrame(rows)


def load_context_objects() -> tuple[dict, dict, dict]:
    return readings.load_config(), primary_module.load_full_config(), gate_rule.load_rule()
