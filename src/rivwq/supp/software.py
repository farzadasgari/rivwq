from __future__ import annotations

import re
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from packaging.markers import Marker

from rivwq.supp import document, sources

LOCK = ("environment", "uv.lock")
RUN_MANIFEST = ("runner", "run_manifest.json")
FIELD = "\x1f"
RECORD = "\x1e"
TAG_FORMAT = (
    FIELD.join(
        [
            "%(refname:short)",
            "%(objecttype)",
            "%(taggerdate:iso-strict)",
            "%(*objectname)",
            "%(contents)",
        ]
    )
    + RECORD
)
NAMED_CONFIG_LINE = re.compile(r"^(?P<file>config/\S+) sha256 (?P<digest>[0-9a-f]{64})$")
UNNAMED_CONFIG_LINE = re.compile(r"\bconfig sha256 (?P<digest>[0-9a-f]{64})$")


class VersionError(ValueError):
    pass


def lock_packages(guarded) -> dict[str, list[dict]]:
    lock = tomllib.loads(sources.raw_text(guarded, *LOCK))
    found: dict[str, list[dict]] = {}
    for package in lock["package"]:
        found.setdefault(package["name"], []).append(package)
    return found


def environment(python: str, platform: str) -> dict:
    return {
        "python_full_version": python,
        "python_version": ".".join(python.split(".")[:2]),
        "sys_platform": platform,
    }


def locked_version(packages: dict, name: str, python: str, platform: str) -> str:
    candidates = packages[name]
    if len(candidates) == 1:
        return candidates[0]["version"]
    where = environment(python, platform)
    matching = [
        package["version"]
        for package in candidates
        if any(Marker(marker).evaluate(where) for marker in package.get("resolution-markers", []))
    ]
    if len(matching) != 1:
        raise VersionError(f"{name} has {len(matching)} locked versions for Python {python}")
    return matching[0]


def computer_versions(guarded, config: dict) -> dict[str, dict[str, str]]:
    spec = config["software"]["computers"]
    manifest = sources.json_file(guarded, *RUN_MANIFEST)
    recorded = {"laptop": manifest["sessions"][-1]["versions"]}
    desktop_source = spec["desktop"]["versions_from"]
    recorded["desktop"] = sources.json_file(guarded, *desktop_source)["versions"]
    return recorded


def versions_frame(guarded, config: dict) -> pd.DataFrame:
    spec = config["software"]
    packages = lock_packages(guarded)
    recorded = computer_versions(guarded, config)
    platform = spec["platform"]
    rows = [
        {
            "component": spec["operating_system_label"],
            "laptop_model_fitting": spec["computers"]["laptop"]["operating_system"],
            "desktop_scoring": spec["computers"]["desktop"]["operating_system"],
            "source": spec["operating_system_source"],
        },
        {
            "component": "Python",
            "laptop_model_fitting": recorded["laptop"]["python"],
            "desktop_scoring": recorded["desktop"]["python"],
            "source": spec["recorded_source"],
        },
    ]
    for library in spec["libraries"]:
        found = {}
        for computer in ("laptop", "desktop"):
            locked = locked_version(
                packages, library["lock"], recorded[computer]["python"], platform
            )
            run_value = recorded[computer].get(library["lock"])
            if run_value is not None and run_value != locked:
                raise VersionError(f"{library['lock']} differs between the run record and uv.lock")
            found[computer] = locked
        in_run = all(library["lock"] in recorded[computer] for computer in ("laptop", "desktop"))
        rows.append(
            {
                "component": library["name"],
                "laptop_model_fitting": found["laptop"],
                "desktop_scoring": found["desktop"],
                "source": spec["both_source"] if in_run else spec["lock_source"],
            }
        )
    return pd.DataFrame(rows)


def utc_text(stamp: str) -> str:
    moment = datetime.fromisoformat(stamp).astimezone(UTC)
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def configuration_hashes(message: str) -> list[tuple[str, str]]:
    found = []
    for line in message.splitlines():
        line = line.strip()
        named = NAMED_CONFIG_LINE.match(line)
        if named:
            found.append((named["file"], named["digest"]))
            continue
        unnamed = UNNAMED_CONFIG_LINE.search(line)
        if unnamed:
            found.append(("", unnamed["digest"]))
    return found


def tag_records(repo_root: Path) -> list[dict]:
    listing = subprocess.run(
        ["git", "for-each-ref", "refs/tags", f"--format={TAG_FORMAT}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    records = []
    for chunk in listing.split(RECORD):
        chunk = chunk.strip("\n")
        if not chunk:
            continue
        name, kind, date, commit, message = chunk.split(FIELD, 4)
        records.append(
            {"name": name, "kind": kind, "date": date, "commit": commit, "message": message}
        )
    return records


def tags_frame(repo_root: Path, config: dict) -> pd.DataFrame:
    missing = config["software"]["not_recorded"]
    rows = []
    for record in tag_records(repo_root):
        if record["kind"] != "tag":
            continue
        hashes = configuration_hashes(record["message"])
        rows.append(
            {
                "tag_name": record["name"],
                "tagged_utc": utc_text(record["date"]),
                "commit": record["commit"],
                "configuration_file": "; ".join(name for name, _ in hashes if name),
                "sha256": "; ".join(digest for _, digest in hashes) if hashes else missing,
            }
        )
    return pd.DataFrame(rows).sort_values("tagged_utc", kind="mergesort").reset_index(drop=True)


def record_hash(guarded, item: dict, config: dict) -> tuple[str, str]:
    kind = item["kind"]
    words = config["software"]["hash_sources"]
    if kind == "file":
        source, file_name = item["source"].split("/", 1)
        guarded.verified_bytes(source, file_name)
        return sources.expected(guarded, source, file_name), words["file"]
    if kind == "list":
        guarded.checksum_list(item["source"])
        return guarded.source(item["source"])["list_sha256"], words["list"]
    if kind == "field":
        source, file_name = item["source"].split("/", 1)
        return sources.json_file(guarded, source, file_name)[item["field"]], words["field"]
    return config["software"]["not_recorded"], words["none"]


def hashes_frame(guarded, config: dict) -> pd.DataFrame:
    rows = []
    for item in config["software"]["records"]:
        digest, origin = record_hash(guarded, item, config)
        rows.append(
            {
                "record": item["record"],
                "file_path": item["file"],
                "sha256": digest,
                "hash_source": origin,
            }
        )
    return pd.DataFrame(rows)


def availability_frame(config: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"item": item["item"], "detail": item["value"]}
            for item in config["software"]["availability"]
        ]
    )


def software_parts(guarded, repo_root: Path, config: dict) -> dict[str, pd.DataFrame]:
    return {
        "a_versions": versions_frame(guarded, config),
        "b_tags": tags_frame(repo_root, config),
        "c_hashes": hashes_frame(guarded, config),
        "d_availability": availability_frame(config),
    }


def software_document(parts: dict, config: dict) -> document.DocSpec:
    spec = config["software"]["document"]
    short = spec["commit_digits"]
    versions = side_by_side(
        spec["version_groups"],
        [
            [r["component"], r["laptop_model_fitting"], r["desktop_scoring"]]
            for r in parts["a_versions"].to_dict("records")
            if r["component"] != config["software"]["operating_system_label"]
        ],
    )
    tags = [
        [r["tag_name"], r["tagged_utc"], r["commit"][:short], tag_hashes(r)]
        for r in parts["b_tags"].to_dict("records")
    ]
    hashes = [[r["record"], r["sha256"]] for r in parts["c_hashes"].to_dict("records")]
    availability = [[r["item"], r["detail"]] for r in parts["d_availability"].to_dict("records")]
    blocks = [
        document.Block(
            spec["header_a"] * spec["version_groups"],
            versions,
            spec["label_a"],
            shares=spec["shares_a"],
        ),
        document.Block(spec["header_b"], tags, spec["label_b"], shares=spec["shares_b"]),
        document.Block(spec["header_c"], hashes, spec["label_c"], shares=spec["shares_c"]),
        document.Block(spec["header_d"], availability, spec["label_d"], shares=spec["shares_d"]),
    ]
    return document.DocSpec("software", config["document"]["orientation"]["software"], blocks)


def side_by_side(groups: int, rows: list[list[str]]) -> list[list[str]]:
    height = -(-len(rows) // groups)
    width = len(rows[0])
    joined = []
    for index in range(height):
        line = []
        for group in range(groups):
            position = index + group * height
            line += rows[position] if position < len(rows) else [""] * width
        joined.append(line)
    return joined


def tag_hashes(record: dict) -> str:
    files = [name for name in record["configuration_file"].split("; ") if name]
    digests = record["sha256"].split("; ")
    if len(files) != len(digests):
        return "\n".join(digests)
    return "\n".join(f"{name} {digest}" for name, digest in zip(files, digests, strict=True))
