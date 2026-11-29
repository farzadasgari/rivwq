from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from rivwq.matching import primary
from rivwq.viz import checks, inputs, style

CAPTION_SUFFIX = ".caption.txt"


class OutDirError(ValueError):
    pass


@dataclass
class FigureSpec:
    name: str
    figure: object
    width_key: str
    messages: list[str]
    caption: str
    source: pd.DataFrame
    sources: list[str]
    input_groups: set = field(default_factory=set)
    plotted_groups: set = field(default_factory=set)
    series: dict = field(default_factory=dict)


def inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def assert_new_out_dir(path, config: dict, repo_root: Path) -> Path:
    target = Path(os.path.abspath(path))
    root = Path(os.path.abspath(repo_root))
    if target.exists():
        raise OutDirError(f"out dir already exists: {target}")
    if inside(target, root):
        allowed = [root / name for name in config["build"]["allowed_out_roots"]]
        if not any(inside(target, base) and target != base for base in allowed):
            raise OutDirError(f"out dir inside the repository must be under {allowed}: {target}")
    return target


def make_out_dir(path, config: dict, repo_root: Path) -> Path:
    target = assert_new_out_dir(path, config, repo_root)
    target.mkdir(parents=True)
    return target


def squint_message_pt(spec: FigureSpec, config: dict) -> float | None:
    if config["sizes_mm"][spec.width_key] != config["squint"]["width_mm"]:
        return None
    return config["type"]["sizes_pt"]["takeaway"]


def write_figure(spec: FigureSpec, out_dir: Path, config: dict) -> dict:
    checks.run_figure_checks(spec, config)
    build = config["build"]
    paths = {
        "vector": out_dir / f"{spec.name}.{build['vector_format']}",
        "raster": out_dir / f"{spec.name}.{build['raster_format']}",
        "source": out_dir / f"{spec.name}.csv",
        "caption": out_dir / f"{spec.name}{CAPTION_SUFFIX}",
    }
    spec.figure.savefig(paths["vector"], format=build["vector_format"])
    spec.figure.savefig(paths["raster"], format=build["raster_format"], dpi=build["raster_dpi"])
    spec.source.to_csv(paths["source"], index=False)
    paths["caption"].write_text(spec.caption + "\n", encoding="utf-8")
    plt.close(spec.figure)
    return {
        "name": spec.name,
        "width_mm": config["sizes_mm"][spec.width_key],
        "height_mm": round(spec.figure.get_size_inches()[1] * style.MM_PER_INCH, 1),
        "squint_message_pt": squint_message_pt(spec, config),
        "files": sorted(path.name for path in paths.values()),
    }


def write_checksums(out_dir: Path, config: dict) -> Path:
    list_path = out_dir / config["build"]["checksums"]
    lines = [
        f"{inputs.sha256_bytes(path.read_bytes())}  {path.name}"
        for path in sorted(out_dir.iterdir())
        if path.is_file() and path.name != list_path.name
    ]
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def write_provenance(out_dir: Path, config: dict, record: dict) -> Path:
    path = out_dir / config["build"]["provenance"]
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def git_record(repo_root: Path) -> dict:
    state = primary.git_state(repo_root)
    return {"head": state["head"], "dirty": state["dirty"], "dirty_files": state["dirty_files"]}
