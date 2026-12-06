from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from rivwq.matching import primary
from rivwq.viz import checks, fonts, inputs, style


class OutDirError(ValueError):
    pass


@dataclass
class FigureSpec:
    name: str
    figure: object
    width_key: str
    title: str
    legend: str
    source: pd.DataFrame
    sources: list[str]
    status: list[str] = field(default_factory=list)
    input_groups: set = field(default_factory=set)
    plotted_groups: set = field(default_factory=set)
    series: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)
    contrasts: list = field(default_factory=list)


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


def rgb_image(fig, dpi: int) -> np.ndarray:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    buffer.seek(0)
    with Image.open(buffer) as image:
        return np.asarray(image.convert("RGB"))


def write_tiff(fig, path: Path, config: dict) -> None:
    build = config["build"]
    pixels = rgb_image(fig, build["tiff_dpi"])
    Image.fromarray(pixels).save(
        path, compression=build["tiff_compression"], dpi=(build["tiff_dpi"], build["tiff_dpi"])
    )


def figure_paths(name: str, out_dir: Path, config: dict) -> dict[str, Path]:
    build = config["build"]
    paths = {kind: out_dir / f"{name}.{kind}" for kind in build["vector_formats"]}
    paths["png"] = out_dir / f"{name}.{build['raster_format']}"
    paths["tiff"] = out_dir / f"{name}.tiff"
    paths["source"] = out_dir / f"{name}.csv"
    paths["legend"] = out_dir / f"{name}{build['legend_suffix']}"
    return paths


def write_figure(spec: FigureSpec, out_dir: Path, config: dict) -> dict:
    font = fonts.resolve(config)
    passed = checks.run_figure_checks(spec, font, config)
    build = config["build"]
    paths = figure_paths(spec.name, out_dir, config)
    for kind in build["vector_formats"]:
        spec.figure.savefig(paths[kind], format=kind, dpi=build["vector_raster_dpi"])
    spec.figure.savefig(paths["png"], format=build["raster_format"], dpi=build["raster_dpi"])
    write_tiff(spec.figure, paths["tiff"], config)
    checks.check_written_fonts(paths["pdf"], paths["eps"], font)
    spec.source.to_csv(paths["source"], index=False)
    paths["legend"].write_text(spec.legend + "\n", encoding="utf-8")
    width_mm, height_mm = style.figure_mm(spec.figure)
    plt.close(spec.figure)
    return {
        "name": spec.name,
        "width_mm": round(width_mm, 1),
        "height_mm": round(height_mm, 1),
        "legend_words": len(spec.legend.split()),
        "checks_passed": [*passed, "fonts embedded in PDF and EPS"],
        "notes": spec.notes,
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
