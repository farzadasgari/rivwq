from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from matplotlib import font_manager
from matplotlib.ft2font import FT2Font

BOLD_STYLE = "Bold"


class FontMissingError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResolvedFont:
    family: str
    regular: Path
    bold: Path

    def files(self) -> list[Path]:
        return [self.regular, self.bold]

    def record(self) -> dict:
        return {
            "family": self.family,
            "files": [
                {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                for path in self.files()
            ],
        }


def find(family: str, weight: str) -> Path | None:
    properties = font_manager.FontProperties(family=family, weight=weight)
    try:
        path = Path(font_manager.findfont(properties, fallback_to_default=False))
    except ValueError:
        return None
    face = FT2Font(str(path))
    if face.family_name != family:
        return None
    if weight == "bold" and BOLD_STYLE not in face.style_name:
        return None
    if weight == "normal" and BOLD_STYLE in face.style_name:
        return None
    return path


@lru_cache(maxsize=8)
def resolve_candidates(candidates: tuple[str, ...], hint: str) -> ResolvedFont:
    for family in candidates:
        regular = find(family, "normal")
        bold = find(family, "bold")
        if regular is not None and bold is not None:
            return ResolvedFont(family, regular, bold)
    raise FontMissingError(
        f"none of the fonts {list(candidates)} is installed with a regular and a bold face; "
        f"install one, for example: {hint}"
    )


def resolve(config: dict) -> ResolvedFont:
    spec = config["type"]
    return resolve_candidates(tuple(spec["candidates"]), spec["install_hint"])


def missing_glyphs(text: str, path: Path) -> list[str]:
    face = FT2Font(str(path))
    return sorted(
        {char for char in text if not char.isspace() and face.get_char_index(ord(char)) == 0}
    )
