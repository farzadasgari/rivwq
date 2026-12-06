from __future__ import annotations

from pathlib import Path

import docx
from docx.shared import Pt

from rivwq.viz import fonts, tables

CAPTION_SUFFIX = ".caption.txt"


def set_font(cell, size_pt: float, family: str, bold: bool = False) -> None:
    for paragraph in cell.paragraphs:
        for run in paragraph.runs:
            run.font.size = Pt(size_pt)
            run.font.name = family
            run.font.bold = bold


def set_document_font(document, size_pt: float, family: str) -> None:
    normal = document.styles["Normal"].font
    normal.name = family
    normal.size = Pt(size_pt)


def add_part(document, part: tables.TablePart, size_pt: float, family: str) -> None:
    document.add_paragraph(part.title)
    frame = part.display
    table = document.add_table(rows=len(frame) + 1, cols=len(frame.columns))
    table.style = "Table Grid"
    for column, name in enumerate(frame.columns):
        cell = table.cell(0, column)
        cell.text = str(name)
        set_font(cell, size_pt, family, bold=True)
    for row_index, values in enumerate(frame.itertuples(index=False), start=1):
        for column, value in enumerate(values):
            cell = table.cell(row_index, column)
            cell.text = str(value)
            set_font(cell, size_pt, family)


def write(spec: tables.TableSpec, out_dir: Path, config: dict) -> dict:
    tables.check_table(spec, config)
    size_pt = config["tables"]["font_pt"]
    family = fonts.resolve(config).family
    document = docx.Document()
    set_document_font(document, size_pt, family)
    document.add_paragraph(spec.title)
    for part in spec.parts:
        add_part(document, part, size_pt, family)
    document.add_paragraph(spec.note)
    paths = {
        "docx": out_dir / f"{spec.name}.docx",
        "caption": out_dir / f"{spec.name}{CAPTION_SUFFIX}",
    }
    document.save(paths["docx"])
    paths["caption"].write_text(spec.note + "\n", encoding="utf-8")
    for part in spec.parts:
        path = out_dir / f"{spec.name}_{part.key}.csv"
        part.archive.to_csv(path, index=False)
        paths[f"archive_{part.key}"] = path
    return {"name": spec.name, "files": sorted(path.name for path in paths.values())}


def read_cells(path: Path) -> list[list[list[str]]]:
    document = docx.Document(str(path))
    return [[[cell.text for cell in row.cells] for row in table.rows] for table in document.tables]
