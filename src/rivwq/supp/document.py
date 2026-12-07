from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import docx
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from matplotlib import font_manager
from PIL import ImageFont

from rivwq.viz import fonts

EIGHTHS_PER_POINT = 8
TWIPS_PER_POINT = 20
POINTS_PER_INCH = 72
MEASURE_SIZE = 100
NEGATIVE_POWER = re.compile("\u207b[\u2070\u00b9\u00b2\u00b3\u2074-\u2079]+")
SUPERSCRIPT_DIGITS = str.maketrans(
    "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079", "0123456789"
)
EPSILON_PT = 0.01


@dataclass
class Block:
    header: list[str]
    rows: list[list[str]]
    label: str = ""
    numeric: set[int] = field(default_factory=set)
    shares: list[float] = field(default_factory=list)


@dataclass
class DocSpec:
    slug: str
    orientation: str
    blocks: list[Block]

    def texts(self) -> list[str]:
        found = []
        for block in self.blocks:
            found += [block.label, *block.header]
            for row in block.rows:
                found += row
        return [text for text in found if text]


def border(parent, edge: str, size_pt: float) -> None:
    element = OxmlElement(f"w:{edge}")
    element.set(qn("w:val"), "single" if size_pt > 0 else "nil")
    element.set(qn("w:sz"), str(round(size_pt * EIGHTHS_PER_POINT)))
    element.set(qn("w:space"), "0")
    element.set(qn("w:color"), "000000")
    parent.append(element)


def table_borders(table, config: dict) -> None:
    rule = config["document"]["rule_pt"]
    properties = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge, size in (
        ("top", rule["outer"]),
        ("left", 0),
        ("bottom", rule["outer"]),
        ("right", 0),
        ("insideH", 0),
        ("insideV", 0),
    ):
        border(borders, edge, size)
    properties.append(borders)


def cell_bottom_rule(cell, size_pt: float) -> None:
    properties = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    border(borders, "bottom", size_pt)
    properties.append(borders)


def fixed_layout(table) -> None:
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    table._tbl.tblPr.append(layout)


def cell_margin_pt(config: dict) -> float:
    return config["document"]["cell_margin_in"] * POINTS_PER_INCH


def cell_margins(table, config: dict) -> None:
    margin = OxmlElement("w:tblCellMar")
    twips = str(round(cell_margin_pt(config) * TWIPS_PER_POINT))
    for edge in ("left", "right"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:w"), twips)
        element.set(qn("w:type"), "dxa")
        margin.append(element)
    table._tbl.tblPr.append(margin)


def run_font(run, config: dict, bold: bool = False) -> None:
    spec = config["document"]
    run.font.name = spec["font"]
    run.font.size = Pt(spec["size_pt"])
    run.font.bold = bold
    fonts = run._element.get_or_add_rPr().get_or_add_rFonts()
    for key in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(key), spec["font"])


def write_cell(cell, text: str, config: dict, bold: bool, right: bool) -> None:
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = Pt(config["document"]["line_pt"])
    if right:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    position = 0
    for match in NEGATIVE_POWER.finditer(text):
        if match.start() > position:
            run_font(paragraph.add_run(text[position : match.start()]), config, bold)
        power = paragraph.add_run(power_text(match.group(0), config))
        run_font(power, config, bold)
        power.font.superscript = True
        position = match.end()
    if position < len(text):
        run_font(paragraph.add_run(text[position:]), config, bold)


def power_text(superscript: str, config: dict) -> str:
    return config["document"]["minus"] + superscript[1:].translate(SUPERSCRIPT_DIGITS)


def shown_text(text: str, config: dict) -> str:
    return NEGATIVE_POWER.sub(lambda match: power_text(match.group(0), config), text)


def missing_glyph_texts(spec: DocSpec, config: dict) -> list[str]:
    path = Path(face(config["document"]["font"], False).path)
    found = set()
    for text in spec.texts():
        found |= set(shown_text(text, config))
    return fonts.missing_glyphs("".join(sorted(found - {"\n"})), path)


def text_width_in(orientation: str, config: dict) -> float:
    page = config["document"]["page_in"]
    wide = page["height"] if orientation == "landscape" else page["width"]
    return wide - 2 * page["margin"]


@lru_cache(maxsize=4)
def face(family: str, bold: bool) -> ImageFont.FreeTypeFont:
    properties = font_manager.FontProperties(family=family, weight="bold" if bold else "normal")
    path = font_manager.findfont(properties, fallback_to_default=False)
    return ImageFont.truetype(path, MEASURE_SIZE)


def text_points(text: str, config: dict, bold: bool = False) -> float:
    spec = config["document"]
    font = face(spec["font"], bold)
    return font.getlength(text) * spec["size_pt"] / MEASURE_SIZE


def column_points(texts: list[str], config: dict) -> tuple[float, float, float]:
    padding = 2 * cell_margin_pt(config) + config["document"]["slack_pt"]
    header, body = texts[0], texts[1:]
    words = [text_points(word, config, True) for word in header.split()]
    for text in body:
        words += [text_points(word, config) for word in text.split()]
    lines = [text_points(line, config) + padding for text in body for line in text.split("\n")]
    least = max(words, default=0) + padding
    wanted = max(max(lines, default=0), least)
    overflow = sum(max(line - least, 0) for line in lines)
    return least, wanted, overflow


def spread(
    least: list[float], wanted: list[float], weights: list[float], width_pt: float
) -> list[float]:
    points = list(least)
    open_columns = [index for index, weight in enumerate(weights) if weight > 0]
    spare = width_pt - sum(points)
    while spare > EPSILON_PT and open_columns:
        total = sum(weights[index] for index in open_columns)
        still_open = []
        given = 0.0
        for index in open_columns:
            room = wanted[index] - points[index]
            share = min(room, spare * weights[index] / total)
            points[index] += share
            given += share
            if wanted[index] - points[index] > EPSILON_PT:
                still_open.append(index)
        spare -= given
        if given <= EPSILON_PT:
            break
        open_columns = still_open
    if spare > EPSILON_PT:
        total = sum(points)
        points = [value + spare * value / total for value in points]
    return points


def column_shares(block: Block, width_pt: float, config: dict) -> list[float]:
    if block.shares:
        total = sum(block.shares)
        return [share / total for share in block.shares]
    columns = [
        [block.header[index], *(row[index] for row in block.rows)]
        for index in range(len(block.header))
    ]
    sizes = [column_points(texts, config) for texts in columns]
    least = [size[0] for size in sizes]
    if sum(least) >= width_pt:
        return [value / sum(least) for value in least]
    points = spread(least, [size[1] for size in sizes], [size[2] for size in sizes], width_pt)
    total = sum(points)
    return [value / total for value in points]


def set_page(document, orientation: str, config: dict) -> None:
    page = config["document"]["page_in"]
    section = document.sections[0]
    if orientation == "landscape":
        section.orientation = WD_ORIENT.LANDSCAPE
        section.page_width = Inches(page["height"])
        section.page_height = Inches(page["width"])
    else:
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width = Inches(page["width"])
        section.page_height = Inches(page["height"])
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Inches(page["margin"]))


def labelled_header(block: Block) -> list[str]:
    if not block.label:
        return list(block.header)
    return [f"{block.label}  {block.header[0]}", *block.header[1:]]


def add_block(document, block: Block, orientation: str, config: dict) -> None:
    if document.tables:
        spacer = document.add_paragraph()
        spacer.paragraph_format.line_spacing = Pt(config["document"]["block_gap_pt"])
    table = document.add_table(rows=len(block.rows) + 1, cols=len(block.header))
    table.autofit = False
    table_borders(table, config)
    cell_margins(table, config)
    width = text_width_in(orientation, config)
    shares = column_shares(block, width * POINTS_PER_INCH, config)
    for column, title in enumerate(labelled_header(block)):
        cell = table.cell(0, column)
        write_cell(cell, title, config, True, column in block.numeric)
        cell_bottom_rule(cell, config["document"]["rule_pt"]["header"])
    for row_index, row in enumerate(block.rows, start=1):
        for column, value in enumerate(row):
            write_cell(table.cell(row_index, column), value, config, False, column in block.numeric)
    for column, share in enumerate(shares):
        table.columns[column].width = Inches(width * share)
        for cell in table.columns[column].cells:
            cell.width = Inches(width * share)
    fixed_layout(table)


def write(spec: DocSpec, path: Path, config: dict) -> Path:
    document = docx.Document()
    normal = document.styles["Normal"]
    normal.font.name = config["document"]["font"]
    normal.font.size = Pt(config["document"]["size_pt"])
    normal.paragraph_format.space_after = Pt(0)
    set_page(document, spec.orientation, config)
    body = document.element.body
    for paragraph in list(document.paragraphs):
        body.remove(paragraph._element)
    for block in spec.blocks:
        add_block(document, block, spec.orientation, config)
    closing = document.add_paragraph()
    closing.paragraph_format.line_spacing = Pt(1)
    document.save(str(path))
    return path


def read_cells(path: Path) -> list[list[list[str]]]:
    document = docx.Document(str(path))
    return [[[cell.text for cell in row.cells] for row in table.rows] for table in document.tables]


def fonts_and_page(path: Path) -> dict:
    document = docx.Document(str(path))
    section = document.sections[0]
    families = set()
    sizes = set()
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    for run in paragraph.runs:
                        families.add(run.font.name)
                        sizes.add(run.font.size.pt if run.font.size else None)
    return {
        "page_width_in": round(section.page_width.inches, 2),
        "page_height_in": round(section.page_height.inches, 2),
        "orientation": "landscape" if section.orientation == WD_ORIENT.LANDSCAPE else "portrait",
        "fonts": sorted(families),
        "sizes_pt": sorted(sizes),
    }
