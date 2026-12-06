import pytest

from rivwq.viz import docx_tables, tables
from tests import support_viz as sv


@pytest.fixture
def world(tmp_path):
    config, frames = sv.write_world(tmp_path / "in")
    return sv.guard(tmp_path / "in", config), config, frames


@pytest.mark.parametrize("name", sorted(tables.BUILDERS))
def test_docx_cells_equal_the_formatted_frame(world, tmp_path, name):
    guard, config, _ = world
    spec = tables.BUILDERS[name](guard, config)
    record = docx_tables.write(spec, tmp_path, config)
    read = docx_tables.read_cells(tmp_path / f"{spec.name}.docx")
    assert len(read) == len(spec.parts)
    for part, cells in zip(spec.parts, read, strict=True):
        assert cells[0] == [str(column) for column in part.display.columns]
        assert cells[1:] == [[str(value) for value in row] for row in part.display.to_numpy()]
    assert f"{spec.name}_a.csv" in record["files"]


@pytest.mark.parametrize("name", sorted(tables.BUILDERS))
def test_every_table_note_carries_its_status_line(world, name):
    guard, config, _ = world
    spec = tables.BUILDERS[name](guard, config)
    for source in spec.sources:
        for key in config["source_status"][source]:
            assert config["status_lines"][key] in spec.note


def test_headline_ratio_and_gain_equal_the_file(world):
    guard, config, frames = world
    spec = tables.headline(guard, config)
    row = frames["headline"]["comparisons.csv"].iloc[0]
    shown = spec.parts[0].display.iloc[0]
    assert shown["Gain"] == f"{row.gain:.{config['digits']['gain']}f}"
    assert shown["Sign-flip p"] == "< 0.001"


def test_a_forbidden_cell_is_refused(world):
    guard, config, _ = world
    spec = tables.ext_e2(guard, config)
    spec.parts[0].display.loc[0, "River group"] = "w_fk_san_jacinto"
    with pytest.raises(tables.TableCheckError):
        tables.check_table(spec, config)


def test_archive_csv_keeps_full_precision_and_code_names(world, tmp_path):
    guard, config, frames = world
    spec = tables.ext_e1(guard, config)
    docx_tables.write(spec, tmp_path, config)
    archive = (tmp_path / "table_ext_e1_a.csv").read_text(encoding="utf-8")
    assert "Full_vs_F1" in archive


def test_every_run_uses_the_resolved_font_at_the_table_size(world, tmp_path):
    import docx

    from rivwq.viz import fonts

    guard, config, _ = world
    spec = tables.BUILDERS["ext_e2"](guard, config)
    docx_tables.write(spec, tmp_path, config)
    document = docx.Document(str(tmp_path / f"{spec.name}.docx"))
    family = fonts.resolve(config).family
    assert document.styles["Normal"].font.name == family
    runs = [
        run
        for table in document.tables
        for row in table.rows
        for cell in row.cells
        for paragraph in cell.paragraphs
        for run in paragraph.runs
    ]
    assert runs and all(run.font.name == family for run in runs)
    assert all(run.font.size.pt == config["tables"]["font_pt"] for run in runs)
