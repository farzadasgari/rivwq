import json

import pandas as pd
import pytest
from PIL import Image

from rivwq.viz import checks, fonts, output, settings, style

CONFIG = settings.load()


def test_out_dir_guard_refuses_an_existing_folder(tmp_path):
    with pytest.raises(output.OutDirError):
        output.assert_new_out_dir(tmp_path, CONFIG, tmp_path / "repo")


@pytest.mark.parametrize("inside", ["data/interim/new", "src/new", "results", "config/x"])
def test_out_dir_guard_refuses_repository_folders_outside_results(tmp_path, inside):
    with pytest.raises(output.OutDirError):
        output.assert_new_out_dir(tmp_path / inside, CONFIG, tmp_path)


def test_out_dir_guard_accepts_a_new_folder_under_results_or_outside(tmp_path):
    repo = tmp_path / "repo"
    assert output.assert_new_out_dir(repo / "results" / "figures" / "x", CONFIG, repo)
    assert output.assert_new_out_dir(tmp_path / "scratch" / "x", CONFIG, repo)


def small_spec() -> output.FigureSpec:
    fig = style.new_figure(CONFIG, "single", 60)
    ax = style.axes_mm(fig, 18, 14, 60, 40)
    ax.plot([1, 2], [1, 2])
    ax.set_ylabel("Dissolved oxygen ($\\mathregular{mg\\ L^{-1}}$)")
    title = "A title sentence."
    return output.FigureSpec(
        name="tiny",
        figure=fig,
        width_key="single",
        title=title,
        legend=f"{title} Status: pre-specified validation protocol, frozen before any model "
        "was run.",
        source=pd.DataFrame({"cv_group": ["taku"], "delta": [-0.5]}),
        sources=["headline"],
    )


def test_writer_writes_every_output_and_a_checksum_list(tmp_path):
    record = output.write_figure(small_spec(), tmp_path, CONFIG)
    assert set(record["files"]) == {
        "tiny.pdf",
        "tiny.eps",
        "tiny.png",
        "tiny.tiff",
        "tiny.csv",
        "tiny.legend.txt",
    }
    output.write_provenance(tmp_path, CONFIG, {"git_head": "abc", "git_dirty": True})
    listing = output.write_checksums(tmp_path, CONFIG).read_text(encoding="utf-8").splitlines()
    assert sorted(line.split()[1] for line in listing) == sorted(
        [*record["files"], "provenance.json"]
    )
    assert json.loads((tmp_path / "provenance.json").read_text())["git_dirty"] is True


def test_tiff_is_lzw_at_the_configured_dpi_without_alpha(tmp_path):
    output.write_figure(small_spec(), tmp_path, CONFIG)
    with Image.open(tmp_path / "tiny.tiff") as image:
        assert image.mode == "RGB"
        assert image.info["compression"] == "tiff_lzw"
        assert round(image.info["dpi"][0]) == CONFIG["build"]["tiff_dpi"]


def test_written_pdf_and_eps_embed_only_the_resolved_font(tmp_path):
    output.write_figure(small_spec(), tmp_path, CONFIG)
    font = fonts.resolve(CONFIG)
    assert checks.pdf_font_problems(tmp_path / "tiny.pdf", font) == []
    assert checks.eps_font_problems(tmp_path / "tiny.eps") == []


def test_source_csv_keeps_code_names(tmp_path):
    output.write_figure(small_spec(), tmp_path, CONFIG)
    assert pd.read_csv(tmp_path / "tiny.csv")["cv_group"].tolist() == ["taku"]


def test_git_record_has_head_and_dirty_flag():
    record = output.git_record(settings.REPO_ROOT)
    assert len(record["head"]) == 40 and isinstance(record["dirty"], bool)
