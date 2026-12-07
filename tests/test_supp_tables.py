import hashlib

import pandas as pd
import pytest

from rivwq.supp import build, cells, document, parts, rules, rules_tables, settings, sources
from rivwq.viz import inputs

REFUSED = {
    "name_markers": ["predictions"],
    "suffixes": [".parquet"],
    "folder_prefixes": ["data/raw/"],
}
SOURCE_TEXT = (
    "site_no,target,value,flag\n"
    "01184000,turbidity,-1.2345678901,True\n"
    "040851385,fchl,1234567.5,False\n"
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def guarded_source(tmp_path, text: str = SOURCE_TEXT, expected: str | None = None):
    folder = tmp_path / "data"
    folder.mkdir(exist_ok=True)
    (folder / "table.csv").write_text(text, encoding="utf-8")
    config = {
        "inputs": {"src": {"dir": "data", "files_sha256": {"table.csv": expected or digest(text)}}},
        "refused_reads": REFUSED,
    }
    return sources.guard(config, tmp_path)


@pytest.fixture(scope="module")
def config():
    return settings.load()


@pytest.fixture(scope="module")
def words(config):
    found = cells.build_words(config, settings.figure_words())
    found.orders["sets"] = list(config["display_order"]["sets"])
    found.station_order = ["040851385", "01184000"]
    return found


def test_guard_reads_a_matching_file_as_text(tmp_path):
    frame = sources.text_table(guarded_source(tmp_path), "src", "table.csv")
    assert list(frame["site_no"]) == ["01184000", "040851385"]
    assert list(frame["value"]) == ["-1.2345678901", "1234567.5"]


def test_guard_refuses_a_wrong_hash(tmp_path):
    guarded = guarded_source(tmp_path, expected="0" * 64)
    with pytest.raises(inputs.InputHashError):
        sources.text_table(guarded, "src", "table.csv")


def test_guard_refuses_a_missing_file(tmp_path):
    guarded = guarded_source(tmp_path)
    (tmp_path / "data" / "table.csv").unlink()
    with pytest.raises(inputs.MissingInputError):
        sources.text_table(guarded, "src", "table.csv")


def test_csv_writer_keeps_source_values_and_writes_flags(tmp_path, config):
    frame = sources.text_table(guarded_source(tmp_path), "src", "table.csv")
    path = cells.write_csv(frame, tmp_path / "out.csv", config)
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(back["value"]) == ["-1.2345678901", "1234567.5"]
    assert list(back["site_no"]) == ["01184000", "040851385"]
    assert list(back["flag"]) == ["true", "false"]
    text = path.read_text(encoding="utf-8")
    assert "−" not in text
    assert "1,234" not in text


def test_csv_writer_refuses_true_minus_and_thousands(tmp_path, config):
    with pytest.raises(cells.CellFormatError):
        cells.write_csv(pd.DataFrame({"value": ["−1.5"]}), tmp_path / "a.csv", config)
    with pytest.raises(cells.CellFormatError):
        cells.write_csv(pd.DataFrame({"value": ["1,234"]}), tmp_path / "b.csv", config)
    with pytest.raises(cells.CellFormatError):
        cells.write_csv(pd.DataFrame({"value": ["nan"]}), tmp_path / "c.csv", config)


def test_document_numbers_use_true_minus_commas_and_stated_decimals(config):
    assert cells.decimal("-1.67649", "delta", config) == "−1.676"
    assert cells.decimal("-0.0004", "delta", config) == "0.000"
    assert cells.count("10347", config) == "10,347"
    assert cells.count("55674532.0", config) == "55,674,532"
    assert cells.percent("0.239", config) == "23.9%"
    assert cells.interval("-1.8544", "-0.9981", "delta", config) == "−1.854 to −0.998"
    assert cells.with_interval("-1.676", "-1.798", "-1.502", "delta", config) == (
        "−1.676 (−1.798 to −1.502)"
    )
    with pytest.raises(cells.CellFormatError):
        cells.count("2.5", config)


def test_count_keeps_the_comma_from_five_digits_only(config):
    assert cells.count("9999", config) == "9999"
    assert cells.count("7560", config) == "7560"
    assert cells.count("10000", config) == "10,000"
    assert cells.count("426500", config) == "426,500"


def test_whole_valued_counts_show_without_a_decimal(config):
    assert cells.count("4916.0", config) == "4916"
    assert cells.count("43.0", config) == "43"


@pytest.mark.parametrize(
    "word",
    [
        "Gate B",
        "rows_gate",
        "GO",
        "NO-GO",
        "core layer",
        "cv_group",
        "D37",
        "CC-18",
        "PLAN v2",
        "prereg-oot-v1",
        "frozen-extension-v1",
        "pre-registered",
        "registered",
        "Full is better",
        "the first set",
    ],
)
def test_text_rule_refuses_each_forbidden_word(word, config):
    frame = pd.DataFrame({"note": [word]})
    with pytest.raises(rules.TextRuleError):
        rules.assert_clean_frame(frame, "stations", config)


def test_text_rule_accepts_paper_words(config):
    frame = pd.DataFrame(
        {"note": ["score", "scores", "aggregated", "Gauge", "met with one condition weak"]}
    )
    rules.assert_clean_frame(frame, "stations", config)


def test_text_rule_exempts_only_the_software_identifier_columns(config):
    tags = pd.DataFrame(
        {"tag_name": ["prereg-oot-v1"], "sha256": ["ab"], "file_path": ["gate_b/x"]}
    )
    rules.assert_clean_frame(tags, "software", config)
    with pytest.raises(rules.TextRuleError):
        rules.assert_clean_frame(tags, "oot_main", config)
    other = pd.DataFrame({"record": ["prereg-oot-v1"]})
    with pytest.raises(rules.TextRuleError):
        rules.assert_clean_frame(other, "software", config)


def test_table_map_holds_24_tables_each_number_and_slug_once(config):
    slugs = settings.check_table_map(config)
    assert len(slugs) == 24
    numbers = [config["tables"][slug]["number"] for slug in slugs]
    assert numbers == [f"S{index}" for index in range(1, 25)]
    assert len(set(slugs)) == 24
    assert len(settings.document_tables(config)) == 6


def test_table_map_refuses_a_repeated_number(config):
    broken = {**config, "tables": {**config["tables"]}}
    broken["tables"]["screening"] = {"number": "S1", "form": "csv"}
    with pytest.raises(settings.TableMapError):
        settings.check_table_map(broken)


def test_column_dictionary_covers_every_configured_column(config):
    known = set(config["columns"])
    for slug, specs in config["parts"].items():
        for spec in specs:
            for piece in spec.get("sources", [spec]):
                for item in piece["columns"]:
                    assert item[0] in known, f"{slug}: {item[0]}"
    for column in [*config["screening"]["columns"], *build.DICTIONARY_COLUMNS]:
        assert column in known


def test_column_dictionary_refuses_an_unknown_column(config):
    with pytest.raises(build.DictionaryError):
        build.dictionary_rows("supp_x.csv", pd.DataFrame({"not_a_column": ["1"]}), config)


def test_part_engine_maps_words_sorts_and_keeps_numbers(tmp_path, words):
    guarded = guarded_source(tmp_path)
    spec = {
        "source": "src/table.csv",
        "filter": {"target": ["turbidity", "fchl"]},
        "columns": [
            ["station_number", "site_no", "station"],
            ["target", "target", "targets"],
            ["value", "value"],
        ],
        "sort": ["station_number"],
    }
    frame = parts.build(spec, guarded, words)
    assert list(frame["station_number"]) == ["040851385", "01184000"]
    assert list(frame["target"]) == ["chlorophyll fluorescence", "turbidity"]
    assert list(frame["value"]) == ["1234567.5", "-1.2345678901"]


def test_part_engine_refuses_an_unknown_word(tmp_path, words):
    guarded = guarded_source(tmp_path)
    spec = {"source": "src/table.csv", "columns": [["learner", "target", "learners"]]}
    with pytest.raises(cells.UnknownValueError):
        parts.build(spec, guarded, words)


GROUP_RULES = {
    "turbidity_do": {
        "go_pooled_min_rows": 500,
        "no_go_pooled_below_rows": 200,
        "go_groups_floor": 8,
        "go_groups_share_of_core_groups": 0.75,
        "no_go_groups_below": 8,
        "max_group_share": 0.25,
    },
    "fchl": {"go_pooled_min_rows": 150, "go_min_stations": 3},
}


def unit_row(rows, evaluable, core, share):
    required = max(8, -(-3 * core // 4))
    return {
        "pooled_rows": str(rows),
        "evaluable_groups": f"{evaluable}.0",
        "required_evaluable_groups": f"{required}.0",
        "core_bearing_groups": f"{core}.0",
        "largest_group_share": str(share),
    }


def test_sufficiency_outcomes_follow_the_written_criteria():
    rows = {
        "row_unit_registered": unit_row(600, 11, 11, 0.287),
        "overpass_unit": unit_row(450, 11, 11, 0.24),
    }
    found = rules_tables.criteria_rows("dissolved_oxygen", rows, GROUP_RULES, {})
    outcomes = {item["criterion"]: item["outcomes"] for item in found}
    assert outcomes["pooled_rows"] == {"row_unit_registered": "met", "overpass_unit": "weak"}
    assert outcomes["evaluable_groups"]["overpass_unit"] == "met"
    assert outcomes["largest_group_share"] == {
        "row_unit_registered": "weak",
        "overpass_unit": "met",
    }


def test_sufficiency_refuses_a_wrong_required_group_count():
    row = unit_row(600, 11, 11, 0.2)
    row["required_evaluable_groups"] = "10.0"
    with pytest.raises(rules_tables.OutcomeMismatchError):
        rules_tables.criteria_rows(
            "turbidity", {"row_unit_registered": row, "overpass_unit": row}, GROUP_RULES, {}
        )


def test_governing_outcome_is_the_less_favourable(config):
    weak = "met with one condition weak"
    assert rules_tables.less_favourable("met", weak, config) == weak
    assert rules_tables.less_favourable(weak, "not met", config) == "not met"
    assert rules_tables.less_favourable("met", "met", config) == "met"
    shown = config["sufficiency"]["outcome_words"]
    assert rules_tables.met_or_not("100", 100, shown) == "met"
    assert rules_tables.met_or_not("99", 100, shown) == "not met"


def test_figures_guard_fails_when_a_file_changes(tmp_path):
    folder = tmp_path / "figures_v8"
    folder.mkdir()
    (folder / "m1.png").write_bytes(b"one")
    before = build.folder_hashes(folder)
    assert build.guard_result(before, build.folder_hashes(folder)) == "PASS"
    (folder / "m1.png").write_bytes(b"two")
    assert build.guard_result(before, build.folder_hashes(folder)) == "FAIL"
    assert build.guard_result({}, {}) == "FAIL"


def test_out_dir_refuses_the_figures_folder_and_an_existing_folder(tmp_path, config):
    with pytest.raises(build.RefusedBuildError):
        build.make_out_dir(tmp_path / "results" / "figures" / "x", config, tmp_path)
    with pytest.raises(build.RefusedBuildError):
        build.make_out_dir(tmp_path / "results" / "other", config, tmp_path)
    made = build.make_out_dir(tmp_path / "results" / "tables" / "supp_test", config, tmp_path)
    with pytest.raises(build.RefusedBuildError):
        build.make_out_dir(made, config, tmp_path)


def test_document_fragment_has_table_only_font_and_rules(tmp_path, config):
    block = document.Block(["Target", "δ"], [["turbidity", "−1.676"]], label="A")
    path = document.write(
        document.DocSpec("demo", "landscape", [block]), tmp_path / "d.docx", config
    )
    found = document.fonts_and_page(path)
    assert found["fonts"] == ["Liberation Sans"]
    assert found["sizes_pt"] == [8.0]
    assert found["orientation"] == "landscape"
    assert document.read_cells(path) == [[["A  Target", "δ"], ["turbidity", "−1.676"]]]


def test_document_writes_inverse_units_as_superscript_and_checks_glyphs(tmp_path, config):
    block = document.Block(["Unit"], [["mg L⁻¹"]])
    spec = document.DocSpec("demo", "portrait", [block])
    assert document.missing_glyph_texts(spec, config) == []
    path = document.write(spec, tmp_path / "u.docx", config)
    assert document.read_cells(path) == [[["Unit"], ["mg L−1"]]]
    assert document.missing_glyph_texts(
        document.DocSpec("x", "portrait", [document.Block(["✓"], [])]), config
    ) == ["✓"]


def test_each_target_shows_its_own_threshold(config):
    rules_config = {
        **GROUP_RULES,
        "regime": {"min_pooled_rows": 30, "turbidity_threshold_fnu": 200.0},
        "out_of_time": {"approved_only_co_primary_below_rows": 100},
    }
    assert "150" in rules_tables.threshold_text("fchl_pooled_rows", rules_config, config)
    assert "500" not in rules_tables.threshold_text("fchl_pooled_rows", rules_config, config)
    assert "500" in rules_tables.threshold_text("pooled_rows", rules_config, config)
    rows = {"row_unit_registered": {"pooled_rows": "149", "stations_with_enough_rows": "4.0"}}
    rows["overpass_unit"] = rows["row_unit_registered"]
    found = rules_tables.criteria_rows("fchl", rows, rules_config, {})
    assert [item["criterion"] for item in found] == ["fchl_pooled_rows", "stations_with_30_rows"]
    assert found[0]["outcomes"]["overpass_unit"] == "not_met"


def test_document_cell_margin_is_set_on_both_sides(tmp_path, config):
    block = document.Block(["Target", "n"], [["turbidity", "7560"]], numeric={1})
    path = document.write(
        document.DocSpec("demo", "portrait", [block]), tmp_path / "m.docx", config
    )
    margin = (
        document.docx.Document(str(path)).tables[0]._tbl.tblPr.find(document.qn("w:tblCellMar"))
    )
    widths = {child.tag.split("}")[1]: int(child.get(document.qn("w:w"))) for child in margin}
    expected = round(config["document"]["cell_margin_in"] * document.POINTS_PER_INCH * 20)
    assert widths == {"left": expected, "right": expected}


def test_sensitivity_checksum_list_row_is_a_pinned_list(config):
    record = next(
        item for item in config["software"]["records"] if item["record"].startswith("Sensitivity")
    )
    assert record["kind"] == "list"
    assert record["record"].endswith("(kept beside the folder)")
    source = config["inputs"][record["source"]]
    assert len(source["list_sha256"]) == 64
    assert source["list"].endswith("sensitivity_v1_sha256_20261207.txt")
