import pytest

from rivwq.viz import settings, text

CONFIG = settings.load()
FIGURE_SECTIONS = [
    "m1",
    "m2",
    "m3",
    "m4",
    "m5",
    "m6",
    "m7",
    "m8",
    "m9",
    "supplement",
    *[f"s{number}" for number in range(12, 22)],
]
TEXT_KEYS = {
    "title",
    "titles",
    "legend",
    "oot_sentence",
    "decile_sentence",
    "message",
    "caption",
    "key",
    "heat_key",
    "row_labels",
    "block_headers",
    "slope_labels",
    "strip_labels",
    "design_labels",
    "axis_ratio",
    "axis_skill",
    "bar_label",
    "strip_title",
    "strip_axis",
    "decile_title",
    "decile_axis_x",
    "decile_axis_y",
    "regime_tick",
    "texts",
    "labels",
    "sentences",
    "title_set_phrase",
    "not_better_sentence",
    "not_better_same_sentence",
    "callout",
    "coverage_sentence",
    "undefined_some",
    "undefined_marker",
    "undefined_none",
    "undefined_elsewhere",
    "a_label",
    "axis",
    "axis_gain",
    "axis_hit",
    "axis_far",
    "axis_width",
    "axis_coverage",
    "axis_delta",
    "axis_distance",
    "axis_inflation",
    "spearman_part",
    "rows_text",
    "no_rows",
    "label",
    "panel_label",
    "key_labels",
    "column_titles",
    "scenario_titles",
    "comparison_labels",
    "form_titles",
    "method_titles",
    "learner_titles",
    "designs",
    "schemes",
    "spacecraft_names",
    "threshold_header",
    "names",
}


def strings_under(name: str, value) -> list[tuple[str, str]]:
    if isinstance(value, str):
        return [(name, value)]
    if isinstance(value, dict):
        return [
            item for key, inner in value.items() for item in strings_under(f"{name}.{key}", inner)
        ]
    if isinstance(value, list):
        return [
            item
            for index, inner in enumerate(value)
            for item in strings_under(f"{name}.{index}", inner)
        ]
    return []


def templates() -> list[tuple[str, str]]:
    found = []
    for figure in FIGURE_SECTIONS:
        for key, value in CONFIG.get(figure, {}).items():
            if key in TEXT_KEYS:
                found += strings_under(f"{figure}.{key}", value)
    for name in ("headline", "ext_e1", "ext_e2", "ext_e3"):
        found.append((f"tables.{name}.note", CONFIG["tables"][name]["note"]))
    return found


def test_figure_text_templates_are_found():
    names = {name.split(".")[0] for name, _ in templates()}
    assert {"m3", "m6", "m7", "m9", "s12", "s17", "s21"} <= names


@pytest.mark.parametrize(("name", "template"), templates(), ids=lambda item: str(item)[:40])
def test_every_template_fills_without_a_placeholder_and_without_forbidden_text(name, template):
    if "$" in template:
        assert text.placeholder_hits(template, CONFIG) == []
        assert text.forbidden_hits(template, CONFIG) == []
        return
    values = {field: "1" for field in text.template_fields(template)}
    filled = text.fill(template, values, CONFIG)
    assert text.placeholder_hits(filled, CONFIG) == []
    assert text.forbidden_hits(filled, CONFIG) == []


def test_fill_refuses_a_missing_value():
    with pytest.raises(text.MissingValueError):
        text.fill("gain {gain}", {}, CONFIG)


@pytest.mark.parametrize(
    "visible",
    [
        "pre-registered plan",
        "Registered analysis",
        "prereg-oot-v1",
        "frozen-extension-v1",
        "Gate B",
        "decided in D37",
        "task CC-16",
        "PLAN v2.1",
        "clear gain",
        "Full_vs_R",
        "GO-WITH-CAVEAT",
    ],
)
def test_forbidden_strings_are_caught_in_visible_text(visible):
    with pytest.raises(text.TextRuleError):
        text.assert_visible_clean([visible], CONFIG)


def test_plain_visible_text_passes():
    text.assert_visible_clean(["MSE ratio Full / R", "leave-one-river-group-out"], CONFIG)


def test_status_lines_are_exact():
    lines = CONFIG["status_lines"]
    assert lines["extension"] == (
        "extension analysis, rules written after the headline, ladder, sensitivity and "
        "out-of-time results were read"
    )
    assert lines["extension_oot"] == "out-of-time descriptive, exploratory"
    assert lines["headline"] == "pre-specified validation protocol, frozen before any model was run"


def test_caption_carries_every_status_line_of_its_sources():
    caption = text.caption(["A sentence."], ["headline", "e1"], CONFIG)
    text.assert_status_present(caption, ["headline", "e1"], CONFIG)
    with pytest.raises(text.TextRuleError):
        text.assert_status_present("A sentence.", ["e1"], CONFIG)


def test_numbers_are_formatted_by_the_configured_digits():
    assert text.number(0.7664, "gain", CONFIG) == "0.766"
    assert text.number(-0.0001, "gain", CONFIG) == "0.000"
    assert text.number(-0.25, "ratio", CONFIG) == "\u22120.25"
    assert text.tick(-0.0) == "0"
    assert text.tick(-1.0) == "\u22121"
    assert text.p_value(0.00001, CONFIG) == "< 0.001"
    assert text.count(1234, CONFIG) == "1,234"
