import pytest

from rivwq.viz import settings, text

CONFIG = settings.load()
TEMPLATE_PATHS = [
    ("m3", "messages"),
    ("m3", "caption"),
    ("m7", "messages"),
    ("m7", "caption"),
    ("m8", "messages"),
    ("m8", "caption"),
    ("m9", "messages"),
    ("m9", "caption_a"),
    ("m9", "caption_b"),
    ("m9", "undefined_note"),
    ("m2", "message"),
    ("m2", "caption"),
]


def templates() -> list[tuple[str, str]]:
    found = []
    for figure, key in TEMPLATE_PATHS:
        value = CONFIG[figure][key]
        items = value.items() if isinstance(value, dict) else [(key, value)]
        found += [(f"{figure}.{name}", template) for name, template in items]
    for name in ("headline", "ext_e1", "ext_e2", "ext_e3"):
        found.append((f"tables.{name}.note", CONFIG["tables"][name]["note"]))
    return found


@pytest.mark.parametrize(("name", "template"), templates(), ids=lambda item: str(item)[:40])
def test_every_template_fills_without_a_placeholder_and_without_forbidden_text(name, template):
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
    assert text.number(0.7664, "gain", CONFIG) == "0.77"
    assert text.number(-0.0001, "gain", CONFIG) == "0.00"
    assert text.p_value(0.00001, CONFIG) == "< 0.001"
    assert text.count(1234, CONFIG) == "1,234"
