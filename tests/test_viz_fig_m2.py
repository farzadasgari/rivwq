import pandas as pd
import pytest

from rivwq.viz import checks, fig_m2, frames, output, settings

CONFIG = settings.load()


def tags() -> pd.DataFrame:
    rows = []
    for index, name in enumerate(CONFIG["m2"]["events"]):
        rows.append({"tag": name, "date": f"2026-11-{15 + index:02d}", "commit": f"{index:040d}"})
    return pd.DataFrame(rows)


def test_events_follow_the_dates_and_count_later_rules():
    spec = fig_m2.draw(tags(), CONFIG)
    after = sum(event["kind"] == "after" for event in CONFIG["m2"]["events"].values())
    assert spec.messages[0].startswith(f"{len(CONFIG['m2']['events'])} dated freezes")
    assert f"; {after} of them" in spec.messages[0]
    assert list(spec.source["event_order"]) == list(range(1, len(spec.source) + 1))


def test_tag_names_stay_in_the_source_csv_only():
    spec = fig_m2.draw(tags(), CONFIG)
    assert "prereg-oot-v1" in set(spec.source["tag"])
    visible = " ".join(checks.visible_texts(spec.figure)) + spec.caption
    assert "prereg" not in visible
    assert CONFIG["status_lines"]["design"] in spec.caption


def test_an_unknown_tag_is_refused():
    frame = pd.concat(
        [tags(), pd.DataFrame([{"tag": "new-tag", "date": "2026-12-01", "commit": "f" * 40}])]
    )
    with pytest.raises(frames.FrameError):
        fig_m2.draw(frame, CONFIG)


def test_build_checks_pass(tmp_path):
    output.write_figure(fig_m2.draw(tags(), CONFIG), tmp_path, CONFIG)
