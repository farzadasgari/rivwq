import math

import pandas as pd
import pytest

from rivwq.viz import frames, settings

CONFIG = settings.load()


def test_ratio_and_gain_known_answers():
    assert frames.ratio(math.log(0.25)) == pytest.approx(0.25)
    assert frames.gain_from_mean_delta(math.log(0.25)) == pytest.approx(0.75)
    lower, upper = frames.gain_interval(math.log(0.2), math.log(0.4))
    assert (lower, upper) == (pytest.approx(0.6), pytest.approx(0.8))


def test_gain_that_does_not_match_the_delta_is_refused():
    with pytest.raises(frames.FrameError):
        frames.assert_gain_matches(math.log(0.25), 0.7, "row")


def test_one_row_refuses_zero_or_two_rows():
    frame = pd.DataFrame({"a": [1, 1], "b": [2, 3]})
    assert frames.one_row(frame, b=2).a == 1
    with pytest.raises(frames.FrameError):
        frames.one_row(frame, a=1)
    with pytest.raises(frames.FrameError):
        frames.one_row(frame, a=9)


def test_group_order_is_alphabetical_by_display_name():
    order = frames.group_order(CONFIG, ["w_fk_san_jacinto", "taku", "broad", "saginaw"])
    assert order == ["broad", "saginaw", "taku", "w_fk_san_jacinto"]


def test_levels_print_as_whole_percent():
    assert frames.level_text(0.80000000000000004) == "80%"
    assert frames.level_text(0.90000000000000002) == "90%"
    with pytest.raises(frames.FrameError):
        frames.level_text(0.805)


def test_every_group_has_a_display_name_without_an_underscore():
    for name in CONFIG["display_names"]["groups"].values():
        assert "_" not in name
