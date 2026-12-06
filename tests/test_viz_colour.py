import numpy as np
import pytest

from rivwq.viz import colour, settings

CONFIG = settings.load()
UNIFORM_TOLERANCE = 0.05


def lab_of(colours: np.ndarray) -> np.ndarray:
    return colour.linear_rgb_to_lab(colour.srgb_to_linear(colours))


def test_lab_round_trip_known_answers():
    assert colour.lightness("#ffffff") == pytest.approx(100, abs=1e-3)
    assert colour.lightness("#000000") == pytest.approx(0, abs=1e-6)
    lab = colour.hex_to_lab("#1c5cab")
    back = colour.linear_to_srgb(colour.lab_to_linear_rgb(lab))
    assert colour.rgb_to_hex(back) == "#1c5cab"


def test_diverging_map_is_symmetric_in_lightness_and_centred_on_light():
    colours = colour.diverging_colours(CONFIG)
    lightness = lab_of(colours)[:, 0]
    middle = len(colours) // 2
    assert len(colours) % 2 == 1
    assert lightness[middle] == pytest.approx(lightness.max())
    assert np.all(np.diff(lightness[: middle + 1]) > 0)
    assert np.all(np.diff(lightness[middle:]) < 0)
    assert lightness[0] == pytest.approx(lightness[-1], abs=0.5)


def test_each_half_of_the_diverging_map_has_equal_perceptual_steps():
    colours = colour.diverging_colours(CONFIG)
    middle = len(colours) // 2
    for half in (colours[: middle + 1], colours[middle:]):
        steps = colour.ramp_steps_lab(half)
        assert steps.max() / steps.min() < 1 + UNIFORM_TOLERANCE


def test_sequential_map_runs_light_to_dark_in_equal_steps():
    colours = colour.sequential_colours(CONFIG)
    lightness = lab_of(colours)[:, 0]
    assert np.all(np.diff(lightness) < 0)
    steps = colour.ramp_steps_lab(colours)
    assert steps.max() / steps.min() < 1 + UNIFORM_TOLERANCE


def test_a_ramp_outside_the_gamut_is_refused():
    with pytest.raises(colour.ColourError):
        colour.lab_ramp([[50, 120, 0], [60, 0, 0]], 9)


def test_simulation_matrices_keep_white_and_grey():
    image = np.array([[[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]]])
    for name, matrix in CONFIG["cvd"]["matrices"].items():
        simulated = colour.simulate(image, matrix)
        assert np.allclose(simulated, image, atol=2e-3), name


def test_grayscale_of_a_grey_is_the_grey():
    image = np.array([[[0.3, 0.3, 0.3]]])
    assert np.allclose(colour.grayscale(image), image, atol=1e-6)


def test_full_and_r_differ_in_grayscale_and_in_both_simulations():
    full = colour.hex_to_rgb(CONFIG["palette"]["sets"]["Full"]["colour"])
    reference = colour.hex_to_rgb(CONFIG["palette"]["sets"]["R"]["colour"])
    image = np.array([[full, reference]])
    for version in colour.vision_versions(image, CONFIG).values():
        lab = lab_of(version[0])
        assert colour.delta_e(lab[0], lab[1]) > CONFIG["palette"]["close_grayscale_lstar"]


def test_diverging_ends_stay_apart_in_both_simulations():
    colours = colour.diverging_colours(CONFIG)
    image = np.array([[colours[0], colours[-1]]])
    for name, version in colour.vision_versions(image, CONFIG).items():
        if name == "grayscale":
            continue
        lab = lab_of(version[0])
        assert colour.delta_e(lab[0], lab[1]) > CONFIG["palette"]["close_grayscale_lstar"], name


def class_lab(config: dict) -> np.ndarray:
    return lab_of(colour.classed_colours(config))


def test_every_positive_ratio_falls_in_exactly_one_class():
    edges = CONFIG["classed_ratio"]["edges"]
    ratios = np.concatenate([np.geomspace(1e-3, 1e3, 2001), np.array(edges)])
    found = colour.class_index(ratios, edges)
    assert found.min() == 0 and found.max() == len(edges)
    for ratio, index in zip(ratios, found, strict=True):
        lower = edges[index - 1] if index else 0.0
        upper = edges[index] if index < len(edges) else np.inf
        assert lower <= ratio < upper


def test_class_edges_belong_to_the_upper_class():
    edges = CONFIG["classed_ratio"]["edges"]
    assert list(colour.class_index(edges, edges)) == list(range(1, len(edges) + 1))


def test_a_non_positive_ratio_is_refused():
    with pytest.raises(colour.ColourError):
        colour.class_index([0.0], CONFIG["classed_ratio"]["edges"])


def test_classes_are_sampled_from_the_ramp_with_blue_below_one():
    colours = colour.classed_colours(CONFIG)
    spec = CONFIG["classed_ratio"]
    assert len(colours) == len(spec["edges"]) + 1
    ramp = colour.diverging_colours(CONFIG)
    for found in colours:
        assert np.min(np.abs(ramp - found).sum(axis=1)) < 1e-9
    lab = class_lab(CONFIG)
    blue = lab[: spec["blue_classes"]]
    assert (blue[:, 2] < 0).all() and (lab[spec["blue_classes"] :, 1] > 0).all()
    assert blue[0, 0] == pytest.approx(lab_of(ramp[:1])[0, 0])
    assert blue[-1, 0] >= spec["blue_lightest_lstar"]


def test_blue_classes_take_equal_perceptual_steps():
    count = CONFIG["classed_ratio"]["blue_classes"]
    steps = colour.delta_e(class_lab(CONFIG)[1:count], class_lab(CONFIG)[: count - 1])
    assert steps.max() - steps.min() < 1.0


def test_crimson_classes_mirror_the_lightness_of_blue_classes():
    spec = CONFIG["classed_ratio"]
    lab = class_lab(CONFIG)
    for offset, mirror in enumerate(spec["crimson_mirrors"]):
        assert lab[spec["blue_classes"] + offset, 0] == pytest.approx(lab[mirror, 0], abs=1.0)


@pytest.mark.parametrize("version", ["original", "deuteranopia", "protanopia"])
def test_adjacent_classes_stay_apart_in_colour_and_simulated_vision(version):
    colours = colour.classed_colours(CONFIG)
    shown = colour.vision_versions(colours[None, :, :], CONFIG)[version][0]
    steps = colour.delta_e(lab_of(shown)[1:], lab_of(shown)[:-1])
    assert steps.min() >= CONFIG["classed_ratio"]["min_adjacent_delta_e"]


def test_adjacent_classes_on_one_side_of_one_stay_apart_in_grayscale():
    spec = CONFIG["classed_ratio"]
    colours = colour.classed_colours(CONFIG)
    gray = lab_of(colour.grayscale(colours[None, :, :])[0])[:, 0]
    split = spec["blue_classes"]
    steps = [
        abs(gray[index + 1] - gray[index]) for index in range(len(gray) - 1) if index != split - 1
    ]
    assert min(steps) >= spec["min_adjacent_gray_lstar"]
    assert abs(gray[split] - gray[split - 1]) < spec["min_adjacent_gray_lstar"]


def test_cell_text_has_enough_contrast_on_every_class():
    spec = CONFIG["classed_ratio"]
    palette = CONFIG["palette"]
    for index, fill in enumerate(colour.classed_colours(CONFIG)):
        ink = palette["surface"] if index in spec["white_text_classes"] else palette["ink"]
        assert colour.contrast_ratio(colour.hex_to_rgb(ink), fill) >= spec["min_text_contrast"]


def test_m4_and_m8_use_the_same_classes():
    from rivwq.viz import fig_m4, fig_m8

    ratios = [0.05, 0.12, 0.25, 0.4, 0.6, 0.9, 1.1, 1.4]
    from_m4 = fig_m4.ratio_colours(np.log(ratios), CONFIG)
    from_m8 = [fig_m8.cell_style(ratio, CONFIG)[0] for ratio in ratios]
    for first, second in zip(from_m4, from_m8, strict=True):
        assert np.allclose(first[:3], second)
    assert len({colour.rgb_to_hex(found) for found in from_m8}) == len(ratios)
