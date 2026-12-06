from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap

SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
XYZ_TO_SRGB = np.linalg.inv(SRGB_TO_XYZ)
WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
LAB_EPSILON = 216 / 24389
LAB_KAPPA = 24389 / 27
GAMUT_TOLERANCE = 1e-6


class ColourError(ValueError):
    pass


def hex_to_rgb(colour: str) -> np.ndarray:
    text = colour.lstrip("#")
    if len(text) != 6:
        raise ColourError(f"not a six-digit hex colour: {colour}")
    return np.array([int(text[index : index + 2], 16) / 255 for index in (0, 2, 4)])


def rgb_to_hex(rgb) -> str:
    channels = np.clip(np.round(np.asarray(rgb, dtype=float) * 255), 0, 255).astype(int)
    return "#{:02x}{:02x}{:02x}".format(*channels)


def srgb_to_linear(values):
    values = np.asarray(values, dtype=float)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.clip(np.asarray(values, dtype=float), 0, 1)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)


def lab_f(ratio):
    return np.where(ratio > LAB_EPSILON, np.cbrt(ratio), (LAB_KAPPA * ratio + 16) / 116)


def lab_f_inverse(value):
    cubed = value**3
    return np.where(cubed > LAB_EPSILON, cubed, (116 * value - 16) / LAB_KAPPA)


def linear_rgb_to_lab(linear) -> np.ndarray:
    xyz = np.asarray(linear, dtype=float) @ SRGB_TO_XYZ.T
    f = lab_f(xyz / WHITE_D65)
    lightness = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([lightness, a, b], axis=-1)


def lab_to_linear_rgb(lab) -> np.ndarray:
    lab = np.asarray(lab, dtype=float)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    xyz = np.stack([lab_f_inverse(fx), lab_f_inverse(fy), lab_f_inverse(fz)], axis=-1)
    return (xyz * WHITE_D65) @ XYZ_TO_SRGB.T


def hex_to_lab(colour: str) -> np.ndarray:
    return linear_rgb_to_lab(srgb_to_linear(hex_to_rgb(colour)))


def lightness(colour: str) -> float:
    return float(hex_to_lab(colour)[0])


def delta_e(first, second) -> np.ndarray:
    return np.linalg.norm(np.asarray(first, dtype=float) - np.asarray(second, dtype=float), axis=-1)


def segment_counts(lengths: np.ndarray, intervals: int) -> np.ndarray:
    shares = lengths / lengths.sum() * intervals
    counts = np.floor(shares).astype(int)
    order = np.argsort(-(shares - counts), kind="stable")
    counts[order[: intervals - counts.sum()]] += 1
    if (counts < 1).any():
        raise ColourError("too few steps for the ramp stops")
    return counts


def lab_ramp(stops, steps: int) -> np.ndarray:
    stops = np.asarray(stops, dtype=float)
    lengths = np.linalg.norm(np.diff(stops, axis=0), axis=1)
    if lengths.sum() <= 0:
        raise ColourError("the ramp stops do not move in CIELAB")
    pieces = [stops[:1]]
    for start, end, count in zip(
        stops[:-1], stops[1:], segment_counts(lengths, steps - 1), strict=True
    ):
        fractions = np.linspace(0, 1, count + 1)[1:, None]
        pieces.append(start + fractions * (end - start))
    lab = np.concatenate(pieces)
    linear = lab_to_linear_rgb(lab)
    if (linear < -GAMUT_TOLERANCE).any() or (linear > 1 + GAMUT_TOLERANCE).any():
        raise ColourError("a colour of the ramp lies outside the sRGB gamut")
    return linear_to_srgb(linear)


def diverging_colours(config: dict) -> np.ndarray:
    spec = config["colormaps"]["diverging"]
    half = spec["steps_per_side"]
    centre = spec["centre_lab"]
    low = lab_ramp([*spec["low_stops_lab"], centre], half + 1)
    high = lab_ramp([centre, *spec["high_stops_lab"]], half + 1)
    return np.concatenate([low, high[1:]])


def sequential_colours(config: dict) -> np.ndarray:
    spec = config["colormaps"]["sequential"]
    return lab_ramp(spec["stops_lab"], spec["steps"])


def diverging_map(config: dict) -> ListedColormap:
    return ListedColormap(diverging_colours(config), name="diverging")


def sequential_map(config: dict) -> ListedColormap:
    return ListedColormap(sequential_colours(config), name="sequential")


def ramp_steps_lab(colours: np.ndarray) -> np.ndarray:
    lab = linear_rgb_to_lab(srgb_to_linear(colours))
    return delta_e(lab[1:], lab[:-1])


def simulate(image: np.ndarray, matrix) -> np.ndarray:
    linear = srgb_to_linear(image[..., :3])
    return linear_to_srgb(linear @ np.asarray(matrix, dtype=float).T)


def grayscale(image: np.ndarray) -> np.ndarray:
    luminance = srgb_to_linear(image[..., :3]) @ SRGB_TO_XYZ[1]
    gray = linear_to_srgb(luminance)
    return np.repeat(gray[..., None], 3, axis=-1)


def vision_versions(image: np.ndarray, config: dict) -> dict[str, np.ndarray]:
    versions = {"original": image[..., :3], "grayscale": grayscale(image)}
    for name, matrix in config["cvd"]["matrices"].items():
        versions[name] = simulate(image, matrix)
    return versions


def ramp_lightness(colours: np.ndarray) -> np.ndarray:
    return linear_rgb_to_lab(srgb_to_linear(colours))[..., 0]


def nearest_lightness(lightness_values: np.ndarray, wanted: float) -> int:
    return int(np.argmin(np.abs(lightness_values - wanted)))


def classed_colours(config: dict) -> np.ndarray:
    spec = config["classed_ratio"]
    ramp = diverging_colours(config)
    half = config["colormaps"]["diverging"]["steps_per_side"]
    lightness_values = ramp_lightness(ramp)
    blue_arm = lightness_values[: half + 1]
    last = int(np.argmax(blue_arm >= spec["blue_lightest_lstar"]))
    if blue_arm[last] < spec["blue_lightest_lstar"]:
        raise ColourError("the blue arm never reaches the lightest class lightness")
    count = spec["blue_classes"]
    blue = [ramp[round(index * last / (count - 1))] for index in range(count)]
    crimson_arm = lightness_values[half:]
    crimson = [
        ramp[half + nearest_lightness(crimson_arm, float(ramp_lightness(blue[index])))]
        for index in spec["crimson_mirrors"]
    ]
    return np.array([*blue, *crimson])


def class_index(ratios, edges) -> np.ndarray:
    values = np.asarray(ratios, dtype=float)
    if not (np.isfinite(values) & (values > 0)).all():
        raise ColourError("a ratio is not a positive finite number")
    return np.searchsorted(np.asarray(edges, dtype=float), values, side="right")


def classed_rgba(ratios, config: dict) -> np.ndarray:
    colours = classed_colours(config)
    found = colours[class_index(ratios, config["classed_ratio"]["edges"])]
    return np.concatenate([found, np.ones((len(found), 1))], axis=1)


def relative_luminance(rgb) -> float:
    return float(srgb_to_linear(np.asarray(rgb, dtype=float)[:3]) @ SRGB_TO_XYZ[1])


def contrast_ratio(first, second) -> float:
    one, two = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (one + 0.05) / (two + 0.05)
