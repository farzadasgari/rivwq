from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rivwq.validation import splits as sp

CONFIG_NAME = "config/rating_baseline.yaml"
CONFIG_PATH = sp.REPO_ROOT / CONFIG_NAME
ROW_INDEX = sp.ROW_INDEX
SITE = sp.SITE
OBSERVED = "observed_model_scale"
INTERCEPT = "intercept"
OPTIONS = ("A", "B")


class RatingConfigError(ValueError):
    pass


class RatingInputError(ValueError):
    pass


class NoRating:
    def __repr__(self) -> str:
        return "no rating"

    def __str__(self) -> str:
        return "no rating"


NO_RATING = NoRating()


@dataclass(frozen=True)
class StationFit:
    target: str
    option: str
    site_no: str
    n_train: int
    status: str
    coefficients: dict[str, float]
    x_min: float
    x_max: float
    x_range: float
    condition_number: float


@dataclass(frozen=True)
class Prediction:
    value: float
    extrapolated: bool


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def option_features(config: dict, option: str) -> list[str]:
    return list(config["options"][option]["features"])


def slope_name(feature: str) -> str:
    return f"slope_{feature}"


def harmonic_name(feature: str) -> str:
    return f"coef_{feature}"


def coefficient_names(config: dict) -> list[str]:
    return [
        INTERCEPT,
        slope_name(config["x_feature"]),
        *[harmonic_name(name) for name in config["harmonics"]],
    ]


def feature_coefficient(config: dict, feature: str) -> str:
    if feature == config["x_feature"]:
        return slope_name(feature)
    return harmonic_name(feature)


def design_matrix(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    values = frame[features].to_numpy(dtype="float64")
    return np.column_stack([np.ones(len(frame), dtype="float64"), values])


def x_summary(x: np.ndarray) -> tuple[float, float, float]:
    if len(x) == 0:
        return math.nan, math.nan, math.nan
    low, high = float(np.min(x)), float(np.max(x))
    return low, high, high - low


def condition_number(design: np.ndarray) -> float:
    if design.shape[0] == 0:
        return math.nan
    return float(np.linalg.cond(design, 2))


def status_of(design: np.ndarray, config: dict) -> str:
    statuses = config["statuses"]
    if design.shape[0] < config["min_train_rows"]:
        return statuses["too_few_rows"]
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return statuses["degenerate"]
    return statuses["fitted"]


def assert_finite(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    values = frame[columns].to_numpy(dtype="float64")
    bad = int((~np.isfinite(values)).sum())
    if bad:
        raise RatingInputError(f"{label}: {bad} values are missing or not finite in {columns}")


def fit_station(
    rows: pd.DataFrame, target: str, option: str, site_no: str, config: dict
) -> StationFit:
    features = option_features(config, option)
    ordered = rows.sort_values(ROW_INDEX)
    assert_finite(ordered, [*features, OBSERVED], f"{target} {option} {site_no}")
    design = design_matrix(ordered, features)
    x_min, x_max, x_range = x_summary(ordered[config["x_feature"]].to_numpy(dtype="float64"))
    status = status_of(design, config)
    coefficients = {}
    if status == config["statuses"]["fitted"]:
        observed = ordered[OBSERVED].to_numpy(dtype="float64")
        solution, _, _, _ = np.linalg.lstsq(design, observed, rcond=config["fit"]["rcond"])
        names = [INTERCEPT, *[feature_coefficient(config, name) for name in features]]
        coefficients = {name: float(value) for name, value in zip(names, solution, strict=True)}
    return StationFit(
        target,
        option,
        site_no,
        int(len(ordered)),
        status,
        coefficients,
        x_min,
        x_max,
        x_range,
        condition_number(design),
    )


def fit_target(rows: pd.DataFrame, target: str, stations: list[str], config: dict) -> list:
    unknown = sorted(set(rows[SITE]) - set(stations))
    if unknown:
        raise RatingInputError(f"{target}: training rows at stations outside the list {unknown}")
    fits = []
    for option in OPTIONS:
        for site_no in sorted(stations):
            station_rows = rows[rows[SITE] == site_no]
            fits.append(fit_station(station_rows, target, option, site_no, config))
    return fits


def display_name(config: dict, target: str, option: str) -> str:
    return config["display_names"][target][option]


def wording(config: dict, mode: str) -> str:
    return config["rating_baseline"][config["modes"][mode]["wording_key"]]


def describe(fit: StationFit, config: dict, mode: str) -> dict:
    return {
        "mode": mode,
        "target": fit.target,
        "option": fit.option,
        "site_no": fit.site_no,
        "n_train": fit.n_train,
        "status": fit.status,
        "display_name": display_name(config, fit.target, fit.option),
        "wording": wording(config, mode),
    }


def coefficient_record(fit: StationFit, config: dict, mode: str) -> dict:
    record = describe(fit, config, mode)
    for name in coefficient_names(config):
        record[name] = fit.coefficients.get(name)
    record["x_min"] = fit.x_min
    record["x_max"] = fit.x_max
    return {name: record[name] for name in config["columns"]["coefficients"]}


def status_record(fit: StationFit, config: dict, mode: str) -> dict:
    record = describe(fit, config, mode)
    record["x_min"] = fit.x_min
    record["x_max"] = fit.x_max
    record["x_range"] = fit.x_range
    record["condition_number"] = fit.condition_number
    return {name: record[name] for name in config["columns"]["station_status"]}


def sort_key(fit: StationFit, config: dict) -> tuple:
    return (config["targets"].index(fit.target), fit.option, fit.site_no)


def ordered_fits(fits: list[StationFit], config: dict) -> list[StationFit]:
    return sorted(fits, key=lambda fit: sort_key(fit, config))


def coefficient_rows(fits: list[StationFit], config: dict, mode: str, option: str) -> list[dict]:
    chosen = [fit for fit in ordered_fits(fits, config) if fit.option == option]
    return [coefficient_record(fit, config, mode) for fit in chosen]


def status_rows(fits: list[StationFit], config: dict, mode: str) -> list[dict]:
    return [status_record(fit, config, mode) for fit in ordered_fits(fits, config)]


def text_of(value, config: dict) -> str:
    if value is None:
        return config["missing_text"]
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        raise RatingInputError(f"unexpected boolean value {value!r}")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    number = float(value)
    if math.isnan(number):
        return config["missing_text"]
    return repr(number)


def write_table(records: list[dict], columns: list[str], path: Path, config: dict) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator=config["line_terminator"])
        writer.writerow(columns)
        for record in records:
            writer.writerow([text_of(record[name], config) for name in columns])
    return path


def read_coefficients(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def number(text: str) -> float | None:
    if text == "":
        return None
    return float(text)


class RatingTable:
    def __init__(self, coefficients: pd.DataFrame, config: dict):
        self.config = config
        fitted = coefficients[coefficients["status"] == config["statuses"]["fitted"]]
        self.rows = {
            (row["target"], row["option"], row["site_no"]): row
            for row in fitted.to_dict(orient="records")
        }

    def has_rating(self, target: str, option: str, site_no: str) -> bool:
        return (target, option, site_no) in self.rows

    def predict(
        self,
        target: str,
        option: str,
        site_no: str,
        x: float,
        harmonics: dict[str, float] | None = None,
    ) -> Prediction | NoRating:
        row = self.rows.get((target, option, site_no))
        if row is None:
            return NO_RATING
        inputs = {self.config["x_feature"]: x, **(harmonics or {})}
        features = option_features(self.config, option)
        missing = [name for name in features if name not in inputs]
        if missing:
            raise RatingInputError(f"{target} {option} {site_no}: inputs {missing} are missing")
        values = {name: float(inputs[name]) for name in features}
        if not all(math.isfinite(value) for value in values.values()):
            raise RatingInputError(f"{target} {option} {site_no}: non-finite input {values}")
        total = number(row[INTERCEPT])
        for name in features:
            total += number(row[feature_coefficient(self.config, name)]) * values[name]
        x_value = values[self.config["x_feature"]]
        outside = x_value < number(row["x_min"]) or x_value > number(row["x_max"])
        return Prediction(float(total), bool(outside))

    def predict_frame(self, target: str, option: str, frame: pd.DataFrame) -> pd.DataFrame:
        features = option_features(self.config, option)
        harmonic_names = [name for name in features if name != self.config["x_feature"]]
        predictions, flags = [], []
        for row in frame.to_dict(orient="records"):
            harmonics = {name: row[name] for name in harmonic_names}
            result = self.predict(
                target, option, str(row[SITE]), row[self.config["x_feature"]], harmonics
            )
            if result is NO_RATING:
                predictions.append(NO_RATING)
                flags.append(None)
            else:
                predictions.append(result.value)
                flags.append(result.extrapolated)
        return pd.DataFrame(
            {
                "prediction": pd.Series(predictions, index=frame.index, dtype="object"),
                "extrapolated": pd.Series(flags, index=frame.index, dtype="object"),
            }
        )
