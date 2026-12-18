"""ETTh1 multivariate time-series loader with strict 6:2:2 split and leak-free scaling."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
VARIABLES = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT")
HISTORY = 96
HORIZONS = (96, 336)
SPLIT_FILES = {
    "train": "train_set.csv",
    "validation": "validation_set.csv",
    "test": "test_set.csv",
}
HOUR = np.timedelta64(1, "h")


@dataclass(frozen=True)
class Series:
    dates: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values):
        scale = values.std(axis=0)
        return cls(values.mean(axis=0), np.where(scale > 0, scale, 1.0))

    def transform(self, values):
        return ((values - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, values):
        return values * self.scale + self.mean


def read_series(path: Path) -> Series:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["date", *VARIABLES]:
            raise ValueError(f"{path.name}: unexpected ETTh1 columns")
        rows = list(reader)

    dates = np.array([row["date"].replace(" ", "T") for row in rows], dtype="datetime64[s]")
    values = np.array([[float(row[name]) for name in VARIABLES] for row in rows])
    if len(dates) == 0 or np.isnat(dates).any() or not np.all(np.diff(dates) == HOUR):
        raise ValueError(f"{path.name}: expected a continuous hourly time axis")
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: expected finite values for all variables")
    return Series(dates, values)


def load_data(data_dir: Path = DATA_DIR):
    raw = {split: read_series(data_dir / name) for split, name in SPLIT_FILES.items()}
    for earlier, later in (("train", "validation"), ("validation", "test")):
        head = raw[later]
        tail = raw[earlier]
        if not (
            np.array_equal(tail.dates[-HISTORY:], head.dates[:HISTORY])
            and np.array_equal(tail.values[-HISTORY:], head.values[:HISTORY])
        ):
            raise ValueError(f"{earlier}/{later}: expected {HISTORY} identical boundary context rows")

    scaler = Standardizer.fit(raw["train"].values)
    normalized = {
        split: Series(series.dates, scaler.transform(series.values))
        for split, series in raw.items()
    }
    return normalized, scaler


def make_windows(series: Series, horizon: int):
    length = HISTORY + horizon
    if horizon <= 0 or len(series.values) < length:
        raise ValueError(f"Expected positive horizon and at least {length} records")
    windows = np.lib.stride_tricks.sliding_window_view(series.values, length, axis=0)
    windows = windows.swapaxes(1, 2)
    return windows[:, :HISTORY], windows[:, HISTORY:]
