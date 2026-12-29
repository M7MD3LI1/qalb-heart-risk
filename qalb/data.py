"""Dataset download and loading for the UCI Cleveland heart disease data."""
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
FEATURES = COLUMNS[:-1]
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

# Plausible clinical ranges used to validate prediction inputs.
FEATURE_RANGES = {
    "age": (1, 120), "sex": (0, 1), "cp": (1, 4), "trestbps": (50, 260),
    "chol": (50, 700), "fbs": (0, 1), "restecg": (0, 2), "thalach": (40, 230),
    "exang": (0, 1), "oldpeak": (0.0, 10.0), "slope": (1, 3),
    "ca": (0, 3), "thal": (3, 7),
}
# Categorical features only accept these exact codes.
CATEGORICAL_VALUES = {
    "sex": {0, 1}, "cp": {1, 2, 3, 4}, "fbs": {0, 1}, "restecg": {0, 1, 2},
    "exang": {0, 1}, "slope": {1, 2, 3}, "ca": {0, 1, 2, 3}, "thal": {3, 6, 7},
}


def default_data_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "processed.cleveland.data"


def download_dataset(path: Path | None = None) -> Path:
    """Download the Cleveland file into the gitignored data/ directory."""
    path = path or default_data_path()
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    path.write_bytes(response.content)
    return path


def parse_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean a raw frame: '?' becomes NaN, target binarised as 0 vs >0."""
    frame = raw.copy()
    frame.columns = COLUMNS[: frame.shape[1]]
    frame = frame.replace("?", np.nan)
    for col in frame.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    X = frame[FEATURES].astype(float)
    y = (frame["num"] > 0).astype(int)
    y.name = "target"
    return X, y


def load_dataset(path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    path = download_dataset(path)
    raw = pd.read_csv(path, header=None, dtype=str, keep_default_na=False)
    return parse_frame(raw)


def validate_patient(values: dict) -> dict:
    """Validate one patient's 13 features; raise ValueError on bad input."""
    missing = [f for f in FEATURES if f not in values]
    if missing:
        raise ValueError(f"missing features: {', '.join(missing)}")
    clean = {}
    for name in FEATURES:
        value = float(values[name])
        lo, hi = FEATURE_RANGES[name]
        if not lo <= value <= hi:
            raise ValueError(f"{name}={value} is outside the valid range [{lo}, {hi}]")
        if name in CATEGORICAL_VALUES and value not in CATEGORICAL_VALUES[name]:
            allowed = sorted(CATEGORICAL_VALUES[name])
            raise ValueError(f"{name}={value:g} is not one of the valid codes {allowed}")
        clean[name] = value
    return clean
