"""Load the trained model and score one patient."""
import pickle
from pathlib import Path

import pandas as pd

from .data import FEATURES, validate_patient

MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "model.pkl"


def risk_band(probability: float) -> str:
    """Illustrative bands only -- not clinical thresholds."""
    if probability < 0.20:
        return "low"
    if probability < 0.50:
        return "moderate"
    return "high"


def load_model(path: Path | None = None):
    path = path or MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"model artifact not found at {path}; run `python -m qalb train` first")
    with open(path, "rb") as fh:
        return pickle.load(fh)


def predict_patient(values: dict, model=None) -> dict:
    clean = validate_patient(values)
    model = model or load_model()
    frame = pd.DataFrame([[clean[f] for f in FEATURES]], columns=FEATURES)
    probability = float(model.predict_proba(frame)[0, 1])
    probability = min(max(probability, 0.0), 1.0)
    return {"risk_probability": round(probability, 4), "risk_band": risk_band(probability)}
