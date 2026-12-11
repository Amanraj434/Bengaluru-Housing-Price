"""Reusable input validation and inference helpers."""
from pathlib import Path

import joblib
import pandas as pd

from .data_preprocessing import CATEGORICAL_FEATURES, MODEL_FEATURES, NUMERIC_FEATURES

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "linear_regression_pipeline.pkl"
REQUIRED = MODEL_FEATURES


def validate_input(values):
    """Validate an inference payload and return training-schema columns."""
    missing = set(REQUIRED) - set(values)
    if missing:
        raise ValueError(f"Missing fields: {', '.join(sorted(missing))}")
    row = {key: values[key] for key in REQUIRED}
    for key in CATEGORICAL_FEATURES:
        if not str(row[key]).strip():
            raise ValueError(f"{key.replace('_', ' ').title()} is required.")
        row[key] = str(row[key]).strip()
    for key in NUMERIC_FEATURES:
        try:
            row[key] = float(row[key])
        except (TypeError, ValueError):
            raise ValueError(f"{key.replace('_', ' ').title()} must be numeric.") from None
        if row[key] < 0:
            raise ValueError(f"{key.replace('_', ' ').title()} cannot be negative.")
    if row["area"] <= 0 or row["bhk"] <= 0:
        raise ValueError("Area and BHK must be greater than zero.")
    return pd.DataFrame([row], columns=REQUIRED)


def predict_price(values, model_path=MODEL_PATH):
    """Return an estimated price in lakh INR using the saved full pipeline."""
    model = joblib.load(model_path)
    return float(model.predict(validate_input(values))[0])
