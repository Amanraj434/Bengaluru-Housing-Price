"""Reusable inference helpers."""
from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "linear_regression_pipeline.pkl"
REQUIRED = ["location", "total_sqft", "bhk", "bath", "balcony"]

def validate_input(values):
    """Validate and return a one-row frame matching training feature names."""
    missing = set(REQUIRED) - set(values)
    if missing:
        raise ValueError(f"Missing fields: {', '.join(sorted(missing))}")
    row = {key: values[key] for key in REQUIRED}
    if not str(row["location"]).strip():
        raise ValueError("Location is required.")
    for key in REQUIRED[1:]:
        try: row[key] = float(row[key])
        except (TypeError, ValueError): raise ValueError(f"{key} must be numeric.") from None
        if row[key] < 0: raise ValueError(f"{key} cannot be negative.")
    if row["total_sqft"] <= 0 or row["bhk"] <= 0:
        raise ValueError("Total square feet and BHK must be greater than zero.")
    return pd.DataFrame([row], columns=REQUIRED)

def predict_price(values, model_path=MODEL_PATH):
    model = joblib.load(model_path)
    return float(model.predict(validate_input(values))[0])
