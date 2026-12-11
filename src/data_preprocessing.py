"""Load the supplied Bangalore dataset and create canonical model fields."""
from pathlib import Path
import re

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "house_prices_bangalore.csv"

NUMERIC_FEATURES = ["area", "bhk", "bath", "balcony", "parking", "age"]
CATEGORICAL_FEATURES = ["location", "furnishing", "property_type"]
MODEL_FEATURES = ["location", "area", "bhk", "bath", "balcony", "parking", "furnishing", "property_type", "age"]
TARGET = "price_lakhs"


def parse_total_sqft(value):
    """Parse numeric areas; ranges use the midpoint and unsupported units become NaN."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().replace(",", "")
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", text)
    if match:
        return (float(match.group(1)) + float(match.group(2))) / 2
    try:
        return float(text)
    except ValueError:
        return np.nan


def parse_bhk(value):
    """Extract bedroom count from labels such as '2 BHK' and '4 Bedroom'."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(match.group()) if match else np.nan


def load_and_clean_data(path=DATA_PATH):
    """Load either the new INR dataset or the earlier Kaggle file into one schema."""
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    frame = frame.drop_duplicates().copy()

    if "area" in frame.columns:
        frame["area"] = frame["area"].map(parse_total_sqft)
        frame["bhk"] = pd.to_numeric(frame["bhk"], errors="coerce")
        # The replacement file stores price in rupees; normalize to lakh rupees.
        frame[TARGET] = pd.to_numeric(frame["price"], errors="coerce") / 100_000
    else:
        frame["area"] = frame["total_sqft"].map(parse_total_sqft)
        frame["bhk"] = frame["size"].map(parse_bhk)
        # The prior Bengaluru Kaggle file already expresses price in lakhs.
        frame[TARGET] = pd.to_numeric(frame["price"], errors="coerce")

    frame["location"] = frame["location"].astype("string").str.strip()
    frame.loc[frame["location"].eq(""), "location"] = pd.NA
    for col in NUMERIC_FEATURES:
        if col not in frame.columns:
            frame[col] = np.nan
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        if col not in frame.columns:
            frame[col] = pd.NA
        frame[col] = frame[col].astype("string").str.strip()
        frame.loc[frame[col].eq(""), col] = pd.NA

    frame = frame.dropna(subset=["location", "area", "bhk", TARGET])
    valid = (frame["area"] > 0) & (frame["bhk"] > 0) & (frame[TARGET] > 0)
    for col in ["bath", "balcony", "parking", "age"]:
        valid &= frame[col].isna() | (frame[col] >= 0)
    return frame.loc[valid].reset_index(drop=True)
