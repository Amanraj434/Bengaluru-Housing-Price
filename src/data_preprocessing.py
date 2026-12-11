"""Dataset loading and deterministic raw feature parsing."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "Bengaluru_House_Data.csv"

def parse_total_sqft(value):
    """Parse numeric sqft; ranges become their midpoint, unsupported units become NaN."""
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
    """Load the source CSV and prepare modeling fields without altering the source."""
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    frame = frame.drop_duplicates().copy()
    frame["location"] = frame["location"].astype("string").str.strip()
    frame.loc[frame["location"].eq(""), "location"] = pd.NA
    frame["total_sqft"] = frame["total_sqft"].map(parse_total_sqft)
    frame["bhk"] = frame["size"].map(parse_bhk)
    for col in ("bath", "balcony", "price"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.dropna(subset=["location", "price", "total_sqft", "bhk"])
    frame = frame[(frame.total_sqft > 0) & (frame.bhk > 0) & (frame.price > 0)]
    return frame.reset_index(drop=True)

MODEL_FEATURES = ["location", "total_sqft", "bhk", "bath", "balcony"]
TARGET = "price"
