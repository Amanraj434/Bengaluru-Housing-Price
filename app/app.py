"""Bengaluru house price estimation app."""
import json
from pathlib import Path
import sys

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = str(ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Streamlit may put only the app/ directory on sys.path when launched by file path.
from src.predict import MODEL_PATH, predict_price  # noqa: E402
st.set_page_config(page_title="Bengaluru House Price Predictor", page_icon="🏠", layout="centered")
st.title("Bengaluru House Price Predictor")
st.write("Estimate a property's price with a Linear Regression model trained on Bengaluru listings.")
if not MODEL_PATH.exists():
    st.info("Train the model first with `python -m src.train`.")
    st.stop()
metrics_path = ROOT / "reports" / "model_results" / "metrics.json"
model = joblib.load(MODEL_PATH)
locations = list(model.named_steps["preprocessing"].named_transformers_["location"].named_steps["onehot"].categories_[0])
locations = sorted(locations, key=str.casefold)
with st.form("prediction"):
    location = st.selectbox("Location", locations + ["Enter another location"])
    if location == "Enter another location": location = st.text_input("Location name")
    sqft = st.number_input("Total square feet", min_value=100.0, value=1200.0, step=50.0)
    bhk = st.number_input("Bedrooms (BHK)", min_value=1, max_value=20, value=2)
    bath = st.number_input("Bathrooms", min_value=1, max_value=20, value=2)
    balcony = st.number_input("Balconies", min_value=0, max_value=10, value=1)
    submitted = st.form_submit_button("Predict House Price")
if submitted:
    try:
        price = predict_price({"location": location, "total_sqft": sqft, "bhk": bhk, "bath": bath, "balcony": balcony})
        st.metric("Estimated price", f"₹{price*100000:,.0f}")
        st.caption(f"Approximately ₹{price:,.2f} lakhs")
    except (ValueError, OSError) as exc: st.error(str(exc))
st.subheader("About this model")
st.write("Linear Regression learns an additive relationship between property features and prices. Coefficients are associations, not causal effects; the estimate is a baseline and not a formal valuation.")
if metrics_path.exists():
    st.subheader("Held-out evaluation")
    st.json(json.loads(metrics_path.read_text(encoding="utf-8")))
