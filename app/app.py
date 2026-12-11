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

from src.predict import MODEL_PATH, predict_price  # noqa: E402

st.set_page_config(
    page_title="Bengaluru house price predictor",
    page_icon=":material/house:",
    layout="wide",
)

metrics_path = ROOT / "reports" / "model_results" / "metrics.json"
metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

st.title("Bengaluru house price predictor", icon=":material/house:")
st.write("A thoughtful starting estimate for a home in Bengaluru, based on its size, location, and features.")
st.badge(
    f"{metrics.get('rows_after_cleaning', 0):,} training listings",
    icon=":material/database:",
    color="orange",
)

if not MODEL_PATH.exists():
    st.info("Train the model first with `python -m src.train`.", icon=":material/info:")
    st.stop()

model = joblib.load(MODEL_PATH)
preprocessing = model.named_steps["preprocessing"]
locations = sorted(
    preprocessing.named_transformers_["location"].named_steps["onehot"].categories_[0],
    key=str.casefold,
)
category_values = preprocessing.named_transformers_["categories"].named_steps["onehot"].categories_
furnishing_options = sorted(category_values[0], key=str.casefold)
property_type_options = sorted(category_values[1], key=str.casefold)

metric_columns = st.columns(3)
metric_columns[0].metric(
    "Held-out R²",
    f"{metrics.get('r2', 0):.3f}",
    help="How much of the price variation the model explains on its held-out test set. This is not classification accuracy.",
    border=True,
)
metric_columns[1].metric(
    "Mean absolute error",
    f"₹{metrics.get('mae_lakhs', 0):.1f} lakh",
    help="Average absolute difference between predicted and listed prices on the held-out test set.",
    border=True,
)
metric_columns[2].metric(
    "Test listings",
    f"{metrics.get('test_rows', 0):,}",
    help="Listings held aside from model training for evaluation.",
    border=True,
)

input_column, result_column = st.columns([1.25, 0.85], gap="large")
submitted = False
prediction = None
prediction_error = None

with input_column.container(border=True):
    st.subheader("Property details", icon=":material/tune:")
    st.caption("Add the details you know. We use them together to estimate a price.")
    with st.form("house-details"):
        location = st.selectbox(
            "Location",
            locations,
            accept_new_options=True,
            placeholder="Search or type a location",
            help="You can type a place that is not listed. The model has less information about unseen locations.",
        )

        size_columns = st.columns(2)
        area = size_columns[0].number_input(
            "Area (square feet)", min_value=100.0, max_value=10000.0,
            value=1200.0, step=50.0,
        )
        bhk = size_columns[1].number_input(
            "Bedrooms (BHK)", min_value=1, max_value=20, value=2,
        )

        layout_columns = st.columns(2)
        bath = layout_columns[0].number_input(
            "Bathrooms", min_value=0, max_value=20, value=2,
        )
        balcony = layout_columns[1].number_input(
            "Balconies", min_value=0, max_value=10, value=1,
        )

        profile_columns = st.columns(2)
        property_type = profile_columns[0].selectbox("Property type", property_type_options)
        furnishing = profile_columns[1].selectbox("Furnishing", furnishing_options)

        detail_columns = st.columns(2)
        parking = detail_columns[0].number_input(
            "Parking spaces", min_value=0, max_value=10, value=1,
        )
        age = detail_columns[1].number_input(
            "Property age (years)", min_value=0, max_value=100, value=5,
        )

        submitted = st.form_submit_button(
            "Estimate house price",
            type="primary",
            icon=":material/price_check:",
            width="stretch",
        )

if submitted:
    try:
        prediction = predict_price({
            "location": location,
            "area": area,
            "bhk": bhk,
            "bath": bath,
            "balcony": balcony,
            "parking": parking,
            "furnishing": furnishing,
            "property_type": property_type,
            "age": age,
        })
    except (ValueError, OSError) as exc:
        prediction_error = str(exc)

with result_column.container(border=True):
    if prediction_error:
        st.error(prediction_error, icon=":material/error:")
    elif prediction is not None:
        st.badge("Estimate ready", icon=":material/check_circle:", color="green")
        st.subheader("Estimated property value", icon=":material/payments:")
        st.metric("Estimated price", f"₹{prediction * 100_000:,.0f}")
        if prediction >= 100:
            st.caption(f"About ₹{prediction / 100:,.2f} crore · ₹{prediction:,.2f} lakh")
        else:
            st.caption(f"About ₹{prediction:,.2f} lakh")
        st.info(
            "Use this as a starting estimate, not a formal property valuation.",
            icon=":material/info:",
        )
    else:
        st.subheader("Your estimate", icon=":material/price_check:")
        st.write("Your estimate will appear here after you enter the property details.")
        st.caption("The model uses the same input fields it learned from during training.")

    st.subheader("What the model considers", icon=":material/analytics:")
    st.markdown(
        "Location, area, BHK, bathrooms, balconies, parking, furnishing, "
        "property type, and age."
    )

with st.expander("About the model and its limits", icon=":material/info:"):
    st.write(
        "This app uses Linear Regression trained on the supplied Bangalore listings. "
        "Its held-out R² and average error are shown above. Results depend on the quality "
        "and coverage of the dataset; prices can also vary with details the model does not see. "
        "Model coefficients describe associations, not causes."
    )
    st.caption(
        f"Evaluation used {metrics.get('test_rows', 0):,} held-out listings from "
        f"{metrics.get('dataset', 'the training dataset')} (random state {metrics.get('random_state', 'n/a')})."
    )
