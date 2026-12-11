import pytest
from src.data_preprocessing import parse_total_sqft, parse_bhk, load_and_clean_data, DATA_PATH, MODEL_FEATURES, TARGET
from src.predict import validate_input
from src.train import build_pipeline
import pandas as pd


def valid_payload():
    return {
        "location": " Whitefield ", "area": 1200, "bhk": 2, "bath": 2,
        "balcony": 1, "parking": 1, "furnishing": "Semi-Furnished",
        "property_type": "Apartment", "age": 5,
    }


def test_range_sqft_uses_midpoint():
    assert parse_total_sqft("1000-1200") == 1100


def test_unsupported_sqft_is_missing():
    assert pd.isna(parse_total_sqft("2100Sq. Meter"))


def test_bhk_parsing():
    assert parse_bhk("4 Bedroom") == 4


def test_new_source_uses_expected_schema_and_converts_rupees_to_lakhs():
    data = load_and_clean_data()
    assert DATA_PATH.name == "house_prices_bangalore.csv"
    assert len(data) == 1000
    assert set(MODEL_FEATURES).issubset(data.columns)
    assert TARGET == "price_lakhs"
    assert data[TARGET].median() == 113.2


def test_valid_input_schema():
    row = validate_input(valid_payload())
    assert list(row.columns) == MODEL_FEATURES
    assert row.loc[0, "location"] == "Whitefield"


def test_invalid_prediction_inputs():
    payload = valid_payload()
    payload["location"] = ""
    payload["area"] = 0
    with pytest.raises(ValueError):
        validate_input(payload)


def toy_frame():
    return pd.DataFrame({
        "location": ["A", "A", "B", "C", "A", "B"],
        "area": [800, 900, 1000, 1100, 1200, 1300],
        "bhk": [1, 2, 2, 2, 3, 3],
        "bath": [1, 2, 2, 2, 3, 2],
        "balcony": [0, 1, 1, 0, 1, 2],
        "parking": [0, 1, 1, 0, 1, 2],
        "furnishing": ["Unfurnished", "Semi-Furnished", "Fully-Furnished", "Unfurnished", "Semi-Furnished", "Fully-Furnished"],
        "property_type": ["Apartment", "Villa", "Independent House", "Apartment", "Villa", "Independent House"],
        "age": [1, 2, 3, 4, 5, 6],
    })


def test_pipeline_trains_with_toy_fixture():
    X = toy_frame()
    y = pd.Series([30, 40, 50, 60, 70, 80])
    model = build_pipeline().fit(X, y)
    assert len(model.predict(X)) == len(X)


def test_saved_pipeline_loads_and_predicts(tmp_path):
    import joblib
    from src.predict import predict_price

    X = toy_frame()
    y = pd.Series([30, 40, 50, 60, 70, 80])
    model_path = tmp_path / "pipeline.pkl"
    joblib.dump(build_pipeline().fit(X, y), model_path)
    payload = valid_payload()
    result = predict_price(payload, model_path)
    assert isinstance(result, float)


def test_model_input_rejects_negative_numeric_value():
    payload = valid_payload()
    payload["bath"] = -1
    with pytest.raises(ValueError):
        validate_input(payload)
