import pytest
from src.data_preprocessing import parse_total_sqft, parse_bhk
from src.predict import validate_input

def test_range_sqft_uses_midpoint():
    assert parse_total_sqft("1000-1200") == 1100

def test_unsupported_sqft_is_missing():
    assert parse_total_sqft("2100Sq. Meter") != parse_total_sqft("2100Sq. Meter")

def test_bhk_parsing():
    assert parse_bhk("4 Bedroom") == 4

def test_valid_input_schema():
    row = validate_input({"location":" Whitefield ","total_sqft":1200,"bhk":2,"bath":2,"balcony":1})
    assert list(row.columns) == ["location", "total_sqft", "bhk", "bath", "balcony"]

def test_invalid_prediction_inputs():
    with pytest.raises(ValueError):
        validate_input({"location":"", "total_sqft":0, "bhk":2, "bath":1, "balcony":0})
from src.train import build_pipeline
import pandas as pd
from src.predict import validate_input

def test_pipeline_trains_with_toy_fixture():
    X = pd.DataFrame({"location":["A","A","B","C","A","B"],"total_sqft":[800,900,1000,1100,1200,1300],"bhk":[1,2,2,2,3,3],"bath":[1,2,2,2,3,2],"balcony":[0,1,1,0,1,2]})
    y = pd.Series([30,40,50,60,70,80])
    model = build_pipeline().fit(X,y)
    assert len(model.predict(X)) == len(X)

def test_model_input_rejects_negative_numeric_value():
    with pytest.raises(ValueError):
        validate_input({"location":"A", "total_sqft":800, "bhk":1, "bath":-1, "balcony":0})
import joblib
from src.train import build_pipeline
import pandas as pd
from src.predict import predict_price

def test_saved_pipeline_loads_and_predicts(tmp_path):
    X = pd.DataFrame({"location":["A","A","B","C","A","B"],"total_sqft":[800,900,1000,1100,1200,1300],"bhk":[1,2,2,2,3,3],"bath":[1,2,2,2,3,2],"balcony":[0,1,1,0,1,2]})
    y = pd.Series([30,40,50,60,70,80])
    model_path = tmp_path / "pipeline.pkl"
    joblib.dump(build_pipeline().fit(X,y), model_path)
    result = predict_price({"location":"A", "total_sqft":1000, "bhk":2, "bath":2, "balcony":1}, model_path)
    assert isinstance(result, float)
