"""Train and evaluate a leakage-safe Linear Regression pipeline."""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data_preprocessing import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    load_and_clean_data,
)
from .feature_engineering import RareLocationGrouper

ROOT = Path(__file__).resolve().parents[1]


def build_pipeline():
    """Build all preprocessing and the estimator as one reusable pipeline."""
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    location = Pipeline([
        ("rare", RareLocationGrouper(min_count=10)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    categories = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("location", location, ["location"]),
        ("categories", categories, ["furnishing", "property_type"]),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", LinearRegression()),
    ])


def train(data_path=DATA_PATH, output_dir=ROOT):
    """Fit on the training partition and report once on held-out data."""
    data = load_and_clean_data(data_path)
    X, y = data[MODEL_FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = build_pipeline().fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "dataset": Path(data_path).name,
        "target_unit": "lakh INR",
        "rows_after_cleaning": int(len(data)),
        "test_rows": int(len(y_test)),
        "mae_lakhs": float(mean_absolute_error(y_test, predictions)),
        "mse_lakhs_squared": float(mean_squared_error(y_test, predictions)),
        "rmse_lakhs": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
        "random_state": 42,
    }

    model_path = output_dir / "models" / "linear_regression_pipeline.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    results = output_dir / "reports" / "model_results"
    figures = output_dir / "reports" / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({
        "actual_lakhs": y_test,
        "predicted_lakhs": predictions,
        "residual_lakhs": y_test - predictions,
    }).to_csv(results / "test_predictions.csv", index=False)

    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.scatterplot(x=y_test, y=predictions, alpha=.65, ax=axes[0])
    axes[0].set(xlabel="Actual price (lakh INR)", ylabel="Predicted price (lakh INR)", title="Actual vs predicted")
    sns.histplot(y_test - predictions, kde=True, ax=axes[1])
    axes[1].set(title="Residual distribution", xlabel="Residual (lakh INR)")
    sns.scatterplot(x=predictions, y=y_test - predictions, alpha=.65, ax=axes[2])
    axes[2].axhline(0, color="red", linestyle="--")
    axes[2].set(xlabel="Predicted price (lakh INR)", ylabel="Residual (lakh INR)", title="Residuals vs predicted")
    fig.tight_layout()
    fig.savefig(figures / "model_diagnostics.png", dpi=150)
    plt.close(fig)

    feature_names = model.named_steps["preprocessing"].get_feature_names_out()
    coefficients = model.named_steps["regressor"].coef_
    coef = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
    coef.sort_values("coefficient").to_csv(results / "coefficients.csv", index=False)
    plt.figure(figsize=(9, max(5, len(coef) * .16)))
    sns.barplot(data=coef.nlargest(25, "coefficient"), x="coefficient", y="feature")
    plt.title("Largest positive model coefficients")
    plt.tight_layout()
    plt.savefig(figures / "coefficients.png", dpi=150)
    plt.close()

    print(json.dumps(metrics, indent=2))
    return model, metrics


if __name__ == "__main__":
    train()
