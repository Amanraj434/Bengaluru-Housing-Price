"""Train the complete preprocessing plus Linear Regression pipeline."""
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
from .data_preprocessing import DATA_PATH, MODEL_FEATURES, TARGET, load_and_clean_data
from .feature_engineering import RareLocationGrouper

ROOT = Path(__file__).resolve().parents[1]

def build_pipeline():
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical = Pipeline([("rare", RareLocationGrouper(min_count=10)), ("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first"))])
    prep = ColumnTransformer([("numeric", numeric, ["total_sqft", "bhk", "bath", "balcony"]), ("location", categorical, ["location"])])
    return Pipeline([("preprocessing", prep), ("regressor", LinearRegression())])

def train(data_path=DATA_PATH, output_dir=ROOT):
    data = load_and_clean_data(data_path)
    X, y = data[MODEL_FEATURES], data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"test_rows": int(len(y_test)), "mae_lakhs": float(mean_absolute_error(y_test, pred)), "mse_lakhs_squared": float(mean_squared_error(y_test, pred)), "rmse_lakhs": float(mean_squared_error(y_test, pred) ** 0.5), "r2": float(r2_score(y_test, pred)), "random_state": 42}
    model_path = output_dir / "models" / "linear_regression_pipeline.pkl"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    results = output_dir / "reports" / "model_results"
    figures = output_dir / "reports" / "figures"
    results.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({"actual": y_test, "predicted": pred, "residual": y_test - pred}).to_csv(results / "test_predictions.csv", index=False)
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        sns.scatterplot(x=y_test, y=pred, alpha=.5, ax=axes[0]); axes[0].set(xlabel="Actual price (lakhs)", ylabel="Predicted price (lakhs)", title="Actual vs predicted")
        sns.histplot(y_test - pred, kde=True, ax=axes[1]); axes[1].set(title="Residual distribution", xlabel="Residual (lakhs)")
        sns.scatterplot(x=pred, y=y_test-pred, alpha=.5, ax=axes[2]); axes[2].axhline(0, color="red", linestyle="--"); axes[2].set(xlabel="Predicted price (lakhs)", ylabel="Residual (lakhs)", title="Residuals vs predicted")
        fig.tight_layout(); fig.savefig(figures / "model_diagnostics.png", dpi=150); plt.close(fig)
    except ImportError:
        print("Optional plot dependencies missing; install matplotlib and seaborn to create figures.")
    names = model.named_steps["preprocessing"].get_feature_names_out()
    coeffs = model.named_steps["regressor"].coef_
    coef = pd.DataFrame({"feature": names, "coefficient": coeffs}).sort_values("coefficient")
    coef.to_csv(results / "coefficients.csv", index=False)
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        plt.figure(figsize=(9, max(5, len(coef)*.16))); sns.barplot(data=coef.tail(25), x="coefficient", y="feature"); plt.title("Largest positive model coefficients (relative associations)"); plt.tight_layout(); plt.savefig(figures / "coefficients.png", dpi=150); plt.close()
    except ImportError:
        pass
    print(json.dumps(metrics, indent=2))
    return model, metrics

if __name__ == "__main__":
    train()

