# Bengaluru House Price Prediction

An educational end-to-end machine learning project that estimates Bengaluru residential prices (in lakh rupees) using a scikit-learn Linear Regression pipeline.

## Dataset

Place the Kaggle dataset `Bengaluru_House_Data.csv` in `data/raw/`. The included source file is preserved locally and excluded from Git because the dataset's redistribution terms have not been confirmed. Download it from [Kaggle](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data).

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

1. Explore the data with `notebooks/01_data_exploration.ipynb`.
2. Train, evaluate, and save the complete preprocessing/model pipeline:

   ```bash
   python -m src.train
   ```

3. Launch the app after training:

   ```bash
   streamlit run app/app.py
   ```

The training script creates a reproducible 80/20 split, fits imputers, rare-location grouping and one-hot encoding on training data only, then reports MAE, MSE, RMSE and R² against the held-out test set. The target is `price` in lakhs as supplied by the dataset. Price per square foot is used only for exploratory analysis, never as a model input.

Latest run on the supplied CSV (80/20 split, random state 42): **MAE 45.53 lakh**, **MSE 16,764.40 lakh²**, **RMSE 129.48 lakh**, **R² 0.403** on 2,546 held-out rows. This is a baseline with substantial errors, especially for high-priced outliers; retrain to regenerate metrics and inspect residual plots. The run generated `reports/model_results/metrics.json` locally.

## Structure

- `src/`: reusable cleaning, feature engineering, training, evaluation and prediction code
- `notebooks/`: exploratory analysis and teaching materials
- `app/`: Streamlit interface
- `reports/`: generated metrics and plots
- `tests/`: small unit tests; they do not train on the real test set

## Model interpretation and limitations

Linear Regression estimates a weighted sum of input features. Coefficients describe conditional associations in the fitted model, not causal effects. One-hot location coefficients are relative to the omitted reference category. Correlated predictors can make individual coefficients unstable. Real estate prices have nonlinear location and size effects, noisy records, and unobserved property quality; this baseline should not be treated as an appraisal.

## License and data

Project code is provided under the MIT License. The dataset remains subject to its publisher's terms and is not included in version control.

## Author

Amanraj434
