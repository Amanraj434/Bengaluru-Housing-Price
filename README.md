# Bengaluru House Price Prediction Using Linear Regression

An end-to-end beginner project that predicts Bangalore home prices with a scikit-learn Linear Regression pipeline and a Streamlit application.

## Live app

Try the [Bengaluru House Price Predictor](https://bengaluru-housing-price-aman.streamlit.app/). It is deployed from this repository's `main` branch using `app/app.py`.

## Colab notebook

Run the complete data science workflow in [one Google Colab notebook](https://colab.research.google.com/github/Amanraj434/Bengaluru-Housing-Price/blob/main/notebooks/Bengaluru_Housing_End_to_End.ipynb). It prompts you to upload the dataset because the source CSV is excluded from this repository.

## Problem and objectives

House prices depend on area, location, configuration, age, furnishing and property type. This project demonstrates data inspection, cleaning, feature preparation, leakage-safe training, evaluation, model interpretation and interactive prediction.

## Dataset

The active dataset is the user-supplied `house_prices_bangalore.csv`, now kept at `data/raw/house_prices_bangalore.csv`. It has 1,000 rows and 10 columns: area, location, BHK, bathrooms, balcony count, parking, furnishing, property type, age and price. The supplied file stores price in rupees; preprocessing converts it to lakh rupees (₹100,000 per lakh) for training and display. The source file is preserved unchanged and excluded from Git because its redistribution terms were not supplied.

To reproduce the project from a clone, copy `house_prices_bangalore.csv` into `data/raw/`. The original `Bengaluru_House_Data.csv` is no longer used for training.

## Technologies

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit, Jupyter and pytest.

## Project architecture

```text
data/raw/             User-supplied source CSV (excluded from Git)
notebooks/            One end-to-end Google Colab notebook
src/                  Cleaning, feature engineering, training and prediction
models/               Serialized pipeline used for local and deployed inference
reports/figures/      Diagnostic and coefficient plots
reports/model_results/ Held-out metrics and coefficients
app/                  Streamlit interface
tests/                Synthetic unit tests and a Streamlit app test
```

## Machine learning workflow

1. Explore schema, missing values, duplicates, distributions, location variation, correlations and potential outliers in `notebooks/Bengaluru_Housing_End_to_End.ipynb`.
2. Trim location and category whitespace, parse numeric fields, convert rupees to lakhs, remove exact duplicates, and exclude rows missing the essential target, area, BHK or location. The supplied file currently has no missing fields or exact duplicates.
3. Keep area, BHK, bathrooms, balconies, parking and property age as numeric predictors. One-hot encode location, furnishing and property type. Price-derived values are not model inputs.
4. Split data 80/20 with `random_state=42`. Fit imputation, scaling, rare-location grouping and category encoding on the training partition only in a scikit-learn `Pipeline` and `ColumnTransformer`.
5. Fit Linear Regression and evaluate on the held-out set. Joblib saves the entire preprocessing and model pipeline so prediction uses the same schema.

## Linear Regression concepts

The target is price in lakh rupees. Predictors are area, BHK, bathroom count, balcony count, parking, age, location, furnishing and property type. Linear Regression estimates a weighted sum of transformed predictors plus an intercept. The intercept is a mathematical baseline, not necessarily a realistic home's price. Coefficients describe conditional associations, not causal effects. One-hot category coefficients are relative to an omitted reference category; correlated predictors can make individual coefficients unstable.

Residuals are actual minus predicted prices. MAE is average absolute error in lakhs, MSE is average squared error in lakh-squared units, RMSE is the square root of MSE in lakhs, and R² compares the model with predicting the test-set mean.

## Actual model performance

Latest run on the supplied replacement dataset, with 200 held-out rows:

| Metric | Result |
|---|---:|
| MAE | 26.80 lakh |
| MSE | 1,095.02 lakh² |
| RMSE | 33.09 lakh |
| R² | 0.632 |

These are measured results, not hardcoded targets. They apply only to this supplied dataset and split; they should not be compared directly with scores from the previous dataset. The small dataset and possibly noisy or synthetic listing values limit generalization. The model is a learning baseline, not a formal appraisal. Run training to regenerate exact results.

## Install and run

Use Python 3.11 or newer:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Install the additional analysis, notebook and test dependencies with `pip install -r requirements-dev.txt`.

Copy the supplied dataset to `data/raw/house_prices_bangalore.csv`, then train and generate reports:

```bash
python -m src.train
```

Launch the app from the project root:

```bash
streamlit run app/app.py
```

The app accepts all nine model features and displays estimated rupees and lakhs. It also reads evaluation metrics from the generated report.

## Generated evaluation figures

Training creates held-out prediction and residual charts plus a coefficient chart:

![Actual versus predicted prices and residual diagnostics](reports/figures/model_diagnostics.png)

![Largest positive model coefficients](reports/figures/coefficients.png)

## App

The Streamlit interface is implemented in `app/app.py`; the live deployment link is above.

## Tests

Run `python -m pytest -q`. Unit tests use small synthetic fixtures; the Streamlit app test also checks that imports work when launched outside the project directory.

## Future improvements

- Compare regularized and nonlinear models using training-only cross-validation.
- Validate with more listings and an independently sourced, documented dataset.
- Review performance by location, property type and price band.
- Improve uncertainty communication and add an app screenshot.

## License and data

Project code is provided under the MIT License. Dataset redistribution terms were not provided, so the CSV is excluded from Git. The repository README documents the exact local filename required to reproduce the run.

## Author

Amanraj434
