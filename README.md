# Bengaluru House Price Prediction Using Linear Regression

An educational end-to-end machine learning project that estimates Bengaluru residential prices in Indian rupees using a scikit-learn Linear Regression pipeline and a lightweight Streamlit app.

## Business problem and objectives

Home prices vary with size, configuration and location. This project turns historical listings into a beginner-friendly baseline estimate and demonstrates a complete supervised regression workflow: inspect data, clean it, prevent leakage, train, evaluate, interpret and serve predictions.

## Dataset

The project uses the publicly available [Bengaluru House Price dataset on Kaggle](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data), commonly named `Bengaluru_House_Data.csv`. It contains listing fields including area type, availability, location, size, total square feet, bathrooms, balconies and price. Price is measured in lakh rupees.

Put the CSV at `data/raw/Bengaluru_House_Data.csv`. A copy supplied with this workspace is preserved there and excluded from Git because redistribution terms have not been confirmed. If you do not have the file, download it from the Kaggle source above and place it at that path. The original file is never edited.

## Technologies

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit, Jupyter and pytest.

## Project architecture

```text
data/raw/             Original CSV (kept out of Git)
data/processed/       Optional generated datasets
notebooks/            Five guided analysis and modeling notebooks
src/                  Cleaning, feature engineering, training and prediction
models/               Serialized complete pipeline (generated locally)
reports/figures/      Diagnostic and coefficient plots (generated locally)
reports/model_results/ Evaluation metrics and coefficient table
app/                  Streamlit interface
tests/                Small synthetic unit tests
```

## Machine learning workflow

1. Explore shape, schema, missing values, duplicates, distributions, location variation, correlations and potential outliers in `notebooks/01_data_exploration.ipynb`.
2. Parse square-foot ranges using their midpoint; unparseable unit formats become missing. Extract BHK from `size`, trim location whitespace, coerce numeric columns, remove exact duplicates, and drop records missing essential target or dimensions. Missing bath and balcony values are imputed from training data.
3. Use price per square foot for exploration only. Since it is derived from the target, it is not a model input. Potential outliers are investigated and not automatically removed just to improve scores.
4. Split the data into training and test partitions (80/20, `random_state=42`). Fit median numeric imputation, scaling, rare-location grouping (minimum 10 training examples), and one-hot encoding only on training data through a scikit-learn `Pipeline` and `ColumnTransformer`.
5. Fit `LinearRegression` and evaluate once on held-out test data. The serialized Joblib artifact contains the full preprocessing and model pipeline so inference follows the same schema.

## Linear Regression concepts

The dependent variable is listing price in lakh rupees. Independent variables are total square feet, BHK, bathroom count, balcony count and location. The model predicts a weighted sum of the transformed inputs plus an intercept. The intercept is the model's baseline at zero-valued transformed inputs; it is not generally a realistic home price. A coefficient describes the model's conditional association for a feature when other transformed inputs are held fixed. One-hot location coefficients are relative to an omitted reference location. Correlated predictors can make individual coefficients unstable. Coefficients do not establish causation.

Residuals are actual minus predicted prices. MAE is average absolute error in lakhs, MSE is average squared error in lakh-squared units, RMSE is the square root of MSE in lakhs, and R² compares the model with predicting the test-set mean.

## Actual model performance

Latest run using the supplied CSV, with the held-out test set containing 2,546 listings:

| Metric | Result |
|---|---:|
| MAE | 45.53 lakh |
| MSE | 16,764.40 lakh² |
| RMSE | 129.48 lakh |
| R² | 0.403 |

These are generated metrics, not targets. They show a baseline with substantial error. Bengaluru prices have nonlinear size and location effects, listing data is noisy, and high-price outliers affect squared-error metrics. The model is a learning project, not an appraisal. Run training to regenerate the exact result files.

## Installation and usage

Use Python 3.11 or newer and install dependencies in a virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Train/evaluate and generate the saved model and reports:

```bash
python -m src.train
```

Launch the application after training:

```bash
streamlit run app/app.py
```

The app accepts location, area, BHK, bathrooms and balcony count. It displays the estimate in rupees and lakhs and loads evaluation metrics from the generated report.

## Generated evaluation figures

The figures below are generated by `python -m src.train` from the actual held-out predictions and fitted coefficients.

![Actual versus predicted prices and residual diagnostics](reports/figures/model_diagnostics.png)

![Largest positive model coefficients](reports/figures/coefficients.png)

## Screenshots

The Streamlit app is implemented in `app/app.py`. This environment could not reach the local app server, so an interface screenshot is not available yet. After launching the app on your machine, capture its interface and add it here.

## Tests

Run `python -m pytest -q`. Unit tests use small synthetic fixtures and do not train on the real test partition.

## Future improvements

- Compare against regularized and nonlinear regression baselines using cross-validation.
- Investigate domain-informed outlier handling and property-area definitions.
- Validate performance by location and price range, and improve prediction uncertainty communication.
- Add a model card, refreshed data provenance and captured application screenshots.

## License

Project code is provided under the MIT License. Dataset use and redistribution remain governed by the Kaggle publisher's terms; the CSV is excluded from version control.

## Author

Amanraj434
