"""Training-fitted location grouping to avoid test-set leakage."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class RareLocationGrouper(BaseEstimator, TransformerMixin):
    """Map locations with fewer than min_count training examples to 'other'."""
    def __init__(self, min_count=10):
        self.min_count = min_count
    def fit(self, X, y=None):
        values = pd.Series(X.iloc[:, 0] if hasattr(X, "iloc") else X.ravel()).astype("string").str.strip()
        self.frequent_locations_ = set(values.value_counts()[lambda counts: counts >= self.min_count].index)
        return self
    def transform(self, X):
        values = pd.Series(X.iloc[:, 0] if hasattr(X, "iloc") else X.ravel()).astype("string").str.strip()
        return values.where(values.isin(self.frequent_locations_), "other").to_frame()

    def get_feature_names_out(self, input_features=None):
        """Keep the categorical column name through sklearn pipelines."""
        return input_features if input_features is not None else ["location"]
