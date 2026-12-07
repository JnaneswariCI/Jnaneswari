"""Training-only transformations for every churn classifier."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, NUMERIC


def preprocessor(leakage=False):
    numeric = NUMERIC + (["next_cycle_recharge_inr"] if leakage else [])
    categorical = CATEGORICAL + (["closure_request_logged"] if leakage else [])
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), categorical),
    ])


def pipeline(model, leakage=False):
    return Pipeline([("prep", preprocessor(leakage)), ("model", model)])


def preprocessing_stats(train, frame):
    prep = preprocessor().fit(train)
    values = prep.transform(train)
    if hasattr(values, "toarray"):
        values = values.toarray()
    assert not np.isnan(values).any()
    numeric = prep.named_transformers_["num"]
    return {
        "Transformed columns": values.shape[1],
        "Median age": numeric.named_steps["simpleimputer"].statistics_[NUMERIC.index("age")],
        "Training tenure mean": numeric.named_steps["standardscaler"].mean_[NUMERIC.index("tenure_months")],
        "Full tenure mean": frame.tenure_months.mean(),
        "Missing transformed values": np.isnan(values).sum(),
    }

