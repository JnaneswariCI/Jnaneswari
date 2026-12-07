"""Interpret the tuned models and persist the selected churn pipeline."""
from pathlib import Path

import joblib
import numpy as np


def explain_models(models):
    forest, logistic = models["Random forest"], models["Logistic regression"]
    importance = sorted(zip(forest["prep"].get_feature_names_out(), forest["model"].feature_importances_),
                        key=lambda pair: pair[1], reverse=True)
    coefficients = dict(zip(logistic["prep"].get_feature_names_out(), logistic["model"].coef_[0]))
    readings = {
        "support_calls_90d": "Frequent calls can signal unresolved problems.",
        "tenure_months": "Longer relationships may indicate loyalty.",
        "n_failed_6m": "Payment failures can interrupt service and precede cancellation.",
    }
    return (
        [{"Feature": name, "Importance": value} for name, value in importance[:5]],
        [{"Feature": name, "Coefficient": coefficients[f"num__{name}"], "Business reading": reading}
         for name, reading in readings.items()],
    )


def persist(model, test):
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    filename = output / "churn_model.joblib"
    probabilities = model.predict_proba(test)[:, 1]
    joblib.dump(model, filename)
    assert np.array_equal(joblib.load(filename).predict_proba(test)[:, 1], probabilities)
    test.assign(churn_probability=probabilities)[["subscriber_id", "churn_probability", "churned"]].to_csv(
        output / "test_scores.csv", index=False,
    )

