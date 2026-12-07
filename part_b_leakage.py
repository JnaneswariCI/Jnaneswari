"""Measure the effect of two future-only columns on validation scores."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from part_b_preprocessing import pipeline


def leakage_experiment(train, validation):
    results = []
    for include in (False, True):
        model = pipeline(RandomForestClassifier(n_estimators=100, random_state=42), leakage=include)
        predictions = model.fit(train, train.churned).predict(validation)
        results.append({"Future columns used": include,
                        "Accuracy": accuracy_score(validation.churned, predictions),
                        "F1": f1_score(validation.churned, predictions)})
    return results

