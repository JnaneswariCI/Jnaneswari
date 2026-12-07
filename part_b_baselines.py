"""Compare simple classifiers and decision tree depths on validation data."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from part_b_preprocessing import pipeline


def scores(truth, predicted):
    return {
        "Accuracy": accuracy_score(truth, predicted),
        "Precision": precision_score(truth, predicted, zero_division=0),
        "Recall": recall_score(truth, predicted, zero_division=0),
        "F1": f1_score(truth, predicted, zero_division=0),
    }


def baselines(train, validation):
    results = [{"Model": "Majority", "Training accuracy": train.churned.eq(0).mean(),
                **scores(validation.churned, np.zeros(len(validation), dtype=int))}]
    for name, estimator in (
        ("Logistic regression", LogisticRegression(max_iter=1000)),
        ("Decision tree", DecisionTreeClassifier(random_state=42)),
        ("Random forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ):
        fitted = pipeline(estimator).fit(train, train.churned)
        results.append({"Model": name, "Training accuracy": fitted.score(train, train.churned),
                        **scores(validation.churned, fitted.predict(validation))})

    depths = []
    for depth in range(1, 11):
        fitted = pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(train, train.churned)
        depths.append({"Depth": depth, "Training accuracy": fitted.score(train, train.churned),
                       "Validation F1": f1_score(validation.churned, fitted.predict(validation))})
    return results, depths

