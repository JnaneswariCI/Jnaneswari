"""Tune complete churn pipelines using only the training split."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from part_b_preprocessing import pipeline


def tune(train):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    candidates = (
        ("Logistic regression", LogisticRegression(max_iter=1000),
         {"model__C": [0.01, 0.1, 1, 10, 100]}),
        ("Random forest", RandomForestClassifier(random_state=42),
         {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8],
          "model__max_features": [3, 4, 5]}),
    )
    fitted = {}
    summary = []
    for name, model, grid in candidates:
        search = GridSearchCV(pipeline(model), grid, cv=folds, scoring="f1", error_score="raise")
        search.fit(train, train.churned)
        fitted[name] = search.best_estimator_
        count = len(search.cv_results_["params"])
        summary.append({"Model": name, "Combinations": count, "CV fits": count * folds.n_splits,
                        "Best parameters": search.best_params_, "CV F1": search.best_score_,
                        "CV SD": search.cv_results_["std_test_score"][search.best_index_]})
    return fitted, summary

