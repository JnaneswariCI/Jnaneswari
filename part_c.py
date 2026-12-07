"""Profile subscriber segments, estimate spend, and rank revenue at risk."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.report import section, table

CLUSTER = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
SPEND = ["monthly_recharge_inr", "tenure_months", *VIEWING, "support_calls_90d"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
OUTPUT = Path("outputs")


def cluster(subscribers):
    scaler = StandardScaler()
    standardized = scaler.fit_transform(subscribers[CLUSTER])
    sweep = []
    for count in range(2, 9):
        model = KMeans(n_clusters=count, n_init=10, random_state=42).fit(standardized)
        sweep.append({"K": count, "Inertia": model.inertia_,
                      "Silhouette": silhouette_score(standardized, model.labels_)})
        if count == 4:
            selected = model

    labeled = subscribers.assign(segment_id=selected.labels_)
    groups = labeled.groupby("segment_id")
    profiles = groups[CLUSTER + ["churned"]].mean()
    profiles.insert(0, "Size", groups.size())
    premium = profiles.monthly_recharge_inr.idxmax()
    at_risk = profiles.churned.idxmax()
    names = {premium: "Premium", at_risk: "At-Risk"}
    remaining = profiles.drop(index=list(names)).sort_values("monthly_recharge_inr").index
    names.update(zip(remaining, ("Budget Viewers", "Established Viewers")))
    actions = {
        "Premium": "Provide proactive support to protect the high-value relationship.",
        "At-Risk": "Prioritize onboarding and payment follow-up.",
        "Budget Viewers": "Reinforce the value of the current plan.",
        "Established Viewers": "Review channel preferences during routine outreach.",
    }
    segments = labeled[["subscriber_id", "segment_id"]].assign(segment_name=labeled.segment_id.map(names))
    profiles = profiles.assign(segment_name=profiles.index.map(names))
    profiles["Action"] = profiles.segment_name.map(actions)

    trial = pd.DataFrame([[4, 15, 520]], columns=CLUSTER)
    scaled = scaler.transform(trial)
    distances = np.sqrt(np.sum((selected.cluster_centers_ - scaled[0]) ** 2, axis=1))
    nearest = int(distances.argmin())
    assert selected.predict(scaled)[0] == nearest
    comparison = pd.DataFrame({"Segment": np.arange(len(distances)),
                               "Name": [names[i] for i in range(len(distances))], "Distance": distances})
    return segments, section(
        "Segmentation",
        table(sweep),
        "Adding centers expands the choices available to minimize squared distance, so inertia falls with K. "
        "K=2 has the best silhouette because the two broad groups have stronger relative separation. "
        "Choose K=4 because the inertia curve gives diminishing returns, the silhouette is close to K=3 "
        "and K=5, and the profiles support four distinct retention actions.",
        table(profiles.reset_index()),
        "Cluster IDs are arbitrary labels. Churn is used only to profile the fitted segments.",
        f"The new subscriber scales to {scaled[0].round(4).tolist()}.",
        table(comparison), f"The nearest centroid and K-means prediction both give {names[nearest]}.",
    )


def spend_models(subscribers):
    stayers = subscribers.loc[subscribers.churned.eq(0)]
    x_train, x_test, y_train, y_test = train_test_split(
        stayers[SPEND], stayers.next_cycle_recharge_inr, test_size=0.2, random_state=42)
    assert (len(x_train), len(x_test)) == (1508, 378)
    results, models = [], {}
    for name, estimator in (("Linear", LinearRegression()), ("Ridge", Ridge()),
                            ("Lasso", Lasso(max_iter=10000))):
        pipeline = make_pipeline(StandardScaler(), estimator)
        if name == "Linear":
            alpha = "N/A"
            cv_score = cross_val_score(pipeline, x_train, y_train, cv=5, scoring="r2").mean()
            fitted = pipeline.fit(x_train, y_train)
        else:
            search = GridSearchCV(pipeline, {f"{name.lower()}__alpha": ALPHAS}, cv=5, scoring="r2")
            search.fit(x_train, y_train)
            fitted, cv_score = search.best_estimator_, search.best_score_
            alpha = fitted[-1].alpha
        models[name] = fitted
        prediction = fitted.predict(x_test)
        results.append({"Model": name, "Alpha": alpha, "CV R²": cv_score,
                        "Test R²": r2_score(y_test, prediction), "MAE": mean_absolute_error(y_test, prediction),
                        "RMSE": root_mean_squared_error(y_test, prediction)})

    stability = []
    for name, estimator in (("Linear", LinearRegression()), ("Ridge alpha=30", Ridge(alpha=30))):
        coefficients = []
        for seed in range(5):
            sample = x_train.sample(frac=0.8, random_state=seed)
            fitted = make_pipeline(StandardScaler(), estimator).fit(sample, y_train.loc[sample.index])
            coefficients.append(fitted[-1].coef_[SPEND.index("hours_watched_per_week")])
        stability.append({"Model": name, **{f"Seed {i}": coef for i, coef in enumerate(coefficients)},
                          "Population SD": np.std(coefficients, ddof=0)})
    zero = [feature for feature, coef in zip(SPEND, models["Lasso"][-1].coef_) if coef == 0]
    correlation = subscribers[VIEWING].corr()
    high = [{"First": left, "Second": right, "Correlation": correlation.loc[left, right]}
            for left, right in combinations(VIEWING, 2) if abs(correlation.loc[left, right]) > 0.9]
    return models["Ridge"], section(
        "Collinearity and next-cycle spend",
        table(correlation.reset_index(names="Feature")), table(high),
        f"Stayers-only split has {len(x_train):,} training and {len(x_test)} test rows.", table(results),
        f"Lasso zero coefficients are {', '.join(zero)}. Correlated viewing features carry overlapping signal. "
        "The L1 penalty can set a redundant coefficient to zero while retaining predictive information elsewhere.",
        table(stability),
        "Ridge stabilizes the weekly-hours coefficient across subsamples. "
        "Correlated inputs can make an individual OLS coefficient unstable even when predictions remain accurate.",
    )


def run():
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    scores = pd.read_csv(OUTPUT / "test_scores.csv")
    segments, segment_report = cluster(subscribers)
    ridge, spend_report = spend_models(subscribers)
    candidates = scores.merge(subscribers[["subscriber_id", *SPEND]], on="subscriber_id", validate="one_to_one")
    candidates = candidates.merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id",
                                  validate="one_to_one")
    candidates["predicted_next_recharge_inr"] = ridge.predict(candidates[SPEND])
    candidates["revenue_at_risk_inr"] = candidates.churn_probability * candidates.predicted_next_recharge_inr
    columns = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
               "revenue_at_risk_inr", "segment_name", "churned"]
    top = candidates.nlargest(15, "revenue_at_risk_inr")[columns]
    assert len(candidates) == 480 and len(segments) == 2400 and len(top) == 15
    assert top.churned.sum() >= 9
    segments.to_csv(OUTPUT / "segments.csv", index=False)
    top.to_csv(OUTPUT / "retention_priority.csv", index=False)
    priority_report = section(
        "Revenue at risk", table(top),
        f"The top 15 put INR {top.revenue_at_risk_inr.sum():,.2f} at risk and {top.churned.sum()} actually churned. "
        "The reference forest ranked 12 churners in the top 15 and the acceptance floor is 9.",
        "This demonstration ranks held-out subscribers with already observed outcomes. "
        "A prospective evaluation would require a later, unseen cohort.",
    )
    return "\n\n".join((segment_report, spend_report, priority_report))


if __name__ == "__main__":
    print(run())

