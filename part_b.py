"""Run the churn experiments, choose a model, and write test scores."""
from part_b_baselines import baselines
from part_b_features import split_data
from part_b_final import explain_models, persist
from part_b_leakage import leakage_experiment
from part_b_preprocessing import preprocessing_stats
from part_b_threshold import evaluate, select_thresholds
from part_b_tuning import tune
from src.report import section, table


def run():
    frame, train, validation, test = split_data()
    splits = [{"Set": name, "Rows": len(part), "Churned": part.churned.sum()}
              for name, part in (("Train", train), ("Validation", validation), ("Test", test))]
    assert [(row["Rows"], row["Churned"]) for row in splits] == [(1440, 308), (480, 103), (480, 103)]
    preprocessing = preprocessing_stats(train, frame)
    leakage = leakage_experiment(train, validation)
    baseline, depths = baselines(train, validation)
    models, tuning = tune(train)
    curves, winners = select_thresholds(models, validation)
    selected = min(winners, key=lambda name: winners[name]["Cost"])
    tested = {
        name: evaluate(test.churned, model.predict_proba(test)[:, 1], winners[name]["Threshold"])
        for name, model in models.items()
    }
    final = tested[selected]
    assert final["Cost"] <= 74160 and final["Recall"] >= 0.55 and final["F1"] >= 0.50
    persist(models[selected], test)
    importance, coefficients = explain_models(models)
    consistency = min(tuning, key=lambda row: row["CV SD"])["Model"]
    return "\n\n".join([
        section("Problem framing", table([
            {"Question": "What decision?", "Answer": "Who should receive proactive retention outreach?"},
            {"Question": "Who acts and how?", "Answer": "The retention desk prioritizes likely churners for contact."},
            {"Question": "What is the target?", "Answer": "churned, cancellation in April 2026."},
            {"Question": "What type of target?", "Answer": "Binary category encoded as 0 or 1."},
            {"Question": "What is the error cost?", "Answer": "INR 1,200 per missed churner and INR 300 per needless offer."},
        ]), f"Churned {frame.churned.sum()} of {len(frame)} ({frame.churned.mean():.2%}). "
            f"Missing recency {frame.recency_days.isna().sum()}.", table(splits),
            "Training fits transformations and models, validation selects thresholds and the model, "
            "and the held-out test split is used only after selection."),
        section("Leakage experiment", table(leakage),
                "Closure requests are logged during cancellation. Next-cycle amounts arrive after the decision and "
                "their missingness is linked to churn. Both are excluded from the production feature list."),
        section("Training-only preprocessing", table([preprocessing]),
                "Training and full tenure means differ because the split contains a sample of subscribers."),
        section("Baselines and depth sweep", table(baseline), table(depths),
                "Training accuracy keeps rising even as validation F1 declines at larger depths. "
                "Greedy splits can adapt to sample-specific noise once trees have enough depth."),
        section("Cross-validation", table(tuning),
                f"{consistency} has the smaller fold-to-fold F1 spread, which indicates more stable "
                "performance across resamples of the training data."),
        section("Validation cost and holdout metrics",
                table([{"Model": name, "Threshold": row["Threshold"], "Cost": row["Cost"]}
                       for name, curve in curves.items() for row in curve]),
                table([{"Model": name, **row} for name, row in tested.items()]),
                table([{"Model": name, "Validation threshold": row["Threshold"], "Validation cost": row["Cost"]}
                       for name, row in winners.items()]),
                "The forest reference was INR 51,900 on validation and INR 54,600 on test. "
                "The logistic reference was INR 56,400 on validation and INR 51,000 on test. "
                "The comparison allows variation across model builds within the published tolerances.",
                f"No action costs INR {1200 * test.churned.sum():,}. Offering everyone costs "
                f"INR {300 * test.churned.eq(0).sum():,}.",
                f"{selected} had the lowest validation cost, INR {winners[selected]['Cost']:,}. "
                "Logistic regression gives the desk directional coefficients for individual inputs. "
                "The forest offers a ranked view of feature importance and captures nonlinear interactions. "
                "The held-out evaluation confirms the selected model passes all three acceptance bars."),
        section("Interpretation and saved model", table(importance), table(coefficients),
                "Support calls reflect friction, recency reflects disengagement, and tenure reflects "
                "the length of the customer relationship. Importances summarize model reliance.",
                "The reloaded pipeline reproduced every test probability exactly. The imputer, scaler, "
                "encoder, tuning folds and threshold search used zero test rows."),
    ])


if __name__ == "__main__":
    print(run())

