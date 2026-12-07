"""Select alert thresholds using validation business cost."""
from sklearn.metrics import confusion_matrix

from part_b_baselines import scores


def evaluate(truth, probabilities, threshold):
    predicted = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {"Threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            **scores(truth, predicted), "Cost": int(1200 * fn + 300 * fp)}


def select_thresholds(models, validation):
    curves = {}
    winners = {}
    for name, model in models.items():
        probabilities = model.predict_proba(validation)[:, 1]
        curves[name] = [
            evaluate(validation.churned, probabilities, step / 100) for step in range(10, 91, 5)
        ]
        winners[name] = min(curves[name], key=lambda row: row["Cost"])
    return curves, winners

