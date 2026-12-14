"""Create demo figures and optionally combine teammates' test probability columns."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc, cohen_kappa_score,
                             f1_score, precision_recall_curve, roc_curve)

from prepare import SHARED

OUTPUT = Path(__file__).resolve().parent / "results"


def collect(test, files):
    truth = test.set_index("id").target
    result = truth.to_frame()
    for path in files:
        table = pd.read_csv(path).set_index("id")
        if not table.index.is_unique or set(table.index) != set(truth.index):
            raise ValueError(f"{path}: IDs must match every shared TEST ID exactly once.")
        table = table.loc[truth.index]
        if not table.target.equals(truth):
            raise ValueError(f"{path}: TEST labels differ for shared IDs.")
        scores = table.drop(columns="target")
        if scores.empty or not scores.apply(lambda s: s.between(0, 1).all()).all():
            raise ValueError(f"{path}: expected probability columns in [0, 1].")
        result = result.join(scores)
    return result


def histogram(ax, values, truth, title, xlabel):
    bins = np.histogram_bin_edges(values, bins=20)
    for label, name in [(0, "Non-potable"), (1, "Potable")]:
        ax.hist(values[truth == label], bins=bins, density=True, alpha=0.5, label=name)
    ax.set(title=title, xlabel=xlabel, ylabel="Density")
    ax.legend()


def evaluate(others):
    test = pd.read_csv(SHARED / "test.csv")
    train = pd.read_csv(SHARED / "trainval.csv")
    result = collect(test, [OUTPUT / "predictions.csv", *others])
    if others:
        result.to_csv(OUTPUT / "combined_predictions.csv")
    fig, (roc, pr) = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    roc.plot([0, 1], [0, 1], ":", color="grey")
    pr.axhline(result.target.mean(), linestyle=":", color="grey")
    for name in result.drop(columns="target"):
        fpr, tpr, _ = roc_curve(result.target, result[name])
        precision, recall, _ = precision_recall_curve(result.target, result[name])
        roc.plot(fpr, tpr, label=f"{name}  {auc(fpr, tpr):.3f}")
        pr.plot(recall, precision, label=f"{name}  {auc(recall, precision):.3f}")
    for ax, title, xlabel, ylabel in [(roc, "Test ROC", "False positive rate", "True positive rate"),
                                       (pr, "Test precision–recall", "Recall", "Precision")]:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.legend(title="Model   AUC", fontsize="small")
    fig.savefig(OUTPUT / "test_curves.png", dpi=180)
    plt.close(fig)

    threshold = json.loads((OUTPUT / "fit.json").read_text())["threshold"]
    pred = result.XGBoost >= threshold
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    histogram(axes[0], train.ph, train.target, "Training pH by class", "pH")
    histogram(axes[1], result.XGBoost, result.target, "Test scores by class", "P(potable)")
    axes[1].axvline(threshold, color="black", linestyle="--", label=f"Threshold {threshold:.3f}")
    axes[1].legend()
    ConfusionMatrixDisplay.from_predictions(result.target, pred, labels=[0, 1], cmap="Blues",
                                            colorbar=False, ax=axes[2], values_format="d")
    axes[2].set_title("XGBoost on TEST")
    axes[2].set_xlabel("Predicted class")
    axes[2].set_ylabel("True class")
    fig.savefig(OUTPUT / "xgboost_demo.png", dpi=180)
    plt.close(fig)
    metrics = dict(accuracy=accuracy_score(result.target, pred),
                   kappa=cohen_kappa_score(result.target, pred), f1=f1_score(result.target, pred))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="*", help="Other id,target,model CSVs")
    evaluate(parser.parse_args().predictions)
