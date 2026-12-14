"""Tune, fit and evaluate a Decision Tree using the shared water split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             ConfusionMatrixDisplay, auc, precision_recall_curve,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "Py_models" / "shared_data"
OUTPUT = Path(__file__).resolve().parent / "results"
SEED = 42


def parameters(point):
    """Decode a unit-cube point into the Decision Tree search space."""
    return {
        "criterion": "gini" if point[0] < 0.5 else "entropy",
        "max_depth": int(round(2 + point[1] * 18)),
        "min_samples_split": int(round(2 + point[2] * 38)),
        "min_samples_leaf": int(round(1 + point[3] * 19)),
        "ccp_alpha": float(10 ** (-5 + point[4] * (np.log10(0.02) + 5))),
    }


def estimator(point):
    return DecisionTreeClassifier(**parameters(point), random_state=SEED)


def plot_results(trainval, test, probability, threshold):
    """Save test ROC, precision-recall, score histogram, and confusion matrix."""
    truth = test.target.to_numpy()
    predicted = probability >= threshold
    fpr, tpr, _ = roc_curve(truth, probability)
    precision, recall, _ = precision_recall_curve(truth, probability)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    axes[0, 0].plot(fpr, tpr, label=f"Decision Tree (AUC {auc(fpr, tpr):.3f})")
    axes[0, 0].plot([0, 1], [0, 1], ":", color="grey", label="Chance")
    axes[0, 0].set(title="TEST ROC", xlabel="False positive rate", ylabel="True positive rate",
                   xlim=(0, 1), ylim=(0, 1), aspect="equal")
    axes[0, 0].legend()

    axes[0, 1].plot(recall, precision,
                    label=f"Decision Tree (AUC {auc(recall, precision):.3f})")
    axes[0, 1].axhline(truth.mean(), linestyle=":", color="grey", label="Prevalence")
    axes[0, 1].set(title="TEST precision–recall", xlabel="Recall", ylabel="Precision",
                   xlim=(0, 1), ylim=(0, 1), aspect="equal")
    axes[0, 1].legend()

    bins = np.histogram_bin_edges(probability, bins=20)
    for label, name in [(0, "Non-potable (0)"), (1, "Potable (1)")]:
        axes[1, 0].hist(probability[truth == label], bins=bins, density=True,
                        alpha=0.5, label=name)
    axes[1, 0].axvline(threshold, color="black", linestyle="--",
                       label=f"Threshold {threshold:.3f}")
    axes[1, 0].set(title="TEST class-1 probabilities by true class",
                   xlabel="Predicted probability of potable", ylabel="Density")
    axes[1, 0].legend()

    ConfusionMatrixDisplay.from_predictions(truth, predicted, labels=[0, 1], cmap="Blues",
                                            colorbar=False, ax=axes[1, 1], values_format="d")
    axes[1, 1].set(title="Decision Tree on TEST", xlabel="Predicted class", ylabel="True class")
    fig.savefig(OUTPUT / "decision_tree_demo.png", dpi=180)
    fig.savefig(OUTPUT / "decision_tree_evaluation.png", dpi=180)
    plt.close(fig)

    curves, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    roc_ax.plot(fpr, tpr, label=f"Decision Tree  {auc(fpr, tpr):.3f}")
    roc_ax.plot([0, 1], [0, 1], ":", color="grey")
    pr_ax.plot(recall, precision, label=f"Decision Tree  {auc(recall, precision):.3f}")
    pr_ax.axhline(truth.mean(), linestyle=":", color="grey")
    for ax, title, xlabel, ylabel in [
        (roc_ax, "Test ROC", "False positive rate", "True positive rate"),
        (pr_ax, "Test precision–recall", "Recall", "Precision"),
    ]:
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(0, 1), ylim=(0, 1), aspect="equal")
        ax.legend(title="Model   AUC")
    curves.savefig(OUTPUT / "test_curves.png", dpi=180)
    plt.close(curves)


def train():
    OUTPUT.mkdir(exist_ok=True)
    trainval = pd.read_csv(SHARED / "trainval.csv")
    X, y = trainval.drop(columns=["id", "target"]), trainval.target
    folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    points, scores, trials = [], [], []
    gp = GaussianProcessRegressor(kernel=Matern(length_scale=0.3, nu=2.5),
                                  normalize_y=True, alpha=1e-5, optimizer=None)
    for step in range(24):
        if step < 8:
            point = rng.random(5)
        else:
            gp.fit(points, scores)
            candidates = rng.random((2048, 5))
            mean, sd = gp.predict(candidates, return_std=True)
            improvement = mean - max(scores)
            z = improvement / np.maximum(sd, 1e-12)
            point = candidates[np.argmax(improvement * norm.cdf(z) + sd * norm.pdf(z))]
        params = parameters(point)
        score = cross_val_score(estimator(point), X, y, cv=folds,
                                scoring="roc_auc", n_jobs=-1).mean()
        points.append(point)
        scores.append(float(score))
        trials.append({**params, "cv_roc_auc": float(score)})

    pd.DataFrame(trials).to_csv(OUTPUT / "tuning.csv", index=False)
    best = int(np.argmax(scores))
    model = estimator(points[best])
    oof = cross_val_predict(model, X, y, cv=folds, method="predict_proba",
                            n_jobs=-1)[:, 1]
    fpr, tpr, cutoffs = roc_curve(y, oof)
    finite = np.isfinite(cutoffs)
    threshold = float(cutoffs[finite][np.argmax((tpr - fpr)[finite])])
    model.fit(X, y)

    test = pd.read_csv(SHARED / "test.csv")
    probability = model.predict_proba(test[X.columns])[:, 1]
    prediction = probability >= threshold
    metrics = {
        "library": f"scikit-learn {__import__('sklearn').__version__}",
        "folds": 4,
        "search": "Gaussian-process Bayesian optimization: 8 seeded random trials + 16 expected-improvement trials",
        "best_validation_roc_auc": scores[best],
        "selected_parameters": trials[best],
        "threshold_method": "Youden J (sensitivity + specificity - 1) on out-of-fold TRAINVAL probabilities",
        "threshold": threshold,
        "test_accuracy": float(accuracy_score(test.target, prediction)),
        "test_cohen_kappa": float(cohen_kappa_score(test.target, prediction)),
        "test_f1_potable": float(f1_score(test.target, prediction)),
    }
    model_path = OUTPUT / "decision_tree.joblib"
    import joblib
    joblib.dump(model, model_path)
    test[["id", "target"]].assign(DecisionTree=probability).to_csv(
        OUTPUT / "predictions.csv", index=False
    )
    plot_results(trainval, test, probability, threshold)
    (OUTPUT / "fit.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
