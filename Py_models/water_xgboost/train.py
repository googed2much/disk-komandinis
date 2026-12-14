"""Fit XGBoost and lock the decision threshold using only TRAINVAL."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from xgboost import XGBClassifier

from prepare import SHARED

OUTPUT = Path(__file__).resolve().parent / "results"
SEED = 42


def estimator(point):
    return XGBClassifier(
        learning_rate=0.01 * 30 ** point[0],
        n_estimators=round(100 + 900 * point[1]),
        max_depth=round(2 + 6 * point[2]),
        objective="binary:logistic", tree_method="hist", n_jobs=1, random_state=SEED,
    )


def train():
    OUTPUT.mkdir(exist_ok=True)
    trainval = pd.read_csv(SHARED / "trainval.csv")
    X = trainval.drop(columns=["id", "target"])
    y = trainval.target
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    points, scores, trials = [], [], []
    gp = GaussianProcessRegressor(kernel=Matern(length_scale=0.3, nu=2.5),
                                  normalize_y=True, alpha=1e-5, optimizer=None)
    for step in range(20):
        if step < 6:
            point = rng.random(3)
        else:
            # Expected improvement over the best observed mean fold ROC AUC.
            gp.fit(points, scores)
            candidates = rng.random((2048, 3))
            mean, sd = gp.predict(candidates, return_std=True)
            improvement = mean - max(scores)
            z = improvement / np.maximum(sd, 1e-12)
            point = candidates[np.argmax(improvement * norm.cdf(z) + sd * norm.pdf(z))]
        model = estimator(point)
        score = cross_val_score(model, X, y, cv=folds, scoring="roc_auc").mean()
        points.append(point)
        scores.append(score)
        trials.append({"learning_rate": model.learning_rate, "n_estimators": model.n_estimators,
                       "max_depth": model.max_depth, "cv_roc_auc": score})
    pd.DataFrame(trials).to_csv(OUTPUT / "tuning.csv", index=False)
    best = int(np.argmax(scores))
    model = estimator(points[best])
    oof = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
    fpr, tpr, cutoffs = roc_curve(y, oof)
    finite = np.isfinite(cutoffs)
    threshold = float(cutoffs[finite][np.argmax((tpr - fpr)[finite])])
    model.fit(X, y)
    model.save_model(OUTPUT / "xgboost.ubj")
    (OUTPUT / "fit.json").write_text(json.dumps({**trials[best], "threshold": threshold},
                                                indent=2) + "\n")

    test = pd.read_csv(SHARED / "test.csv")
    probabilities = model.predict_proba(test[X.columns])[:, 1].astype(float)
    test[["id", "target"]].assign(XGBoost=probabilities).to_csv(
        OUTPUT / "predictions.csv", index=False
    )
    print((OUTPUT / "fit.json").read_text())


if __name__ == "__main__":
    train()
