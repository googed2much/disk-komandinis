"""Re-export the team's trusted sklearn artifacts for the demo runtime."""

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, _tree


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "Py_models"
TREE_TYPE = _tree.Tree


class NumericTreeExport:
    """Convert the sklearn 1.10 tree state for numeric-only models to 1.9."""

    def __init__(self, feature_count, class_counts, output_count, category_counts):
        if not np.all(category_counts == -1):
            raise ValueError("This conversion supports only numeric features.")
        self.tree = TREE_TYPE(feature_count, class_counts, output_count)

    def __setstate__(self, state):
        original_nodes = state["nodes"]
        kinds = np.where(original_nodes["left_child"] == -1, -1, 0)
        if not np.array_equal(original_nodes["split_kind"], kinds):
            raise ValueError("This conversion supports only numeric splits.")
        numeric_nodes = np.zeros(original_nodes.shape, dtype=_tree.NODE_DTYPE)
        for field in numeric_nodes.dtype.names:
            numeric_nodes[field] = original_nodes[field]
        self.tree.__setstate__({**state, "nodes": numeric_nodes})


def main():
    if sklearn.__version__ != "1.9.1":
        raise RuntimeError("Run this conversion with scikit-learn 1.9.1.")

    with patch.object(_tree, "Tree", NumericTreeExport):
        forest = joblib.load(SOURCE / "forest" / "forest.joblib")
        decision_tree = joblib.load(SOURCE / "decision_tree" / "results" / "decision_tree.joblib")
    if not isinstance(forest, RandomForestClassifier) or not isinstance(decision_tree, DecisionTreeClassifier):
        raise ValueError("Expected the team's fitted forest and decision tree.")
    for estimator in [*forest.estimators_, decision_tree]:
        estimator.tree_ = estimator.tree_.tree

    models = {
        "forest.joblib": forest,
        "decision_tree.joblib": decision_tree,
        "knn.joblib": joblib.load(SOURCE / "knn" / "knn.joblib"),
        "logistic_regression.joblib": joblib.load(SOURCE / "logistic_regression" / "logistic_regression.joblib"),
    }
    for filename, model in models.items():
        joblib.dump(model, ROOT / "models" / filename, compress=3)


if __name__ == "__main__":
    main()
