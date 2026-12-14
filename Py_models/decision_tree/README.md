# Water Potability with Decision Tree

This standalone implementation predicts potable water (`target = 1`) using the shared team split. It fits an unscaled scikit-learn `DecisionTreeClassifier`; decision trees split directly on feature thresholds and do not require standardization.

## Run the notebook

Open `decision_tree.ipynb` in Jupyter from this directory and choose **Run All**. The first code cell runs the complete tuning, fitting, threshold selection and export workflow. The final cell displays the evaluation figures. The Python environment needs pandas, NumPy, SciPy, scikit-learn, matplotlib, joblib and Jupyter/IPython.

For a terminal run, the same workflow is available as a script:

```bash
python train.py
```

The workflow reads `Py_models/shared_data/trainval.csv` and `test.csv` directly and writes `results/predictions.csv`, `results/fit.json`, `results/tuning.csv`, and the fitted `results/decision_tree.joblib`. The predictions file has one row per held-out ID and the class-1 probability column `DecisionTree`, ready for `water_xgboost/evaluate.py`.

It also saves `results/decision_tree_demo.png` with the TEST score histogram by true class, thresholded confusion matrix in counts, ROC and precision–recall panels. `results/test_curves.png` contains the separate square ROC and precision–recall plots in the team comparison style.

## Tuning and threshold

The search uses four-fold stratified cross-validation within TRAINVAL. A Gaussian-process Bayesian optimizer runs eight seeded random trials followed by sixteen expected-improvement trials. It maximizes mean fold ROC AUC. The search space is:

| Parameter | Range |
|---|---|
| Criterion | Gini or entropy |
| Maximum depth | 2–20 |
| Minimum samples to split | 2–40 |
| Minimum samples per leaf | 1–20 |
| Cost-complexity pruning alpha | 0.00001–0.02, logarithmic |

The selected settings and best mean validation ROC AUC are recorded in `results/fit.json`. For those settings, the script obtains out-of-fold TRAINVAL probabilities, selects the Youden J threshold, then refits the tree on all 1,608 TRAINVAL rows. The fit summary also records TEST accuracy, Cohen's kappa and potable-class F1 at that fixed threshold.

## Included run

The saved run selected Gini, maximum depth 10, minimum split size 4, minimum leaf size 4 and pruning alpha 0.001798. Mean validation ROC AUC was **0.639**; the out-of-fold Youden threshold was **0.317073**. On the shared TEST set, accuracy was **0.598**, Cohen's kappa **0.200** and potable-class F1 **0.562**. The generated probability CSV and complete-precision metrics are in `results/`.

`DecisionTreeClassifier` and `StratifiedKFold` are from scikit-learn. The workflow and code were prepared with OpenAI Codex (GPT-6).
