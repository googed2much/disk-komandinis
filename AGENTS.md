# Lab 4 team handoff

The team is preparing the live **Water Quality Detection** demo. Predict `Potability` for the assigned Kaggle water dataset. Class 1 means potable. The immediate deliverables are the team comparison and live predictions. The final report is a later milestone.

## Use the saved split

Read [shared_data/trainval.csv](shared_data/trainval.csv) and [shared_data/test.csv](shared_data/test.csv) directly in R or Python. These files define the shared outer split for every model. Seed 42 records how the split was created. Read the files to ensure identical membership across languages.

| File | Purpose | Target 0 | Target 1 | Rows |
|---|---|---:|---:|---:|
| `trainval.csv` | Internal validation, tuning, threshold selection and final fit | 960 | 648 | 1,608 |
| `test.csv` | Held-out predictions for the team comparison | 240 | 163 | 403 |

- `id` is the 1-based data-row position in `water_potability_prepared.csv`, excluding its header. Use it to join predictions. `target` is the observed label. Exclude both from model inputs.
- The team's R preparation retained 2,011 complete cases from 3,276 raw samples. It dropped rows with missing values. Describe this choice in the presentation because the lab guidelines specify median imputation. See the [R analysis](R_data_analysis/report.html).
- The shared files contain nine numeric measurements restored to original units with `standardization_params.csv`, plus `solids_per_conductivity`. For models that need scaling, fit the scaler inside each training fold and apply it to the validation fold. Fit the final scaler on all of TRAINVAL. The positive share is 40.3% in TRAINVAL, above the rubric's 30% imbalance trigger.

## Current model work

| Model | Status in this checkout |
|---|---|
| XGBoost | Implemented and trained. The [model README](Py_models/water_xgboost/README.md) contains run commands, tuning ranges, test metrics and the batch CSV demo. Its [prediction file](Py_models/water_xgboost/results/predictions.csv) is ready to join. |
| Random Forest, KNN, Logistic Regression | Assigned to teammates. Their implementations and test predictions were absent from this checkout when this handoff was written. Check for newer work before starting another implementation. |
| Decision Tree | Implemented in [Py_models/decision_tree](Py_models/decision_tree/README.md). It uses the shared split, four-fold stratified Bayesian tuning, an out-of-fold Youden threshold and exports TEST probabilities for the team comparison. |

## Deliverables for each remaining model

1. Use stratified cross-validation within TRAINVAL. The demo rubric calls for at least three folds and rewards Bayesian tuning of meaningful parameters. XGBoost uses three folds. Four folds give the discussed 60% train / 20% validation per round, with the same outer 20% test set. Inner folds may differ across models.
2. Record the library, number of folds, search method, parameter ranges, selected settings and validation metric. Select a classification threshold from out-of-fold TRAINVAL scores, then refit on all 1,608 TRAINVAL rows.
3. Export one CSV row per TEST ID with columns such as `id,target,KNN`. Use a unique model column name containing the **probability of class 1**. Report the threshold and TEST accuracy, Cohen's kappa and positive-class F1 alongside the CSV so the team can reproduce the confusion matrix.

## Assemble the demo

From `Py_models/water_xgboost/`, run the following with the actual paths to the other prediction files, including Decision Tree. The script loads XGBoost predictions automatically, checks the 403 IDs and their labels, and writes the joined predictions and combined square ROC and precision–recall plots under `results/`.

```bash
python evaluate.py path/to/rf.csv path/to/knn.csv path/to/logit.csv ../decision_tree/results/predictions.csv
```

The script's confusion matrix and output histogram are specific to XGBoost. For the final presentation, show the selected best model's test confusion matrix in counts and its overlapping score histogram by true class. Include the data setup and class-conditional EDA, name each member's actual model, language, library and LLM assistance, and rehearse the batch CSV demo within the team's 20-minute presentation.
