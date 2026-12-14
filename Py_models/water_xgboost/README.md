# Water potability with XGBoost

The Lab 4 introduction gives example models and tuning ranges. Slide 10 explicitly includes XGBoost. It adds a fourth algorithm to the team's stated Random Forest, KNN and Logistic Regression lineup. The demo rubric requires at least five team models.

## Run the live demo

Use Python 3.13 or 3.14. From `Py_models/water_xgboost`, activate the project environment and start the API. The fitted model and its training-derived threshold are in `results/`.

```bash
source .venv/bin/activate
python -m uvicorn demo:app --host 127.0.0.1 --port 8000
```

Open [the demo](http://127.0.0.1:8000), paste the first two data rows from [test.csv](../../shared_data/test.csv), and select **Predict with XGBoost**. The first two IDs, 2 and 9, yield probabilities of 0.4000 and 0.6121 and predicted classes of 0 and 1. The endpoint accepts a header optionally and ignores the target when predicting. To demonstrate the same batch request in a second terminal, run:

```bash
head -n 3 ../../shared_data/test.csv | curl -sS -H 'Content-Type: text/csv' \
  --data-binary @- http://127.0.0.1:8000/predict
```

On a fresh checkout, create the environment once with `python -m venv .venv` and install the dependencies with `.venv/bin/python -m pip install -r requirements.txt`.

## Data and shared hold-out

The task is to predict the dataset's binary label for suitability for human consumption. Slide 5 labels the task “3,276 × 8”. The team's raw-data report records 3,276 samples with **nine measured predictors plus one target**. The repository's R download script points to the assigned [Kaggle Water Quality and Potability dataset](https://www.kaggle.com/datasets/uom190346a/water-quality-and-potability).

The XGBoost inputs come from the team's two R exports, `water_potability_prepared.csv` and `standardization_params.csv`. The R preparation dropped 1,265 rows containing missing measurements, leaving 2,011 complete cases. The lab guidelines call for median imputation of missing numeric values. Reproducing that approach would require the raw CSV and a new common split for every model. These results describe the complete-case cohort. The [R report](../../R_data_analysis/report.html) gives the raw dimensions, class counts and missingness.

The nine original predictors are numeric. The supplied means and standard deviations reverse the R transformation with `original = z * sd + mean`. This lets the team interpret the measurements and compute a solids-to-conductivity ratio in original units. The tree model uses threshold splits and needs no z-scoring. There are zero categorical predictors and no dummy columns. The ratio expresses how much dissolved material is present relative to conductivity. Non-finite ratios are replaced with zero.

| Predictor | Meaning | Mean | SD | Median | Min–max |
|---|---|---:|---:|---:|---:|
| ph | Water acidity or alkalinity | 7.09 | 1.57 | 7.03 | 0.23–14.00 |
| Hardness | Dissolved minerals contributing to hardness | 195.97 | 32.64 | 197.19 | 73.49–317.34 |
| Solids | Total dissolved solids | 21917.44 | 8642.24 | 20933.51 | 320.94–56488.67 |
| Chloramines | Chloramine disinfectant concentration | 7.13 | 1.58 | 7.14 | 1.39–13.13 |
| Sulfate | Dissolved sulfate concentration | 333.22 | 41.21 | 332.23 | 129.00–481.03 |
| Conductivity | Water's ability to conduct electricity | 426.53 | 80.71 | 423.46 | 201.62–753.34 |
| Organic_carbon | Organic carbon concentration | 14.36 | 3.32 | 14.32 | 2.20–27.01 |
| Trihalomethanes | Concentration of disinfection by-products | 66.40 | 16.08 | 66.54 | 8.58–124.00 |
| Turbidity | Cloudiness | 3.97 | 0.78 | 3.97 | 1.45–6.49 |
| solids_per_conductivity | Solids divided by Conductivity | 53.30 | 23.93 | 49.93 | 0.89–162.28 |

[trainval.csv](../../shared_data/trainval.csv) and [test.csv](../../shared_data/test.csv) define the team's shared stratified 80/20 split (seed 42). Use these exact IDs for every model. Each ID is the 1-based data-row position in the **prepared** CSV, excluding its header. A model using standardized measurements can select the same rows by ID. The final column, `target`, is the original `Potability` label.

| Partition | Non-potable (0) | Potable (1) | Potable share |
|---|---:|---:|---:|
| Raw Kaggle data | 1,998 | 1,278 | 39.0% |
| All complete cases | 1,200 | 811 | 40.3% |
| TRAINVAL | 960 | 648 | 40.3% |
| TEST | 240 | 163 | 40.4% |

The minority share exceeds the rubric's 30% trigger, so training uses the original class proportions. The class-conditional pH histogram shows substantial overlap. Water pH alone separates these groups poorly.

## Training and results

Run from this directory with the environment active. The first command reproduces the included splits from the two repository-root exports. Only use it when rebuilding those files.

```bash
python prepare.py ../../water_potability_prepared.csv ../../standardization_params.csv
python train.py
python evaluate.py
```

Python XGBoost builds trees sequentially, with each round correcting the preceding ensemble. A Gaussian-process Bayesian search uses six seeded random trials followed by fourteen expected-improvement trials. Every setting is scored by mean ROC AUC on the same three stratified TRAINVAL folds. The objective is binary logistic. The positive class is potable. Code and workflow assistance used OpenAI Codex (GPT-6).

| Main setting | Search range | Selected |
|---|---|---:|
| Learning rate | 0.01–0.30, log scale | 0.049215 |
| Boosting rounds | 100–1,000, integer | 128 |
| Maximum tree depth | 2–8, integer | 8 |

The best mean validation ROC AUC was **0.674**. Out-of-fold training probabilities for the selected settings gave a Youden threshold of **0.418890** (maximizing sensitivity + specificity − 1). The final model was fitted to all 1,608 TRAINVAL rows. At that threshold it correctly identified 93 of the 163 potable test samples and 170 of the 240 non-potable samples.

| Test ROC AUC | Test PR AUC (trapezoidal) | Accuracy | Cohen's kappa | F1 (potable) |
|---:|---:|---:|---:|---:|
| 0.707 | 0.636 | 0.653 | 0.279 | 0.571 |

| Ground truth | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Non-potable (0) | 170 | 70 |
| Potable (1) | 70 | 93 |

Use [the square ROC and PR plots](results/test_curves.png) and [the histograms and confusion matrix](results/xgboost_demo.png) in the slides. The ROC diagonal and PR prevalence line give the chance baselines.

## Team comparison

Share [predictions.csv](results/predictions.csv). It contains one row per held-out sample and the columns `id,target,XGBoost`. Once partners supply test probabilities on the same IDs, run `python evaluate.py path/to/rf.csv path/to/knn.csv path/to/logit.csv path/to/fifth.csv`. Each file needs `id,target` and a uniquely named probability column for class 1. This validates every ID and observed target, joins by ID and redraws the ROC and PR panels with all models.

For the team presentation, use the winning model's thresholded test confusion matrix and output histogram, identify each member's actual contribution and keep the total presentation within 20 minutes. The included histogram and matrix describe XGBoost only.
