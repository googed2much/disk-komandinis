# Water Quality Detection

Run the demo from the repository root in PowerShell with Python 3.11.

```powershell
cd water_app
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000), upload a CSV and select **Run predictions**. Each row shows the actual class and the five models' predicted classes and class-1 probabilities. Green cells indicate a model predicted potable water.

Select **Run sample** to run 30 labeled rows held out by all five models. The bundled CSV includes 15 potable and 15 non-potable samples. [sample.csv](data/sample.csv)

Each model header shows its accuracy. The app divides the number of correct predictions by the number of rows with an actual class, for both the sample and uploaded files.

Use a comma-separated UTF-8 CSV with the nine measurements in their original units. You can upload the [shared test split](../Py_models/shared_data/test.csv) directly. The app preserves IDs and input order. If the file omits `id`, the app numbers samples from 1. It calculates `solids_per_conductivity` and uses only the measurement columns as model inputs. The actual class comes from the CSV's `target` or `Potability` column, where 1 is potable and 0 is not potable. Rows with a missing label show **Not provided**.

The app loads all five saved artifacts from `models/` at startup. Random Forest receives the nine z-scores computed from [the R means and standard deviations](data/standardization_params.csv). KNN and Logistic Regression scale inputs inside their saved pipelines. Decision Tree and XGBoost use the raw measurements and calculated ratio.

The app's scikit-learn files were re-exported for version 1.9.1 without retraining. [convert_models.py](convert_models.py) reproduces the conversion from the team's original model files.

Random Forest was trained on its own split. Accuracy describes the labeled rows in the current run. When uploading the full shared test CSV, those rows include Random Forest training data.
