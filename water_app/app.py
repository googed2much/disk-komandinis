import csv
import io
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent
MEASUREMENTS = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity",
    "Organic_carbon", "Trihalomethanes", "Turbidity",
]
MODEL_FILES = [
    ("XGBoost", "xgboost.ubj", 0.418889582157135),
    ("Random Forest", "forest.joblib", 0.370),
    ("KNN", "knn.joblib", 0.38408463413400473),
    ("Logistic Regression", "logistic_regression.joblib", 0.4883990662916205),
    ("Decision Tree", "decision_tree.joblib", 0.3170731707317073),
]
MAX_CSV_BYTES = 2 * 1024 * 1024
templates = Jinja2Templates(directory=ROOT / "templates")


@asynccontextmanager
async def lifespan(app: FastAPI):
    models = {}
    for name, filename, threshold in MODEL_FILES:
        path = ROOT / "models" / filename
        if path.suffix == ".ubj":
            model = XGBClassifier(n_jobs=1)
            model.load_model(path)
        else:
            model = joblib.load(path)
        positive_column = list(model.classes_).index(1)
        models[name] = (model, threshold, positive_column)

    params = pd.read_csv(ROOT / "data" / "standardization_params.csv").set_index("feature")
    params = params.loc[MEASUREMENTS, ["mean", "sd"]]
    if not params.index.is_unique or not np.isfinite(params).all().all() or not params.sd.gt(0).all():
        raise ValueError("Invalid standardization parameters.")
    app.state.models = models
    app.state.params = params
    yield


app = FastAPI(title="Water Quality Detection", lifespan=lifespan)


def read_measurements(content: bytes) -> tuple[list[str], pd.DataFrame, list[int | None]]:
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    header = [column.strip() for column in next(reader, [])]
    if len(set(header)) != len(header):
        raise ValueError("The CSV header contains duplicate column names.")
    missing = [column for column in MEASUREMENTS if column not in header]
    if missing:
        raise ValueError("Missing CSV columns: " + ", ".join(missing) + ".")

    measurement_indices = [header.index(column) for column in MEASUREMENTS]
    id_index = header.index("id") if "id" in header else None
    label_column = next((name for name in ("target", "Potability") if name in header), None)
    label_index = header.index(label_column) if label_column is not None else None
    ids = []
    records = []
    actual_classes = []
    for row in reader:
        if not row:
            continue
        line = reader.line_num
        if len(row) != len(header):
            raise ValueError(f"CSV line {line} has {len(row)} fields. Expected {len(header)}.")
        sample_id = row[id_index].strip() if id_index is not None else str(len(records) + 1)
        if not sample_id:
            raise ValueError(f"CSV line {line} has an empty id.")
        label = row[label_index].strip() if label_index is not None else ""
        if label:
            try:
                actual_class = float(label)
            except ValueError:
                actual_class = np.nan
            if actual_class not in (0, 1):
                raise ValueError(f"CSV line {line} needs 0 or 1 in {label_column}.")
            actual_classes.append(int(actual_class))
        else:
            actual_classes.append(None)
        values = []
        for column, index in zip(MEASUREMENTS, measurement_indices):
            try:
                value = float(row[index])
            except ValueError:
                value = np.nan
            if not np.isfinite(value):
                raise ValueError(f"CSV line {line} needs a finite number in {column}.")
            values.append(value)
        ids.append(sample_id)
        records.append(values)

    if not records:
        raise ValueError("The CSV contains no samples.")
    if len(set(ids)) != len(ids):
        raise ValueError("Sample IDs must be unique.")
    return ids, pd.DataFrame(records, columns=MEASUREMENTS), actual_classes


def predict_samples(ids, measurements, models, params):
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = measurements["Solids"] / measurements["Conductivity"]
        standardized = (measurements - params["mean"]) / params["sd"]
        original_units = measurements.assign(solids_per_conductivity=ratio.where(np.isfinite(ratio), 0))
        finite_model_inputs = (
            np.isfinite(standardized.to_numpy(dtype=np.float32)).all()
            and np.isfinite(original_units.to_numpy(dtype=np.float32)).all()
        )
    if not finite_model_inputs:
        raise ValueError("A measurement or calculated ratio is outside the models' numeric range.")

    rows = [{"id": sample_id, "predictions": []} for sample_id in ids]
    for name, (model, threshold, positive_column) in models.items():
        if name == "Random Forest":
            inputs = standardized.to_numpy()
        else:
            inputs = original_units.loc[:, list(model.feature_names_in_)]
        probabilities = model.predict_proba(inputs)[:, positive_column]
        for row, probability in zip(rows, probabilities):
            row["predictions"].append({
                "probability": float(probability),
                "potable": bool(probability >= threshold),
            })
    return rows


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/predict", response_class=HTMLResponse)
def predict(request: Request, file: UploadFile = File(...)):
    content = file.file.read(MAX_CSV_BYTES + 1)
    if len(content) > MAX_CSV_BYTES:
        return templates.TemplateResponse(
            request, "index.html", {"error": "Choose a CSV file of up to 2 MB."}, status_code=413
        )
    return render_predictions(request, content, file.filename)


@app.post("/sample", response_class=HTMLResponse)
def run_sample(request: Request):
    sample = ROOT / "data" / "sample.csv"
    return render_predictions(request, sample.read_bytes(), sample.name)


def render_predictions(request: Request, content: bytes, filename: str | None):
    try:
        ids, measurements, actual_classes = read_measurements(content)
        rows = predict_samples(ids, measurements, request.app.state.models, request.app.state.params)
    except UnicodeDecodeError:
        return templates.TemplateResponse(
            request, "index.html", {"error": "Save the CSV as UTF-8 and upload it again."}, status_code=422
        )
    except (ValueError, csv.Error) as error:
        return templates.TemplateResponse(request, "index.html", {"error": str(error)}, status_code=422)

    labeled_rows = []
    for row, actual_class in zip(rows, actual_classes, strict=True):
        row["actual_class"] = actual_class
        if actual_class is not None:
            labeled_rows.append(row)

    model_scores = [
        {
            "name": name,
            "correct": sum(row["predictions"][index]["potable"] == row["actual_class"] for row in labeled_rows),
        }
        for index, name in enumerate(request.app.state.models)
    ]

    return templates.TemplateResponse(request, "index.html", {
        "filename": filename,
        "model_scores": model_scores,
        "labeled_count": len(labeled_rows),
        "rows": rows,
    })
