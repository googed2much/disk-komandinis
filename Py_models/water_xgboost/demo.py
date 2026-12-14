"""Serve predictions for one or more complete rows pasted from shared_data/test.csv."""

import csv
import json
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from xgboost import XGBClassifier

RESULTS = Path(__file__).resolve().parent / "results"
model = XGBClassifier(n_jobs=1)
model.load_model(RESULTS / "xgboost.ubj")
threshold = json.loads((RESULTS / "fit.json").read_text())["threshold"]
features = list(model.feature_names_in_)
header = ["id", *features, "target"]
app = FastAPI(title="Water potability demo")


@app.get("/", response_class=HTMLResponse)
def page():
    return """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Water potability · XGBoost</title>
<style>
body {font: 1rem/1.5 "Source Sans 3", sans-serif; max-width: 52rem; margin: 3rem auto; padding: 0 1rem; color: #173c42}
textarea {width: 100%; box-sizing: border-box; padding: .8rem; margin: .5rem 0}
button {background: #145967; color: white; padding: .6rem 1.4rem; border: 0; cursor: pointer}
pre {overflow: auto; font-size: 1rem}
</style>
<main><h1>Water potability</h1>
<form><label for="rows">Paste one or more complete rows from <code>test.csv</code>.</label>
<textarea required id="rows" rows="5" spellcheck="false"></textarea>
<button>Predict with XGBoost</button></form><pre aria-live="polite"></pre></main>
<script>
document.querySelector("form").onsubmit = async event => {
    event.preventDefault();
    const output = document.querySelector("pre");
    try {
        const response = await fetch("/predict", {method: "POST",
            headers: {"Content-Type": "text/csv"}, body: document.querySelector("textarea").value});
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail);
        output.textContent = ["ID     P(potable)     Predicted class", ...data.map(row =>
            String(row.id).padEnd(7) + row.probability_potable.toFixed(4).padEnd(15) +
            (row.predicted_class ? "1 · potable" : "0 · non-potable"))].join("\\n");
    } catch (error) { output.textContent = error.message; }
};
</script></html>"""


@app.post("/predict")
def predict(rows: str = Body(media_type="text/csv")):
    try:
        records = [row for row in csv.reader(StringIO(rows), strict=True) if row]
        if records and records[0] == header:
            records.pop(0)
        if not records or any(len(row) != len(header) for row in records):
            raise ValueError("Paste complete test.csv rows in file order. The header is optional.")
        frame = pd.DataFrame(records, columns=header)
        ids = [int(value) for value in frame.id]
        X = frame[features].astype(float)
        if not np.isfinite(X).all().all():
            raise ValueError("All measurements must be finite numbers.")
    except (ValueError, csv.Error) as error:
        raise HTTPException(422, detail=str(error)) from error
    probabilities = model.predict_proba(X)[:, 1]
    return [{"id": row_id, "probability_potable": float(score),
             "predicted_class": int(score >= threshold)}
            for row_id, score in zip(ids, probabilities)]
