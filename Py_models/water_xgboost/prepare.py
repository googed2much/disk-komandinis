"""Reproduce the shared hold-out from the team's two R exports."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SHARED = Path(__file__).resolve().parents[2] / "shared_data"


def prepare(prepared_csv, parameters_csv):
    data = pd.read_csv(prepared_csv)
    params = pd.read_csv(parameters_csv).set_index("feature")
    predictors = data.drop(columns="Potability")
    if not params.index.is_unique or set(params.index) != set(predictors.columns) or not params.sd.gt(0).all():
        raise ValueError("Check the predictor names and SDs in the R exports.")
    if not data.Potability.isin([0, 1]).all():
        raise ValueError("Potability must contain binary labels.")
    # Recover physical units before engineering features.
    measurements = predictors.mul(params.sd).add(params["mean"])[predictors.columns]
    if not np.isfinite(measurements).all().all():
        raise ValueError("Expected finite complete-case measurements in the prepared export.")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = measurements["Solids"] / measurements["Conductivity"]
    measurements["solids_per_conductivity"] = ratio.where(np.isfinite(ratio), 0)
    measurements.insert(0, "id", np.arange(1, len(data) + 1))
    measurements["target"] = data.Potability
    train, test = train_test_split(
        measurements, test_size=0.2, stratify=data.Potability, random_state=42
    )
    SHARED.mkdir(exist_ok=True)
    for name, split in [("trainval", train), ("test", test)]:
        split.sort_values("id").to_csv(SHARED / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared_csv", type=Path)
    parser.add_argument("parameters_csv", type=Path)
    args = parser.parse_args()
    prepare(args.prepared_csv, args.parameters_csv)
