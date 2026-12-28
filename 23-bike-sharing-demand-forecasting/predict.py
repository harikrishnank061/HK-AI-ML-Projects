import os, json, joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    d["hr_sin"] = np.sin(2 * np.pi * d["hr"] / 24.0)
    d["hr_cos"] = np.cos(2 * np.pi * d["hr"] / 24.0)
    d["mnth_sin"] = np.sin(2 * np.pi * d["mnth"] / 12.0)
    d["mnth_cos"] = np.cos(2 * np.pi * d["mnth"] / 12.0)
    d["wd_sin"] = np.sin(2 * np.pi * d["weekday"] / 7.0)
    d["wd_cos"] = np.cos(2 * np.pi * d["weekday"] / 7.0)
    d["is_rush_hour"] = ((d["workingday"] == 1) & (d["hr"].isin([7, 8, 9, 17, 18, 19]))).astype(float)
    d["temp_hum_comfort"] = d["temp"] * (1.0 - d["hum"])
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    return {"predicted_rentals": round(float(max(model.predict(X)[0], 0.0)), 1)}
