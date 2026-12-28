import os, json, joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24.0)
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24.0)
    d["month_sin"] = np.sin(2 * np.pi * d["month"] / 12.0)
    d["month_cos"] = np.cos(2 * np.pi * d["month"] / 12.0)
    d["dew_spread"] = d["TEMP"] - d["DEWP"]
    d["log_wind"] = np.log1p(np.maximum(d["Iws"], 0.0))
    d["is_winter_heating"] = d["month"].isin([11, 12, 1, 2, 3]).astype(float)
    d["temp_x_pres"] = (d["TEMP"] * d["PRES"]) / 10000.0
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    pm = float(max(model.predict(X)[0], 0.0))
    return {"predicted_pm25": round(pm, 1)}
