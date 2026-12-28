import os, json, joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

def _hav(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    hh = np.maximum(d["households"], 1.0)
    tr = np.maximum(d["total_rooms"], 1.0)
    d["rooms_per_hh"] = d["total_rooms"] / hh
    d["bedrooms_ratio"] = d["total_bedrooms"] / tr
    d["pop_per_hh"] = d["population"] / hh
    d["income_per_person"] = d["median_income"] / np.maximum(d["pop_per_hh"], 0.5)
    d["dist_sf_km"] = _hav(d["latitude"], d["longitude"], 37.7749, -122.4194)
    d["dist_la_km"] = _hav(d["latitude"], d["longitude"], 34.0522, -118.2437)
    d["dist_sd_km"] = _hav(d["latitude"], d["longitude"], 32.7157, -117.1611)
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    val = float(np.clip(model.predict(X)[0], 0.0, 500001.0))
    return {"predicted_value_usd": round(val, 0)}
