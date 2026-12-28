import os, json, joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    d["power_W"] = d["Torque [Nm]"] * d["Rotational speed [rpm]"] * (2.0 * np.pi / 60.0)
    d["temp_delta_K"] = d["Process temperature [K]"] - d["Air temperature [K]"]
    d["overstrain"] = d["Torque [Nm]"] * d["Tool wear [min]"]
    d["torque_rpm_ratio"] = d["Torque [Nm]"] / (d["Rotational speed [rpm]"] + 1.0)
    d["power_x_wear"] = d["power_W"] * d["Tool wear [min]"] / 1000.0
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    p = float(model.predict_proba(X)[0, 1])
    thr = float(meta.get("optimal_threshold", 0.5))
    return {"probability_failure": round(p, 4), "predicted_class": int(p >= thr), "label": "Failure Alert" if p >= thr else "Healthy", "threshold": thr}
