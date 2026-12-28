import os, json, joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    d["ip_cv"] = d["ip_std"] / (np.abs(d["ip_mean"]) + 1.0)
    d["dm_cv"] = d["dm_std"] / (np.abs(d["dm_mean"]) + 1.0)
    d["ip_dm_mean_ratio"] = d["ip_mean"] / (np.abs(d["dm_mean"]) + 1.0)
    d["ip_skew_kurt_diff"] = d["ip_skewness"] - d["ip_kurtosis"]
    d["dm_skew_kurt_diff"] = d["dm_skewness"] - d["dm_kurtosis"]
    d["ip_kurt_x_std"] = d["ip_kurtosis"] * d["ip_std"]
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    p = float(model.predict_proba(X)[0, 1])
    thr = float(meta.get("optimal_threshold", 0.5))
    return {"probability_pulsar": round(p, 4), "label": "Pulsar Star" if p >= thr else "RFI / Noise", "threshold": thr}
