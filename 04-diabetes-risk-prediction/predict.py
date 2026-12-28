import os, json, joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    d["insulin_missing"] = (d["Insulin"] == 0).astype(float)
    d["skin_missing"] = (d["SkinThickness"] == 0).astype(float)
    for c in _ZERO_COLS:
        d[c] = d[c].replace(0, np.nan)
    d["glucose_bmi_product"] = (d["Glucose"] * d["BMI"]) / 1000.0
    d["age_glucose_index"] = (d["Age"] * d["Glucose"]) / 1000.0
    d["insulin_to_glucose"] = d["Insulin"] / (d["Glucose"] + 1.0)
    d["bmi_bp_ratio"] = d["BMI"] / (d["BloodPressure"] + 1.0)
    d["pregnancies_per_age"] = d["Pregnancies"] / np.maximum(d["Age"] - 14.0, 1.0)
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    prob = float(model.predict_proba(X)[0, 1])
    thr = float(meta.get("optimal_threshold", 0.5))
    return {"probability_diabetes": round(prob, 4), "predicted_class": int(prob >= thr), "label": "Diabetes Positive" if prob >= thr else "No Diabetes", "threshold": thr}
