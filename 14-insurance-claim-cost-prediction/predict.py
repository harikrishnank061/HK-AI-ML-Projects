import os, json, joblib
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    d["is_smoker"] = (d["smoker"] == "yes").astype(float)
    d["is_obese"] = (d["bmi"] >= 30.0).astype(float)
    d["smoker_x_obese"] = d["is_smoker"] * d["is_obese"]
    d["smoker_x_bmi"] = d["is_smoker"] * d["bmi"]
    d["age_x_bmi"] = d["age"] * d["bmi"] / 100.0
    d["has_children"] = (d["children"] > 0).astype(float)
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    pred = float(max(model.predict(X)[0], 0.0))
    return {"predicted_charges_usd": round(pred, 2)}
