import os, json, joblib
import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))

def _engineer(raw: dict) -> pd.DataFrame:
    d = pd.DataFrame([raw])
    d["total_binder"] = d["cement"] + d["blast_furnace_slag"] + d["fly_ash"]
    d["water_to_cement"] = d["water"] / (d["cement"] + 1.0)
    d["water_to_binder"] = d["water"] / (d["total_binder"] + 1.0)
    d["total_aggregate"] = d["coarse_aggregate"] + d["fine_aggregate"]
    d["coarse_to_fine"] = d["coarse_aggregate"] / (d["fine_aggregate"] + 1.0)
    d["superplast_to_binder"] = d["superplasticizer"] / (d["total_binder"] + 1.0)
    d["log_age_days"] = np.log1p(np.maximum(d["age_days"], 0.0))
    return d

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    meta = json.load(open(os.path.join(_HERE, "models", "model_metadata.json"), encoding="utf-8"))
    X = _engineer(payload)[meta["model_columns"]]
    return {"predicted_strength_mpa": round(float(model.predict(X)[0]), 2)}
