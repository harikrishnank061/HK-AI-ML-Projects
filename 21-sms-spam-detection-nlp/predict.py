import os, re, json, joblib
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPAM_KW = r"\b(free|win|winner|won|prize|claim|urgent|cash|txt|call|reply|award|bonus|offer|voucher|guaranteed|congrats|congratulations|selected|mobile|nokia|ringtone|unsubscribe|stop)\b"

def _extract(texts):
    s = pd.Series(list(texts)).fillna("").astype(str)
    cl = s.str.len().clip(lower=1)
    dc = s.str.count(r"\d")
    uc = s.str.count(r"[A-Z]")
    return pd.DataFrame({
        "text": s,
        "char_len": s.str.len().astype(float),
        "word_len": s.str.split().str.len().astype(float),
        "digit_cnt": dc.astype(float),
        "digit_ratio": (dc / cl).astype(float),
        "upper_cnt": uc.astype(float),
        "upper_ratio": (uc / cl).astype(float),
        "excl_cnt": s.str.count("!").astype(float),
        "quest_cnt": s.str.count(r"\?").astype(float),
        "has_url": s.str.contains(r"http|www\.|bit\.ly|\.co\.uk|\.com", case=False, regex=True).astype(float),
        "has_currency": s.str.contains(r"[£$€]|\bpound|\bcash|\bGBP", case=False, regex=True).astype(float),
        "has_phone": s.str.contains(r"\b\d{5,}\b", regex=True).astype(float),
        "spam_kw_cnt": s.str.count(_SPAM_KW, flags=re.I).astype(float),
    })

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    X = _extract([payload["text"]])
    p = float(model.predict_proba(X)[0, 1])
    return {"probability_spam": round(p, 4), "label": "Spam" if p >= 0.5 else "Ham"}
