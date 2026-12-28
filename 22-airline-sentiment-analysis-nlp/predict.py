import os, re, json, joblib
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_NEG = r"\b(delay|delayed|delays|cancel|cancelled|canceled|late|worst|terrible|horrible|rude|lost|baggage|luggage|stuck|wait|waiting|hours|hold|sucks|awful|broken|fail|failed|pathetic|never|refund|missed|stranded|unacceptable|poor)\b"
_POS = r"\b(thank|thanks|great|awesome|amazing|love|friendly|helpful|smooth|excellent|best|wonderful|appreciate|fantastic|quick|on time|nice|happy|good|cool|kudos|shoutout)\b"
_CLASSES = ["negative", "neutral", "positive"]

def _extract(texts):
    raw = pd.Series(list(texts)).fillna("").astype(str)
    clean = raw.str.replace(r"http\S+|www\.\S+", " ", regex=True).str.replace(r"@\w+", " ", regex=True).str.replace(r"\s+", " ", regex=True).str.strip()
    cl = clean.str.len().clip(lower=1)
    return pd.DataFrame({
        "clean_text": clean,
        "char_len": clean.str.len().astype(float),
        "word_len": clean.str.split().str.len().astype(float),
        "excl_cnt": raw.str.count("!").astype(float),
        "quest_cnt": raw.str.count(r"\?").astype(float),
        "upper_ratio": (clean.str.count(r"[A-Z]") / cl).astype(float),
        "elongated_cnt": clean.str.count(r"([a-zA-Z])\1{2,}").astype(float),
        "hashtag_cnt": raw.str.count(r"#\w+").astype(float),
        "has_url": raw.str.contains(r"http|www\.", case=False, regex=True).astype(float),
        "neg_lex_cnt": clean.str.count(_NEG, flags=re.I).astype(float),
        "pos_lex_cnt": clean.str.count(_POS, flags=re.I).astype(float),
    })

def predict_raw(payload: dict) -> dict:
    model = joblib.load(os.path.join(_HERE, "models", "best_model.joblib"))
    probs = model.predict_proba(_extract([payload["text"]]))[0]
    idx = int(probs.argmax())
    return {"predicted_sentiment": _CLASSES[idx], "probabilities": {_CLASSES[i]: round(float(probs[i]), 4) for i in range(3)}}
