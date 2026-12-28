[← Back to Main Portfolio README](../README.md)

# SMS Spam Detection (NLP + Linguistic Features)

![Domain](https://img.shields.io/badge/Domain-NLP_%2F_Messaging_Security-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary_Text_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-BernoulliNB-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-268.4_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Hybrid **SMS Spam Filter** fusing **Word TF-IDF `(1,2)` + Char-WB TF-IDF `(3,5)`** with **12 engineered linguistic & regex fraud features** (inspired by multi-feature lexical detection!) across **10 classifiers including `RandomForest`, `ExtraTrees`, `XGBoost`, and `LightGBM`**!

---

## Table of Contents
1. [Problem Statement & Motivation](#problem-statement--motivation)
2. [Dataset & Data Quality Audit](#dataset--data-quality-audit)
3. [Methodology, Feature Engineering & Pipeline](#methodology-feature-engineering--pipeline)
4. [Model Benchmark & Evaluation](#model-benchmark--evaluation)
5. [Visualizations Generated in Notebook](#visualizations-generated-in-notebook)
6. [Input Feature Schema (Frontend / API Contract)](#input-feature-schema-frontend--api-contract)
7. [How to Run Locally](#how-to-run-locally)
8. [Deploying / Loading the Exported Model](#deploying--loading-the-exported-model)
9. [Key Insights & Takeaways](#key-insights--takeaways)
10. [Limitations & Future Work](#limitations--future-work)
11. [Project Structure](#project-structure)

---

## Problem Statement & Motivation

Modern SMS phishing/spam uses obfuscation (`fr33`, shortlinks, currency lures, shortcodes). Combining sparse n-grams with structural fraud cues catches far more variants cleanly.

**Headline Test Result:** `ROC-AUC = 0.9966 | F1 = 0.9569` using **`BernoulliNB`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — SMS Spam Collection |
| **Local File(s)** | `data/SMSSpamCollection` (466.7 KB) |
| **Raw Dimensions** | `5,574` rows × `2` columns |
| **Cleaned Dimensions** | `5,171` rows |
| **Target Column** | `is_spam` — 0 = Ham (Legitimate SMS), 1 = Spam |

**Data Leakage & Quality Controls:** Exact duplicate SMS broadcasts are deduplicated before splitting so repeated spam templates cannot leak across train and test.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(SMSSpamCollection)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 12 regex/structural features (`char_len`, `word_len`, `digit_cnt`, `digit_ratio`, `upper_cnt`, `upper_ratio`, `excl_cnt`, `quest_cnt`, `has_url`, `has_currency`, `has_phone`, `spam_kw_cnt`) + dual Word/Char TF-IDF inside `ColumnTransformer`, automated in `predict.py`!
- **Validation Strategy:** Stratified 80/20 split on unique SMS + 5-fold `StratifiedKFold` CV (`F1`, `PR-AUC`, `ROC-AUC`) + manual false-positive/negative inspection.

### Engineered Features
- `Word TF-IDF (1,2)`
- `Char-WB TF-IDF (3,5)`
- `char_len`
- `word_len`
- `digit_cnt`
- `digit_ratio`
- `upper_cnt`
- `upper_ratio`
- `excl_cnt`
- `quest_cnt`
- `has_url`
- `has_currency`
- `has_phone`
- `spam_kw_cnt`

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_F1 | CV_PR_AUC | Test_Acc | Test_Prec | Test_Recall | Test_F1 | Test_PR_AUC | Test_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BernoulliNB | 0.9661 | 0.9858 | 0.9894 | 0.9839 | 0.9313 | 0.9569 | 0.9767 | 0.9966 |
| LightGBM | 0.9540 | 0.9829 | 0.9913 | 1.0000 | 0.9313 | 0.9644 | 0.9912 | 0.9977 |
| ExtraTrees | 0.9454 | 0.9829 | 0.9903 | 1.0000 | 0.9237 | 0.9603 | 0.9899 | 0.9978 |
| Calibrated LinearSVC | 0.9558 | 0.9828 | 0.9894 | 0.9918 | 0.9237 | 0.9565 | 0.9851 | 0.9958 |
| **RandomForest** | 0.9417 | 0.9826 | 0.9836 | 1.0000 | 0.8702 | 0.9306 | 0.9886 | 0.9974 |
| MultinomialNB | 0.9601 | 0.9810 | 0.9865 | 0.9398 | 0.9542 | 0.9470 | 0.9822 | 0.9948 |
| ComplementNB | 0.9437 | 0.9802 | 0.9787 | 0.8865 | 0.9542 | 0.9191 | 0.9816 | 0.9942 |
| XGBoost | 0.9513 | 0.9798 | 0.9913 | 0.9919 | 0.9389 | 0.9647 | 0.9886 | 0.9954 |
| LogisticRegression | 0.9455 | 0.9794 | 0.9903 | 0.9764 | 0.9466 | 0.9612 | 0.9837 | 0.9951 |
| SGD (Log Loss) | 0.9440 | 0.9768 | 0.9903 | 0.9764 | 0.9466 | 0.9612 | 0.9824 | 0.9944 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_F1=0.9417`, `CV_PR_AUC=0.9826`, `Test_Acc=0.9836`, `Test_Prec=1.0000`.

### Final Held-Out Test Metrics — `BernoulliNB`

- **Accuracy**: `0.9894`
- **Precision**: `0.9839`
- **Recall**: `0.9313`
- **F1**: `0.9569`
- **PR_AUC**: `0.9767`
- **ROC_AUC**: `0.9966`

---

## Visualizations Generated in Notebook

Open [`21-sms-spam-detection-nlp.ipynb`](./21-sms-spam-detection-nlp.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- Message character-length KDE & digit-ratio boxplots
- Spam precision bars of `has_url`, `has_currency`, `has_phone`
- Spam-keyword hit histogram
- 5-fold CV PR-AUC benchmark (**10 models incl. `RandomForest`, `ExtraTrees`, `XGBoost`, `LightGBM`**)
- Confusion matrix, top-12 spam word n-grams & PR curve

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `text` | `string` | Free text (example: `Hey, are we meeting at 5pm today?`) |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 21-sms-spam-detection-nlp
jupyter notebook 21-sms-spam-detection-nlp.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 21-sms-spam-detection-nlp.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "text": "URGENT! You have won a FREE \u00a31000 cash prize! Call 09061701461 now to claim!"
}
result = predict_raw(payload)
print(result)
```

```python
# Option B: Load the standalone sklearn Pipeline directly
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
# Pass engineered DataFrame matching metadata["model_columns"]
```

### Verified Sample Prediction Output

```json
{
  "probability_spam": 1.0,
  "label": "Spam"
}
```

---

## Key Insights & Takeaways

- Hybrid structural cues (`has_phone`, `has_currency`, `digit_ratio`) paired with word+char TF-IDF push precision and PR-AUC near ceiling.
- Inspecting raw errors reveals subtle ham messages mentioning phones/money and ultra-short promotional spam.

---

## Limitations & Future Work

- 2011 UK/Singapore English SMS corpus; modern smishing evolves with regional slang, QR redirects, and multilingual texts.

---

## Project Structure

```text
21-sms-spam-detection-nlp/
├── 21-sms-spam-detection-nlp.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (SMSSpamCollection)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (268.4 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
