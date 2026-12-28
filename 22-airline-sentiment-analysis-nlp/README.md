[← Back to Main Portfolio README](../README.md)

# US Airline Tweet Sentiment Analysis (NLP + Hybrid Features)

![Domain](https://img.shields.io/badge/Domain-NLP_%2F_Customer_Experience-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Multiclass_Text_Classification_%283_classes%29-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LogisticReg_%28Unweighted%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-435.7_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

3-class **customer-experience NLP classifier** (`negative`, `neutral`, `positive`) on **US airline tweets** (`14,640` raw → deduplicated unique tweets), stripping `@mentions`/URLs to eliminate brand shortcuts and adding **10 social-media features** + **`RandomForest`, `ExtraTrees`, and `LightGBM`**!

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

Support teams triage thousands of live social-media complaints per hour. Bias-free sentiment detection routes urgent cancellations and angry flyers straight to escalation queues.

**Headline Test Result:** `Macro-F1 = 0.7580` using **`LogisticReg (Unweighted)`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | Twitter US Airline Sentiment Dataset (Tweets.csv) |
| **Local File(s)** | `data/Tweets.csv` (3341.2 KB) |
| **Raw Dimensions** | `14,640` rows × `15` columns |
| **Cleaned Dimensions** | `14,427` rows |
| **Target Column** | `airline_sentiment` — 0=negative, 1=neutral, 2=positive |

**Data Leakage & Quality Controls:** Removes exact duplicate tweets and strips `@airline` handles + URLs so models learn emotional language rather than memorizing which carrier has more complaints.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(Tweets.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(9 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 10 social-media features (`char_len`, `word_len`, `excl_cnt`, `quest_cnt`, `upper_ratio`, `elongated_cnt`, `hashtag_cnt`, `has_url`, `neg_lex_cnt`, `pos_lex_cnt`) + Word/Char TF-IDF inside `ColumnTransformer`, automated in `predict.py`!
- **Validation Strategy:** Stratified 80/20 split on unique tweets + 4-fold `StratifiedKFold` CV optimizing **`Macro-F1`**.

### Engineered Features
- `Word TF-IDF (1,2)`
- `Char-WB TF-IDF (3,5)`
- `char_len`
- `word_len`
- `excl_cnt`
- `quest_cnt`
- `upper_ratio`
- `elongated_cnt`
- `hashtag_cnt`
- `has_url`
- `neg_lex_cnt`
- `pos_lex_cnt`

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Macro_F1 | CV_Acc | Test_Acc | Test_Macro_F1 | Test_Weighted_F1 | Test_ROC_OvR |
| --- | --- | --- | --- | --- | --- | --- |
| LogisticReg (Unweighted) | 0.7471 | 0.8075 | 0.8139 | 0.7580 | 0.8104 | 0.9219 |
| LogisticRegression | 0.7435 | 0.7906 | 0.7945 | 0.7534 | 0.7996 | 0.9177 |
| Calibrated LinearSVC | 0.7429 | 0.8086 | 0.8198 | 0.7608 | 0.8140 | 0.9227 |
| LightGBM | 0.7409 | 0.7874 | 0.7921 | 0.7500 | 0.7979 | 0.9121 |
| SGD (Log Loss) | 0.7350 | 0.7967 | 0.8046 | 0.7430 | 0.8010 | 0.9176 |
| MultinomialNB | 0.7347 | 0.7963 | 0.7914 | 0.7292 | 0.7888 | 0.9022 |
| ComplementNB | 0.7276 | 0.7872 | 0.7914 | 0.7357 | 0.7909 | 0.9050 |
| **RandomForest** | 0.7010 | 0.7705 | 0.7744 | 0.7143 | 0.7751 | 0.8853 |
| ExtraTrees | 0.6966 | 0.7566 | 0.7585 | 0.7094 | 0.7651 | 0.8796 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Macro_F1=0.7010`, `CV_Acc=0.7705`, `Test_Acc=0.7744`, `Test_Macro_F1=0.7143`.

### Final Held-Out Test Metrics — `LogisticReg (Unweighted)`

- **Accuracy**: `0.8139`
- **Macro_F1**: `0.7580`
- **Weighted_F1**: `0.8104`
- **ROC_AUC_OvR**: `0.9219`

---

## Visualizations Generated in Notebook

Open [`22-airline-sentiment-analysis-nlp.ipynb`](./22-airline-sentiment-analysis-nlp.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- Stacked sentiment mix (%) across all 6 US airlines
- Top 10 customer complaint root causes
- Mean negative vs positive lexicon hits per sentiment class
- 4-fold CV Macro-F1 benchmark (**9 hybrid models incl. `RandomForest`, `ExtraTrees`, `LightGBM`**)
- Normalized 3×3 confusion matrix

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `text` | `string` | Free text (example: `Thank you for a smooth flight!`) |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 22-airline-sentiment-analysis-nlp
jupyter notebook 22-airline-sentiment-analysis-nlp.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 22-airline-sentiment-analysis-nlp.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "text": "My flight has been delayed 5 hours and nobody at customer service will help!"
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
  "predicted_sentiment": "negative",
  "probabilities": {
    "negative": 0.9981,
    "neutral": 0.0005,
    "positive": 0.0015
  }
}
```

---

## Key Insights & Takeaways

- `Customer Service Issue` and `Late Flight` dominate negative complaints; Southwest, Delta, and Virgin America lead positive share.
- Linear/SGD sparse models compete strongly with `LightGBM` and `RandomForest` on high-dimensional hybrid text matrices.

---

## Limitations & Future Work

- Sarcasm, irony, and airline-specific jargon remain challenging without fine-tuned transformer embeddings (e.g., RoBERTa).

---

## Project Structure

```text
22-airline-sentiment-analysis-nlp/
├── 22-airline-sentiment-analysis-nlp.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (Tweets.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (435.7 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
