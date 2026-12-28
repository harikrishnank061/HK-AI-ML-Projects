[← Back to Main Portfolio README](../README.md)

# Bank Marketing Subscription Prediction

![Domain](https://img.shields.io/badge/Domain-Finance_%2F_Marketing-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Imbalanced_Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LightGBM_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-308.6_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Pre-call CRM lead-scoring classifier trained on **41,176 deduplicated banking calls** (`bank-additional-full.csv`), explicitly eliminating the famous **`duration` post-call leakage trap** and quantifying ROI via **Cumulative Gains & Lift**.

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

Calling every customer wastes agent capacity when only `11.3%` subscribe. A pre-call model prioritizes the top deciles so sales teams convert far more deposits with fewer calls.

**Headline Test Result:** `PR-AUC = 0.4924 | ROC-AUC = 0.8138` using **`LightGBM (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Bank Marketing (bank-additional-full.csv) |
| **Local File(s)** | `data/bank-additional-full.csv` (5698.2 KB) |
| **Raw Dimensions** | `41,188` rows × `21` columns |
| **Cleaned Dimensions** | `41,176` rows |
| **Target Column** | `target` — 0 = Declined, 1 = Subscribed Term Deposit (11.3% positive, duration leakage removed) |

**Data Leakage & Quality Controls:** **Explicitly drops `duration`** (call length in seconds), which is unknowable before dialing and causes severe artificial inflation if left in. Exact duplicates are also removed prior to splitting.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(bank-additional-full.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(8 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** Combines client demographics, prior campaign touchpoints, and 5 macroeconomic regime indicators (`euribor3m`, `nr.employed`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`) in a leak-free `ColumnTransformer`.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV optimizing **`PR-AUC`** (`average_precision`) + `RandomizedSearchCV`.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_PR_AUC | Test_ROC_AUC | Test_PR_AUC | Test_F1 | Test_Recall |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.7994 | 0.4692 | 0.8135 | 0.4923 | 0.4965 | 0.6509 |
| **RandomForest** | 0.7996 | 0.4681 | 0.8130 | 0.4867 | 0.5008 | 0.6358 |
| XGBoost | 0.8007 | 0.4664 | 0.8132 | 0.4840 | 0.4871 | 0.6616 |
| GradientBoosting | 0.7978 | 0.4648 | 0.8101 | 0.4782 | 0.3591 | 0.2500 |
| HistGradientBoost | 0.7987 | 0.4632 | 0.8154 | 0.4871 | 0.4807 | 0.6573 |
| LogisticRegression | 0.7906 | 0.4464 | 0.8002 | 0.4465 | 0.4618 | 0.6455 |
| DecisionTree | 0.7821 | 0.4179 | 0.7983 | 0.4517 | 0.4846 | 0.6272 |
| GaussianNB | 0.7664 | 0.3492 | 0.7761 | 0.3595 | 0.4229 | 0.6239 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.7996`, `CV_PR_AUC=0.4681`, `Test_ROC_AUC=0.8130`, `Test_PR_AUC=0.4867`.

### Final Held-Out Test Metrics — `LightGBM (Tuned)`

- **ROC_AUC**: `0.8138`
- **PR_AUC**: `0.4924`
- **F1**: `0.5321`
- **Precision**: `0.4821`
- **Recall**: `0.5938`
- **Top20Pct_Gain**: `0.6681`
- **CV_PR_AUC**: `0.4720`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `nr.employed` | `0.1219` |
| `euribor3m` | `0.0654` |
| `pdays` | `0.0313` |
| `contact` | `0.0294` |
| `day_of_week` | `0.0141` |
| `cons.conf.idx` | `0.0131` |
| `campaign` | `0.0125` |
| `poutcome` | `0.0109` |
| `month` | `0.0108` |
| `cons.price.idx` | `0.0086` |

---

## Visualizations Generated in Notebook

Open [`07-bank-marketing-subscription.ipynb`](./07-bank-marketing-subscription.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- Dual-axis monthly call volume vs conversion-rate seasonality chart
- Subscription rate by job segment & prior campaign outcome (`poutcome`)
- Conversion % vs **Euribor 3-month interest rate** deciles
- Age density & numeric/macro correlation heatmap
- 5-fold CV **PR-AUC** benchmark across 8 classifiers
- **Cumulative Gains Curve (Top 20% dialing lift!)**, PR curve, confusion matrix & permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `age` | `float` | min `17.0` · median `38.0` · max `98.0` |
| 2 | `job` | `category` | `admin.`, `blue-collar`, `entrepreneur`, `housemaid`, `management`, `retired`, `self-employed`, `services`, `student`, `technician` (+2 more) |
| 3 | `marital` | `category` | `divorced`, `married`, `single`, `unknown` |
| 4 | `education` | `category` | `basic.4y`, `basic.6y`, `basic.9y`, `high.school`, `illiterate`, `professional.course`, `university.degree`, `unknown` |
| 5 | `default` | `category` | `no`, `unknown`, `yes` |
| 6 | `housing` | `category` | `no`, `unknown`, `yes` |
| 7 | `loan` | `category` | `no`, `unknown`, `yes` |
| 8 | `contact` | `category` | `cellular`, `telephone` |
| 9 | `month` | `category` | `apr`, `aug`, `dec`, `jul`, `jun`, `mar`, `may`, `nov`, `oct`, `sep` |
| 10 | `day_of_week` | `category` | `fri`, `mon`, `thu`, `tue`, `wed` |
| 11 | `campaign` | `float` | min `1.0` · median `2.0` · max `56.0` |
| 12 | `pdays` | `float` | min `0.0` · median `999.0` · max `999.0` |
| 13 | `previous` | `float` | min `0.0` · median `0.0` · max `7.0` |
| 14 | `poutcome` | `category` | `failure`, `nonexistent`, `success` |
| 15 | `emp.var.rate` | `float` | min `-3.4` · median `1.1` · max `1.4` |
| 16 | `cons.price.idx` | `float` | min `92.201` · median `93.749` · max `94.767` |
| 17 | `cons.conf.idx` | `float` | min `-50.8` · median `-41.8` · max `-26.9` |
| 18 | `euribor3m` | `float` | min `0.634` · median `4.857` · max `5.045` |
| 19 | `nr.employed` | `float` | min `4963.6` · median `5191.0` · max `5228.1` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 07-bank-marketing-subscription
jupyter notebook 07-bank-marketing-subscription.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 07-bank-marketing-subscription.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "age": 35,
  "job": "services",
  "marital": "married",
  "education": "high.school",
  "default": "unknown",
  "housing": "no",
  "loan": "no",
  "contact": "telephone",
  "month": "jun",
  "day_of_week": "wed",
  "campaign": 14,
  "pdays": 999,
  "previous": 0,
  "poutcome": "nonexistent",
  "emp.var.rate": 1.4,
  "cons.price.idx": 94.465,
  "cons.conf.idx": -41.8,
  "euribor3m": 4.864,
  "nr.employed": 5228.1
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_subscribe": 0.1412,
  "predicted_class": 0,
  "threshold": 0.66,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- Contacting just the **top 20% scored leads captures ~66.8% of all subscriptions (~3.3× lift)** over random dialing!
- Macroeconomic interest-rate regime (`nr.employed`, `euribor3m`) and prior campaign success heavily outweigh static demographics.

---

## Limitations & Future Work

- Dataset spans Portuguese bank campaigns from 2008–2010 (eurozone crisis rate shifts); models require periodic retraining on current interest-rate cycles.

---

## Project Structure

```text
07-bank-marketing-subscription/
├── 07-bank-marketing-subscription.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (bank-additional-full.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (308.6 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
