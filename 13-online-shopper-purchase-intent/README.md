[← Back to Main Portfolio README](../README.md)

# Online Shopper Purchase Intent Prediction

![Domain](https://img.shields.io/badge/Domain-E--Commerce_%2F_Web_Analytics-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Imbalanced_Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LightGBM_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-78.0_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

E-commerce conversion predictor trained on **UCI Online Shoppers clickstream sessions** (`12,330` raw → deduplicated unique sessions, `15.5%` purchase conversion), highlighting seasonality, **`PageValues`**, and probability calibration.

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

Scoring real-time browsing intent lets stores trigger targeted checkout nudges or live chat exclusively for high-potential sessions rather than spamming all visitors.

**Headline Test Result:** `PR-AUC = 0.7598 | ROC-AUC = 0.9384` using **`LightGBM (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Online Shoppers Purchasing Intention |
| **Local File(s)** | `data/online_shoppers_intention.csv` (1046.9 KB) |
| **Raw Dimensions** | `12,330` rows × `18` columns |
| **Cleaned Dimensions** | `12,205` rows |
| **Target Column** | `Revenue` — 0 = No Purchase, 1 = Purchase Completed (15.5% conversion) |

**Data Leakage & Quality Controls:** Removes exact duplicate sessions before splitting; treats integer-coded `OperatingSystems`, `Browser`, `Region`, and `TrafficType` cleanly as categorical variables.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(online_shoppers_intention.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(9 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 17 clickstream duration, bounce/exit, page-value, temporal, and technical session attributes benchmarked across 9 classifiers on **`PR-AUC`** and **Brier calibration score**.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV (`PR-AUC`, `ROC-AUC`) + `RandomizedSearchCV`.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_PR_AUC | Test_ROC_AUC | Test_PR_AUC | Test_F1 | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.9303 | 0.7505 | 0.9377 | 0.7516 | 0.6707 | 0.1015 |
| GradientBoosting | 0.9305 | 0.7489 | 0.9369 | 0.7422 | 0.6601 | 0.0690 |
| LightGBM | 0.9286 | 0.7430 | 0.9340 | 0.7468 | 0.6625 | 0.0996 |
| **RandomForest** | 0.9211 | 0.7121 | 0.9248 | 0.7020 | 0.6743 | 0.0907 |
| DecisionTree | 0.9168 | 0.6974 | 0.9128 | 0.6817 | 0.6098 | 0.1141 |
| LogisticRegression | 0.8996 | 0.6465 | 0.9099 | 0.6625 | 0.6204 | 0.1222 |
| KNN | 0.8222 | 0.5734 | 0.8423 | 0.5870 | 0.4615 | 0.0936 |
| ExtraTrees | 0.8540 | 0.5485 | 0.8625 | 0.5418 | 0.5424 | 0.1474 |
| GaussianNB | 0.6974 | 0.2679 | 0.7502 | 0.2958 | 0.2978 | 0.7210 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.9211`, `CV_PR_AUC=0.7121`, `Test_ROC_AUC=0.9248`, `Test_PR_AUC=0.7020`.

### Final Held-Out Test Metrics — `LightGBM (Tuned)`

- **ROC_AUC**: `0.9384`
- **PR_AUC**: `0.7598`
- **F1**: `0.6971`
- **Precision**: `0.6953`
- **Recall**: `0.6990`
- **Brier_Score**: `0.0676`
- **CV_PR_AUC**: `0.7556`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `PageValues` | `0.5507` |
| `Month` | `0.0496` |
| `ExitRates` | `0.0268` |
| `BounceRates` | `0.0158` |
| `Administrative` | `0.0147` |
| `VisitorType` | `0.0135` |
| `ProductRelated_Duration` | `0.0105` |
| `ProductRelated` | `0.0077` |
| `Administrative_Duration` | `0.0053` |
| `TrafficType` | `0.0008` |

---

## Visualizations Generated in Notebook

Open [`13-online-shopper-purchase-intent.ipynb`](./13-online-shopper-purchase-intent.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- Dual-axis monthly sessions vs conversion rate (**November peak!**)
- Conversion rate by `VisitorType`
- `PageValues` vs `ExitRates` scatter (3,000-session sample)
- Zero vs positive `PageValues` conversion lift bar
- 5-fold CV PR-AUC benchmark, confusion matrix, PR curve, **calibration curve** & top-12 conversion drivers

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `Administrative` | `float` | min `0.0` · median `1.0` · max `27.0` |
| 2 | `Administrative_Duration` | `float` | min `0.0` · median `9.0` · max `3398.75` |
| 3 | `Informational` | `float` | min `0.0` · median `0.0` · max `24.0` |
| 4 | `Informational_Duration` | `float` | min `0.0` · median `0.0` · max `2549.375` |
| 5 | `ProductRelated` | `float` | min `0.0` · median `18.0` · max `705.0` |
| 6 | `ProductRelated_Duration` | `float` | min `0.0` · median `608.9428571` · max `63973.52223` |
| 7 | `BounceRates` | `float` | min `0.0` · median `0.002898551` · max `0.2` |
| 8 | `ExitRates` | `float` | min `0.0` · median `0.025` · max `0.2` |
| 9 | `PageValues` | `float` | min `0.0` · median `0.0` · max `361.7637419` |
| 10 | `SpecialDay` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 11 | `Month` | `category` | `Aug`, `Dec`, `Feb`, `Jul`, `June`, `Mar`, `May`, `Nov`, `Oct`, `Sep` |
| 12 | `OperatingSystems` | `category` | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` |
| 13 | `Browser` | `category` | `1`, `10`, `11`, `12`, `13`, `2`, `3`, `4`, `5`, `6` (+3 more) |
| 14 | `Region` | `category` | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9` |
| 15 | `TrafficType` | `category` | `1`, `10`, `11`, `12`, `13`, `14`, `15`, `16`, `17`, `18` (+10 more) |
| 16 | `VisitorType` | `category` | `New_Visitor`, `Other`, `Returning_Visitor` |
| 17 | `Weekend` | `category` | `False`, `True` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 13-online-shopper-purchase-intent
jupyter notebook 13-online-shopper-purchase-intent.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 13-online-shopper-purchase-intent.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "Administrative": 0,
  "Administrative_Duration": 0.0,
  "Informational": 0,
  "Informational_Duration": 0.0,
  "ProductRelated": 12,
  "ProductRelated_Duration": 482.5,
  "BounceRates": 0.02,
  "ExitRates": 0.04,
  "PageValues": 0.0,
  "SpecialDay": 0.0,
  "Month": "Nov",
  "OperatingSystems": "1",
  "Browser": "2",
  "Region": "1",
  "TrafficType": "10",
  "VisitorType": "Returning_Visitor",
  "Weekend": "False"
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_purchase": 0.0683,
  "predicted_class": 0,
  "threshold": 0.42,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- `LightGBM (Tuned)` achieves crisp calibration (`Brier=0.0676`) and strong `PR-AUC=0.7598`.
- `PageValues > 0` and November holiday traffic sharply separate buyers from casual browsers.

---

## Limitations & Future Work

- Session-level aggregates lack item-level cart prices, coupon codes, and sequential click order.

---

## Project Structure

```text
13-online-shopper-purchase-intent/
├── 13-online-shopper-purchase-intent.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (online_shoppers_intention.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (78.0 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
