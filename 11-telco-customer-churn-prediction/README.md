[← Back to Main Portfolio README](../README.md)

# Telco Customer Churn Prediction

![Domain](https://img.shields.io/badge/Domain-Telecom_%2F_Customer_Retention-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-GradientBoosting_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-40.0_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Customer-retention classifier predicting **telecom subscriber churn** (`7,043` accounts, `26.5%` churn rate) with `TotalCharges` coercion cleaning, **tenure cohort cliff analysis**, and a **Monthly Revenue-at-Risk Retention Curve**.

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

Acquiring a new telecom subscriber costs several times more than retaining an existing one. Ranking at-risk accounts by churn probability **weighted by monthly bill (`MRR`)** focuses retention budgets where revenue impact is highest.

**Headline Test Result:** `ROC-AUC = 0.8457 | F1 = 0.6378` using **`GradientBoosting (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | IBM Sample Data — Telco Customer Churn |
| **Local File(s)** | `data/Telco-Customer-Churn.csv` (947.7 KB) |
| **Raw Dimensions** | `7,043` rows × `21` columns |
| **Cleaned Dimensions** | `7,043` rows |
| **Target Column** | `Churn_Flag` — 0 = Retained, 1 = Churned (26.5% churn rate) |

**Data Leakage & Quality Controls:** Drops `customerID` before training; handles 11 blank-string `TotalCharges` rows (`tenure=0` brand-new signups) via numeric coercion + pipeline median imputation.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(Telco-Customer-Churn.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 19 cleaned service, billing, contract, and demographic features with `StandardScaler` + `OneHotEncoder`, benchmarked across 10 classifiers including `class_weight` and `scale_pos_weight`.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV (`ROC-AUC`, `PR-AUC`, `F1`) + `GridSearchCV` + F1 threshold optimization.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_PR_AUC | Test_Acc | Test_F1 | Test_Recall | Test_ROC_AUC | Test_PR_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.8493 | 0.6704 | 0.7459 | 0.6239 | 0.7941 | 0.8461 | 0.6602 |
| GradientBoosting | 0.8493 | 0.6705 | 0.8055 | 0.5836 | 0.5134 | 0.8455 | 0.6646 |
| LightGBM | 0.8482 | 0.6641 | 0.7559 | 0.6333 | 0.7941 | 0.8435 | 0.6565 |
| **RandomForest** | 0.8470 | 0.6609 | 0.7622 | 0.6323 | 0.7701 | 0.8426 | 0.6522 |
| LogisticRegression | 0.8458 | 0.6599 | 0.7374 | 0.6130 | 0.7834 | 0.8416 | 0.6338 |
| ExtraTrees | 0.8362 | 0.6419 | 0.7551 | 0.6128 | 0.7299 | 0.8281 | 0.6196 |
| DecisionTree | 0.8294 | 0.6146 | 0.7559 | 0.6228 | 0.7594 | 0.8324 | 0.6184 |
| SVC (RBF) | 0.8267 | 0.6068 | 0.7452 | 0.6169 | 0.7727 | 0.8213 | 0.5858 |
| GaussianNB | 0.8199 | 0.6086 | 0.6955 | 0.5941 | 0.8396 | 0.8075 | 0.5871 |
| KNN | 0.8066 | 0.5746 | 0.7693 | 0.5480 | 0.5267 | 0.8027 | 0.5846 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.8470`, `CV_PR_AUC=0.6609`, `Test_Acc=0.7622`, `Test_F1=0.6323`.

### Final Held-Out Test Metrics — `GradientBoosting (Tuned)`

- **Accuracy**: `0.7864`
- **Precision**: `0.5799`
- **Recall**: `0.7086`
- **F1**: `0.6378`
- **ROC_AUC**: `0.8457`
- **PR_AUC**: `0.6630`
- **Top25Pct_MRR_Capture**: `0.6216`
- **CV_ROC_AUC**: `0.8493`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `tenure` | `0.059` |
| `Contract` | `0.0533` |
| `InternetService` | `0.013` |
| `OnlineSecurity` | `0.0054` |
| `TotalCharges` | `0.0053` |
| `MonthlyCharges` | `0.0044` |
| `TechSupport` | `0.0042` |
| `PaymentMethod` | `0.0035` |
| `PaperlessBilling` | `0.0031` |
| `MultipleLines` | `0.0022` |

---

## Visualizations Generated in Notebook

Open [`11-telco-customer-churn-prediction.ipynb`](./11-telco-customer-churn-prediction.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- Churn rate by `Contract` type
- **Tenure Cohort Churn Curve** (sharp first-12-months cliff!)
- Churn rate by `PaymentMethod`
- `Contract × InternetService` churn heatmap
- `MonthlyCharges` density & `TechSupport × OnlineSecurity` heatmap
- 5-fold CV ROC-AUC benchmark, **Revenue-at-Risk Retention Curve**, confusion matrix, ROC curve & top-12 permutation drivers

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `gender` | `category` | `Female`, `Male` |
| 2 | `SeniorCitizen` | `category` | `0`, `1` |
| 3 | `Partner` | `category` | `No`, `Yes` |
| 4 | `Dependents` | `category` | `No`, `Yes` |
| 5 | `tenure` | `float` | min `0.0` · median `29.0` · max `72.0` |
| 6 | `PhoneService` | `category` | `No`, `Yes` |
| 7 | `MultipleLines` | `category` | `No`, `No phone service`, `Yes` |
| 8 | `InternetService` | `category` | `DSL`, `Fiber optic`, `No` |
| 9 | `OnlineSecurity` | `category` | `No`, `No internet service`, `Yes` |
| 10 | `OnlineBackup` | `category` | `No`, `No internet service`, `Yes` |
| 11 | `DeviceProtection` | `category` | `No`, `No internet service`, `Yes` |
| 12 | `TechSupport` | `category` | `No`, `No internet service`, `Yes` |
| 13 | `StreamingTV` | `category` | `No`, `No internet service`, `Yes` |
| 14 | `StreamingMovies` | `category` | `No`, `No internet service`, `Yes` |
| 15 | `Contract` | `category` | `Month-to-month`, `One year`, `Two year` |
| 16 | `PaperlessBilling` | `category` | `No`, `Yes` |
| 17 | `PaymentMethod` | `category` | `Bank transfer (automatic)`, `Credit card (automatic)`, `Electronic check`, `Mailed check` |
| 18 | `MonthlyCharges` | `float` | min `18.25` · median `70.35` · max `118.75` |
| 19 | `TotalCharges` | `float` | min `18.8` · median `1397.475` · max `8684.8` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 11-telco-customer-churn-prediction
jupyter notebook 11-telco-customer-churn-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 11-telco-customer-churn-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "gender": "Male",
  "SeniorCitizen": "0",
  "Partner": "Yes",
  "Dependents": "Yes",
  "tenure": 72,
  "PhoneService": "Yes",
  "MultipleLines": "Yes",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "Yes",
  "OnlineBackup": "Yes",
  "DeviceProtection": "Yes",
  "TechSupport": "Yes",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Two year",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Credit card (automatic)",
  "MonthlyCharges": 114.05,
  "TotalCharges": 8468.2
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_churn": 0.0341,
  "predicted_class": 0,
  "threshold": 0.37,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- Contacting the top **25% riskiest subscribers covers ~62.2% of total monthly churned revenue (`MRR`)**.
- Month-to-month fiber-optic accounts lacking TechSupport or OnlineSecurity drive the highest churn risk.

---

## Limitations & Future Work

- Static snapshot dataset — does not include call-center complaint transcripts, network outage logs, or dynamic time-varying usage trends.

---

## Project Structure

```text
11-telco-customer-churn-prediction/
├── 11-telco-customer-churn-prediction.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (Telco-Customer-Churn.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (40.0 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
