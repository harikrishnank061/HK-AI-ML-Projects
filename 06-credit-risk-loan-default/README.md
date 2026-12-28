[← Back to Main Portfolio README](../README.md)

# Credit Risk & Loan Default Prediction

![Domain](https://img.shields.io/badge/Domain-Finance_%2F_Banking-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Cost--Sensitive_Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-SVC_%28RBF%29_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-27.1_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Cost-sensitive credit-scoring engine built on **UCI Statlog German Credit** (`1,000` applicants, `20` decoded financial attributes) optimizing the **official asymmetric banking loss matrix (`5×FN + 1×FP`)**.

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

Approving a defaulting borrower costs banks far more than declining a creditworthy applicant. Thresholding at naive `0.50` leaves substantial financial value on the table.

**Headline Test Result:** `ROC-AUC = 0.7946 (Cost 154→109)` using **`SVC (RBF) (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Statlog (German Credit Data) |
| **Local File(s)** | `data/german.data` (77.9 KB) |
| **Raw Dimensions** | `1,000` rows × `21` columns |
| **Cleaned Dimensions** | `1,000` rows |
| **Target Column** | `default_risk` — 0 = Good Credit, 1 = Bad / Default Risk (Cost: 5×FN + 1×FP) |

**Data Leakage & Quality Controls:** All categorical decoding (`A11` → `'<0 DM'`, etc.) is deterministic label mapping; scaling and one-hot encoding execute strictly inside `ColumnTransformer` CV folds.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(german.data)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** Full human-readable decoding of all 13 cryptic UCI alphanumeric categorical codes into clean frontend-friendly dropdown labels, paired with Bayes-aligned asymmetric cost-matrix evaluation across all 10 classifiers.
- **Validation Strategy:** Repeated Stratified `5×2` CV (`ROC-AUC`, `PR-AUC`) + `GridSearchCV` + threshold sweep minimizing `5×FN + 1×FP`.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_PR_AUC | Test_ROC_AUC | Test_PR_AUC | Cost_at_0.5 | Min_Cost_Tuned |
| --- | --- | --- | --- | --- | --- | --- |
| **RandomForest** | 0.7953 | 0.6404 | 0.8008 | 0.6461 | 146 | 95 |
| XGBoost | 0.7932 | 0.6225 | 0.7829 | 0.6067 | 123 | 104 |
| LightGBM | 0.7895 | 0.6096 | 0.7732 | 0.6121 | 146 | 103 |
| SVC (RBF) | 0.7863 | 0.6137 | 0.8113 | 0.6687 | 100 | 98 |
| LogisticRegression | 0.7803 | 0.6038 | 0.8095 | 0.6431 | 97 | 94 |
| ExtraTrees | 0.7783 | 0.6228 | 0.7929 | 0.6345 | 147 | 98 |
| GradientBoosting | 0.7767 | 0.5793 | 0.7882 | 0.6089 | 176 | 102 |
| KNN | 0.7628 | 0.6032 | 0.7532 | 0.5744 | 202 | 109 |
| DecisionTree | 0.7177 | 0.4725 | 0.6679 | 0.4159 | 157 | 121 |
| GaussianNB | 0.7168 | 0.4898 | 0.7411 | 0.5340 | 145 | 115 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.7953`, `CV_PR_AUC=0.6404`, `Test_ROC_AUC=0.8008`, `Test_PR_AUC=0.6461`.

### Final Held-Out Test Metrics — `SVC (RBF) (Tuned)`

- **ROC_AUC**: `0.7946`
- **PR_AUC**: `0.6649`
- **Recall_at_CostOpt**: `0.9000`
- **Precision_at_CostOpt**: `0.4060`
- **Business_Cost_Opt**: `109`
- **Business_Cost_Naive_0.5**: `154`
- **CV_ROC_AUC**: `0.7932`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `checking_status` | `0.0739` |
| `duration_months` | `0.0396` |
| `credit_amount` | `0.0385` |
| `purpose` | `0.0287` |
| `installment_rate` | `0.0171` |
| `credit_history` | `0.0127` |
| `savings_status` | `0.0091` |
| `personal_status` | `0.0069` |
| `age` | `0.0035` |
| `foreign_worker` | `0.0033` |

---

## Visualizations Generated in Notebook

Open [`06-credit-risk-loan-default.ipynb`](./06-credit-risk-loan-default.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- Default-rate bars by checking account status, credit history, savings balance & loan purpose
- Credit amount density & loan duration boxplots by risk status
- Repeated `5×2` CV ROC-AUC comparison across 10 classifiers
- **Official `5×FN + 1×FP` business cost curve** showing naive `0.50` vs optimal threshold savings
- Cost-optimal confusion matrix, ROC curve & top-12 permutation risk drivers

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `checking_status` | `category` | `0-200 DM`, `<0 DM`, `>=200 DM`, `no checking` |
| 2 | `duration_months` | `int` | min `4.0` · median `18.0` · max `72.0` |
| 3 | `credit_history` | `category` | `all paid bank`, `critical/other`, `delayed past`, `existing paid`, `no credits/paid` |
| 4 | `purpose` | `category` | `appliances`, `business`, `education`, `furniture`, `new car`, `other`, `radio/tv`, `repairs`, `retraining`, `used car` |
| 5 | `credit_amount` | `int` | min `250.0` · median `2319.5` · max `18424.0` |
| 6 | `savings_status` | `category` | `100-500 DM`, `500-1000 DM`, `<100 DM`, `>=1000 DM`, `unknown/none` |
| 7 | `employment` | `category` | `1-4 yrs`, `4-7 yrs`, `<1 yr`, `>=7 yrs`, `unemployed` |
| 8 | `installment_rate` | `int` | min `1.0` · median `3.0` · max `4.0` |
| 9 | `personal_status` | `category` | `female div/mar`, `male div/sep`, `male mar/wid`, `male single` |
| 10 | `other_parties` | `category` | `co-applicant`, `guarantor`, `none` |
| 11 | `residence_since` | `int` | min `1.0` · median `3.0` · max `4.0` |
| 12 | `property_magnitude` | `category` | `car/other`, `life ins/savings`, `no known prop`, `real estate` |
| 13 | `age` | `int` | min `19.0` · median `33.0` · max `75.0` |
| 14 | `other_payment_plans` | `category` | `bank`, `none`, `stores` |
| 15 | `housing` | `category` | `for free`, `own`, `rent` |
| 16 | `existing_credits` | `int` | min `1.0` · median `1.0` · max `4.0` |
| 17 | `job` | `category` | `mgmt/self-emp`, `skilled`, `unskilled non-res`, `unskilled res` |
| 18 | `num_dependents` | `int` | min `1.0` · median `1.0` · max `2.0` |
| 19 | `own_telephone` | `category` | `none`, `yes` |
| 20 | `foreign_worker` | `category` | `no`, `yes` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 06-credit-risk-loan-default
jupyter notebook 06-credit-risk-loan-default.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 06-credit-risk-loan-default.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "checking_status": "0-200 DM",
  "duration_months": 18,
  "credit_history": "existing paid",
  "purpose": "business",
  "credit_amount": 1913,
  "savings_status": ">=1000 DM",
  "employment": "<1 yr",
  "installment_rate": 3,
  "personal_status": "male mar/wid",
  "other_parties": "none",
  "residence_since": 3,
  "property_magnitude": "real estate",
  "age": 36,
  "other_payment_plans": "bank",
  "housing": "own",
  "existing_credits": 1,
  "job": "skilled",
  "num_dependents": 1,
  "own_telephone": "yes",
  "foreign_worker": "yes"
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_default": 0.1811,
  "decision": "High Risk / Review",
  "threshold": 0.17,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- Moving from naive `0.50` thresholding to the cost-optimal cutoff slashes total business cost dramatically (capturing **90% of defaults**).
- `checking_status`, `duration_months`, `credit_history`, and `savings_status` dominate creditworthiness signal.

---

## Limitations & Future Work

- 1994 German DM cohort (`n=1,000`); modern credit underwriting requires current bureau data, macro factors, and fairness/disparate-impact audits.

---

## Project Structure

```text
06-credit-risk-loan-default/
├── 06-credit-risk-loan-default.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (german.data)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (27.1 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
