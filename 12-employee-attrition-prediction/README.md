[← Back to Main Portfolio README](../README.md)

# Employee Attrition Prediction

![Domain](https://img.shields.io/badge/Domain-HR_%2F_People_Analytics-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Imbalanced_Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LogisticRegression_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-3.5_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

People-analytics turnover predictor built on **IBM HR Analytics** (`1,470` employees, `16.1%` attrition), pruning zero-variance constants, testing **`SMOTE` vs `class_weight`**, and surfacing burnout segments.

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

Unplanned employee attrition triggers recruiting, onboarding, and productivity loss. Early risk modeling helps HR leaders intervene on burnout hotspots before resignation letters arrive.

**Headline Test Result:** `PR-AUC = 0.5882 | ROC-AUC = 0.8124` using **`LogisticRegression (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | IBM HR Analytics Employee Attrition & Performance |
| **Local File(s)** | `data/emp_attrition.csv` (222.6 KB) |
| **Raw Dimensions** | `1,470` rows × `35` columns |
| **Cleaned Dimensions** | `1,470` rows |
| **Target Column** | `left_company` — 0 = Retained, 1 = Voluntary/Involuntary Attrition (16.1%) |

**Data Leakage & Quality Controls:** Drops zero-variance columns (`EmployeeCount`, `Over18`, `StandardHours`) and unique ID `EmployeeNumber` prior to modeling.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(emp_attrition.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(11 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 30 cleaned compensation, satisfaction, tenure, travel, and overtime attributes; compares L1/L2 regularized `LogisticRegression`, `SMOTE + LogReg`, `GaussianNB`, `KNN`, `SVC`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, and `LightGBM`.
- **Validation Strategy:** Repeated Stratified `5×2` CV (`ROC-AUC`, `PR-AUC`) + `GridSearchCV` + F1-optimal threshold tuning.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_PR_AUC | Test_ROC_AUC | Test_PR_AUC | Test_F1 | Test_Recall |
| --- | --- | --- | --- | --- | --- | --- |
| SMOTE + LogReg | 0.8335 | 0.6163 | 0.8049 | 0.5666 | 0.4921 | 0.6596 |
| LogisticRegression | 0.8316 | 0.6242 | 0.8104 | 0.5802 | 0.4662 | 0.6596 |
| LogisticReg (L1) | 0.8297 | 0.6245 | 0.8073 | 0.5882 | 0.5120 | 0.6809 |
| GradientBoosting | 0.8127 | 0.5829 | 0.8033 | 0.4703 | 0.2951 | 0.1915 |
| LightGBM | 0.8099 | 0.5752 | 0.7899 | 0.5260 | 0.5098 | 0.5532 |
| SVC (RBF) | 0.8091 | 0.5716 | 0.7973 | 0.5483 | 0.5347 | 0.5745 |
| XGBoost | 0.7926 | 0.5720 | 0.7686 | 0.4754 | 0.4571 | 0.5106 |
| **RandomForest** | 0.7893 | 0.5426 | 0.7921 | 0.4657 | 0.2857 | 0.2128 |
| ExtraTrees | 0.7822 | 0.5030 | 0.7892 | 0.5260 | 0.3947 | 0.3191 |
| GaussianNB | 0.7628 | 0.4152 | 0.7032 | 0.3193 | 0.3735 | 0.6596 |
| KNN | 0.7266 | 0.4531 | 0.6579 | 0.3227 | 0.1176 | 0.0638 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.7893`, `CV_PR_AUC=0.5426`, `Test_ROC_AUC=0.7921`, `Test_PR_AUC=0.4657`.

### Final Held-Out Test Metrics — `LogisticRegression (Tuned)`

- **ROC_AUC**: `0.8124`
- **PR_AUC**: `0.5882`
- **F1**: `0.5455`
- **Precision**: `0.4762`
- **Recall**: `0.6383`
- **CV_ROC_AUC**: `0.8319`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `OverTime` | `0.1064` |
| `YearsSinceLastPromotion` | `0.0267` |
| `NumCompaniesWorked` | `0.0257` |
| `MaritalStatus` | `0.0189` |
| `JobSatisfaction` | `0.0187` |
| `BusinessTravel` | `0.0177` |
| `JobInvolvement` | `0.0127` |
| `EnvironmentSatisfaction` | `0.0125` |
| `TrainingTimesLastYear` | `0.012` |
| `StockOptionLevel` | `0.0111` |

---

## Visualizations Generated in Notebook

Open [`12-employee-attrition-prediction.ipynb`](./12-employee-attrition-prediction.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- **`JobRole × OverTime` attrition heatmap**
- `MonthlyIncome` violin distribution by attrition
- Company tenure bucket survival cliff bar chart
- Marital status & business-travel attrition bars
- Repeated `5×2` CV ROC-AUC benchmark, confusion matrix, PR curve & top-12 permutation drivers

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `Age` | `int` | min `18.0` · median `36.0` · max `60.0` |
| 2 | `BusinessTravel` | `category` | `Non-Travel`, `Travel_Frequently`, `Travel_Rarely` |
| 3 | `DailyRate` | `int` | min `102.0` · median `802.0` · max `1499.0` |
| 4 | `Department` | `category` | `Human Resources`, `Research & Development`, `Sales` |
| 5 | `DistanceFromHome` | `int` | min `1.0` · median `7.0` · max `29.0` |
| 6 | `Education` | `int` | min `1.0` · median `3.0` · max `5.0` |
| 7 | `EducationField` | `category` | `Human Resources`, `Life Sciences`, `Marketing`, `Medical`, `Other`, `Technical Degree` |
| 8 | `EnvironmentSatisfaction` | `int` | min `1.0` · median `3.0` · max `4.0` |
| 9 | `Gender` | `category` | `Female`, `Male` |
| 10 | `HourlyRate` | `int` | min `30.0` · median `66.0` · max `100.0` |
| 11 | `JobInvolvement` | `int` | min `1.0` · median `3.0` · max `4.0` |
| 12 | `JobLevel` | `int` | min `1.0` · median `2.0` · max `5.0` |
| 13 | `JobRole` | `category` | `Healthcare Representative`, `Human Resources`, `Laboratory Technician`, `Manager`, `Manufacturing Director`, `Research Director`, `Research Scientist`, `Sales Executive`, `Sales Representative` |
| 14 | `JobSatisfaction` | `int` | min `1.0` · median `3.0` · max `4.0` |
| 15 | `MaritalStatus` | `category` | `Divorced`, `Married`, `Single` |
| 16 | `MonthlyIncome` | `int` | min `1009.0` · median `4919.0` · max `19999.0` |
| 17 | `MonthlyRate` | `int` | min `2094.0` · median `14235.5` · max `26999.0` |
| 18 | `NumCompaniesWorked` | `int` | min `0.0` · median `2.0` · max `9.0` |
| 19 | `OverTime` | `category` | `No`, `Yes` |
| 20 | `PercentSalaryHike` | `int` | min `11.0` · median `14.0` · max `25.0` |
| 21 | `PerformanceRating` | `int` | min `3.0` · median `3.0` · max `4.0` |
| 22 | `RelationshipSatisfaction` | `int` | min `1.0` · median `3.0` · max `4.0` |
| 23 | `StockOptionLevel` | `int` | min `0.0` · median `1.0` · max `3.0` |
| 24 | `TotalWorkingYears` | `int` | min `0.0` · median `10.0` · max `40.0` |
| 25 | `TrainingTimesLastYear` | `int` | min `0.0` · median `3.0` · max `6.0` |
| 26 | `WorkLifeBalance` | `int` | min `1.0` · median `3.0` · max `4.0` |
| 27 | `YearsAtCompany` | `int` | min `0.0` · median `5.0` · max `40.0` |
| 28 | `YearsInCurrentRole` | `int` | min `0.0` · median `3.0` · max `18.0` |
| 29 | `YearsSinceLastPromotion` | `int` | min `0.0` · median `1.0` · max `15.0` |
| 30 | `YearsWithCurrManager` | `int` | min `0.0` · median `3.0` · max `17.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 12-employee-attrition-prediction
jupyter notebook 12-employee-attrition-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 12-employee-attrition-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "Age": 24,
  "BusinessTravel": "Non-Travel",
  "DailyRate": 830,
  "Department": "Sales",
  "DistanceFromHome": 13,
  "Education": 2,
  "EducationField": "Life Sciences",
  "EnvironmentSatisfaction": 4,
  "Gender": "Female",
  "HourlyRate": 78,
  "JobInvolvement": 3,
  "JobLevel": 1,
  "JobRole": "Sales Representative",
  "JobSatisfaction": 2,
  "MaritalStatus": "Married",
  "MonthlyIncome": 2033,
  "MonthlyRate": 7103,
  "NumCompaniesWorked": 1,
  "OverTime": "No",
  "PercentSalaryHike": 13,
  "PerformanceRating": 3,
  "RelationshipSatisfaction": 3,
  "StockOptionLevel": 1,
  "TotalWorkingYears": 1,
  "TrainingTimesLastYear": 2,
  "WorkLifeBalance": 3,
  "YearsAtCompany": 1,
  "YearsInCurrentRole": 0,
  "YearsSinceLastPromotion": 0,
  "YearsWithCurrManager": 0
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_attrition": 0.3683,
  "predicted_class": 0,
  "threshold": 0.58,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- L2-regularized `LogisticRegression (Tuned)` delivers top generalization (`3.5 KB` model!) by preventing overfitting on `1,470` employees with 30 features.
- `OverTime`, early tenure, frequent travel, and `Sales Representative` / `Lab Technician` roles strongly elevate turnover.

---

## Limitations & Future Work

- Synthetic IBM benchmark dataset; real enterprise HR deployment requires strict privacy governance, bias/fairness audits, and ethical human-in-the-loop policies.

---

## Project Structure

```text
12-employee-attrition-prediction/
├── 12-employee-attrition-prediction.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (emp_attrition.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (3.5 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
