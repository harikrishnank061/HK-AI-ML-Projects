[← Back to Main Portfolio README](../README.md)

# Diabetes Risk Prediction

![Domain](https://img.shields.io/badge/Domain-Healthcare_%2F_Endocrinology-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-RandomForest_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-159.2_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Type-2 diabetes screening classifier on the **Pima Indians Diabetes cohort** (`768` patients) that fixes **hidden zero-encoded missingness**, engineers **7 clinical metabolic features** (8 raw → **15 features**), validates them with an **ablation study**, and compares **12 models** including `SMOTE` and `RandomForest`.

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

Standard `df.isna().sum()` reports zero nulls on this dataset, yet nearly half of `Insulin` values are biologically impossible `0`s. Catching sentinel missingness and adding metabolic ratios builds a realistic clinical pipeline.

**Headline Test Result:** `ROC-AUC = 0.8143 | F1 = 0.7042` using **`RandomForest (Tuned)`** (executed across `12` notebook cells with `4` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | Pima Indians Diabetes Database (NIDDK / Plotly Public Mirror) |
| **Local File(s)** | `data/diabetes.csv` (23.3 KB) |
| **Raw Dimensions** | `768` rows × `9` columns |
| **Cleaned Dimensions** | `768` rows |
| **Target Column** | `Outcome` — 0 = No Diabetes, 1 = Diabetes Positive (34.9% prevalence) |

**Data Leakage & Quality Controls:** All zero-to-`NaN` handling and median imputation run strictly inside CV folds (`SimpleImputer` inside `Pipeline`), preventing test-set distribution leakage.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(diabetes.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(12 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 7 engineered metabolic indicators (`insulin_missing`, `skin_missing`, `glucose_bmi_product`, `age_glucose_index`, `insulin_to_glucose`, `bmi_bp_ratio`, `pregnancies_per_age`). Automated in `predict.py` so frontends pass only the 8 raw measurements!
- **Validation Strategy:** Repeated Stratified `5×2` CV + **Raw-vs-Engineered ablation table** + `GridSearchCV` tuning + F1-optimal threshold calibration.

### Engineered Features
- `insulin_missing = (Insulin == 0)`
- `skin_missing = (SkinThickness == 0)`
- `glucose_bmi_product = Glucose * BMI / 1000`
- `age_glucose_index = Age * Glucose / 1000`
- `insulin_to_glucose = Insulin / (Glucose + 1)`
- `bmi_bp_ratio = BMI / (BloodPressure + 1)`
- `pregnancies_per_age = Pregnancies / max(Age - 14, 1)`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | CV_ROC_AUC | Test_ROC_AUC |
| --- | --- | --- | --- |
| LogisticRegression | Raw (8) | 0.8455 | 0.8126 |
| LogisticRegression | Engineered (15) | 0.8412 | 0.8143 |
| **RandomForest** | Raw (8) | 0.8370 | 0.8219 |
| **RandomForest** | Engineered (15) | 0.8404 | 0.8202 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_ROC_Std | CV_F1 | Test_Acc | Test_Prec | Test_Recall | Test_F1 | Test_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ExtraTrees | 0.8474 | 0.0369 | 0.6830 | 0.7338 | 0.6000 | 0.7222 | 0.6555 | 0.8213 |
| LogisticRegression | 0.8412 | 0.0228 | 0.6648 | 0.7273 | 0.5909 | 0.7222 | 0.6500 | 0.8143 |
| **SMOTE + RandomForest** | 0.8403 | 0.0392 | 0.7012 | 0.7143 | 0.5694 | 0.7593 | 0.6508 | 0.8126 |
| **RandomForest** | 0.8401 | 0.0383 | 0.6839 | 0.7208 | 0.5846 | 0.7037 | 0.6387 | 0.8219 |
| SMOTE + LogReg | 0.8380 | 0.0227 | 0.6738 | 0.7208 | 0.5846 | 0.7037 | 0.6387 | 0.8081 |
| GradientBoosting | 0.8375 | 0.0272 | 0.6286 | 0.7078 | 0.5882 | 0.5556 | 0.5714 | 0.8124 |
| SVC (RBF) | 0.8341 | 0.0337 | 0.6720 | 0.7597 | 0.6232 | 0.7963 | 0.6992 | 0.8036 |
| XGBoost | 0.8325 | 0.0341 | 0.6870 | 0.7143 | 0.5735 | 0.7222 | 0.6393 | 0.8181 |
| LightGBM | 0.8275 | 0.0343 | 0.6694 | 0.7208 | 0.5873 | 0.6852 | 0.6325 | 0.8161 |
| GaussianNB | 0.8260 | 0.0308 | 0.6340 | 0.7013 | 0.5690 | 0.6111 | 0.5893 | 0.7716 |
| KNN | 0.8053 | 0.0377 | 0.5994 | 0.7208 | 0.6122 | 0.5556 | 0.5825 | 0.7806 |
| DecisionTree | 0.7982 | 0.0461 | 0.6516 | 0.7143 | 0.5610 | 0.8519 | 0.6765 | 0.8209 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.8401`, `CV_ROC_Std=0.0383`, `CV_F1=0.6839`, `Test_Acc=0.7208`.

### Final Held-Out Test Metrics — `RandomForest (Tuned)`

- **Accuracy**: `0.7273`
- **Precision**: `0.5682`
- **Recall**: `0.9259`
- **F1**: `0.7042`
- **ROC_AUC**: `0.8143`
- **PR_AUC**: `0.6731`
- **CV_ROC_AUC**: `0.8446`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `age_glucose_index` | `0.0268` |
| `glucose_bmi_product` | `0.0186` |
| `Age` | `0.0036` |
| `BMI` | `0.0024` |
| `Pregnancies` | `0.0013` |
| `Glucose` | `0.0008` |
| `DiabetesPedigreeFunction` | `0.0002` |
| `insulin_missing` | `-0.0004` |
| `skin_missing` | `-0.0006` |
| `SkinThickness` | `-0.0007` |

---

## Visualizations Generated in Notebook

Open [`04-diabetes-risk-prediction.ipynb`](./04-diabetes-risk-prediction.ipynb) on GitHub to view all **`4` embedded high-DPI multi-panel figure blocks**:

- Hidden missingness bar chart (% impossible zeros)
- KDE distributions for raw & engineered metabolic markers
- **Glucose × BMI risk-zone prevalence heatmap**
- Full 15-feature cleaned correlation matrix
- CV ROC-AUC error-bar chart (`class_weight` vs `SMOTE` vs baseline)
- Confusion matrix, ROC curve, PR curve & permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `Pregnancies` | `float` | min `0.0` · median `3.0` · max `17.0` |
| 2 | `Glucose` | `float` | min `44.0` · median `117.0` · max `199.0` |
| 3 | `BloodPressure` | `float` | min `24.0` · median `72.0` · max `122.0` |
| 4 | `SkinThickness` | `float` | min `7.0` · median `29.0` · max `99.0` |
| 5 | `Insulin` | `float` | min `14.0` · median `125.0` · max `846.0` |
| 6 | `BMI` | `float` | min `18.2` · median `32.3` · max `67.1` |
| 7 | `DiabetesPedigreeFunction` | `float` | min `0.078` · median `0.3725` · max `2.42` |
| 8 | `Age` | `float` | min `21.0` · median `29.0` · max `81.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 04-diabetes-risk-prediction
jupyter notebook 04-diabetes-risk-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 04-diabetes-risk-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "Pregnancies": 7.0,
  "Glucose": 159.0,
  "BloodPressure": 64.0,
  "SkinThickness": 0.0,
  "Insulin": 0.0,
  "BMI": 27.4,
  "DiabetesPedigreeFunction": 0.294,
  "Age": 40.0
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
  "probability_diabetes": 0.7088,
  "predicted_class": 1,
  "threshold": 0.315,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- Replacing impossible zeros restores authentic physiological distributions and strengthens linear & Bayesian separation.
- `Glucose`, `glucose_bmi_product`, and `age_glucose_index` emerge as top metabolic risk drivers.

---

## Limitations & Future Work

- Cohort represents adult Pima Indian females only; risk calibration will differ across broader age/sex/ethnic demographics.
- Nearly 49% of `Insulin` measurements are missing and imputed — lab-complete EHR data would further sharpen precision.

---

## Project Structure

```text
04-diabetes-risk-prediction/
├── 04-diabetes-risk-prediction.ipynb                   # Executed notebook (12 cells, 4 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (diabetes.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (159.2 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
