[← Back to Main Portfolio README](../README.md)

# Concrete Compressive Strength Prediction

![Domain](https://img.shields.io/badge/Domain-Civil_Engineering_%2F_Materials-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Regression-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-XGBoost_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-230.5_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Civil-engineering regression model parsing legacy **`Concrete_Data.xls`**, engineering **7 Abrams' Law & hydration features** (8 raw → **15 features**), validating them via **ablation**, and benchmarking **10 regressors** to predict compressive strength (`MPa`).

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

Concrete quality testing normally requires crushing cylinders at 28 days. Accurate mix-design prediction accelerates structural mix optimization while cutting cement carbon footprint.

**Headline Test Result:** `R² = 0.9418` using **`XGBoost (Tuned)`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Concrete Compressive Strength (Yeh, 1998) |
| **Local File(s)** | `data/Concrete_Data.xls` (122.0 KB) |
| **Raw Dimensions** | `1,030` rows × `9` columns |
| **Cleaned Dimensions** | `1,005` rows |
| **Target Column** | `strength_mpa` — Concrete compressive strength in Megapascals (MPa) |

**Data Leakage & Quality Controls:** Deduplicates exact mix/age lab rows prior to CV and test splitting.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(Concrete_Data.xls)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 7 physics/materials features (`total_binder`, `water_to_cement`, `water_to_binder`, `total_aggregate`, `coarse_to_fine`, `superplast_to_binder`, `log_age_days`) automated in `predict.py`!
- **Validation Strategy:** 80/20 split + 5-fold `KFold` CV + **Raw-vs-Engineered ablation** + `RandomizedSearchCV`.

### Engineered Features
- `total_binder = cement + blast_furnace_slag + fly_ash`
- `water_to_cement = water / (cement + 1)`
- `water_to_binder = water / (total_binder + 1)`
- `total_aggregate = coarse_aggregate + fine_aggregate`
- `coarse_to_fine = coarse_aggregate / (fine_aggregate + 1)`
- `superplast_to_binder = superplasticizer / (total_binder + 1)`
- `log_age_days = log1p(age_days)`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | CV_R2 | Test_R2 | Test_RMSE |
| --- | --- | --- | --- | --- |
| Ridge | Raw (8) | 0.5890 | 0.5790 | 11.2067 |
| Ridge | Engineered (15) | 0.8188 | 0.8164 | 7.4008 |
| **RandomForest** | Raw (8) | 0.8863 | 0.9120 | 5.1245 |
| **RandomForest** | Engineered (15) | 0.9008 | 0.9217 | 4.8329 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_RMSE | CV_R2 | Test_RMSE | Test_MAE | Test_R2 |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 4.4210 | 0.9230 | 4.2870 | 2.7400 | 0.9380 |
| XGBoost | 4.4510 | 0.9220 | 3.9700 | 2.6490 | 0.9470 |
| GradientBoosting | 4.5190 | 0.9200 | 4.1060 | 2.7900 | 0.9430 |
| MLPRegressor | 4.8380 | 0.9070 | 5.9560 | 4.3080 | 0.8810 |
| ExtraTrees | 4.9690 | 0.9030 | 4.5440 | 2.8540 | 0.9310 |
| **RandomForest** | 5.0120 | 0.9010 | 4.8420 | 3.4480 | 0.9210 |
| SVR (RBF) | 5.0710 | 0.8980 | 5.1770 | 3.3090 | 0.9100 |
| KNN | 6.3120 | 0.8430 | 5.8350 | 3.8210 | 0.8860 |
| LinearRegression | 6.7670 | 0.8190 | 7.3920 | 5.7240 | 0.8170 |
| Ridge | 6.7740 | 0.8190 | 7.4010 | 5.7220 | 0.8160 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_RMSE=5.0120`, `CV_R2=0.9010`, `Test_RMSE=4.8420`, `Test_MAE=3.4480`.

### Final Held-Out Test Metrics — `XGBoost (Tuned)`

- **RMSE_MPa**: `4.1686`
- **MAE_MPa**: `2.6746`
- **R2**: `0.9418`
- **CV_RMSE_MPa**: `4.1282`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `age_days` | `7.785` |
| `water_to_binder` | `5.763` |
| `water_to_cement` | `3.248` |
| `total_binder` | `1.424` |
| `log_age_days` | `1.185` |
| `water` | `0.76` |
| `cement` | `0.514` |
| `blast_furnace_slag` | `0.507` |
| `fly_ash` | `0.472` |
| `fine_aggregate` | `0.288` |

---

## Visualizations Generated in Notebook

Open [`19-concrete-compressive-strength.ipynb`](./19-concrete-compressive-strength.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- **Abrams' Law** water/binder ratio vs strength scatter colored by `log(age)`
- Logarithmic curing-age median strength curve
- Signed 15-feature correlation bar chart
- 5-fold CV RMSE benchmark (10 models)
- Actual-vs-Predicted scatter & permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `cement` | `float` | min `102.0` · median `265.0` · max `540.0` |
| 2 | `blast_furnace_slag` | `float` | min `0.0` · median `20.0` · max `359.4` |
| 3 | `fly_ash` | `float` | min `0.0` · median `0.0` · max `200.1` |
| 4 | `water` | `float` | min `121.75` · median `185.7` · max `247.0` |
| 5 | `superplasticizer` | `float` | min `0.0` · median `6.1` · max `32.2` |
| 6 | `coarse_aggregate` | `float` | min `801.0` · median `968.0` · max `1145.0` |
| 7 | `fine_aggregate` | `float` | min `594.0` · median `780.0` · max `992.6` |
| 8 | `age_days` | `float` | min `1.0` · median `28.0` · max `365.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 19-concrete-compressive-strength
jupyter notebook 19-concrete-compressive-strength.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 19-concrete-compressive-strength.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "cement": 152.7,
  "blast_furnace_slag": 144.7,
  "fly_ash": 0.0,
  "water": 178.1,
  "superplasticizer": 8.0,
  "coarse_aggregate": 999.7,
  "fine_aggregate": 822.2,
  "age_days": 28.0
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
  "predicted_strength_mpa": 18.65,
  "actual_strength_mpa": 19.01
}
```

---

## Key Insights & Takeaways

- Explicit `water_to_binder` and `log_age_days` features capture the exact nonlinear hydration physics underlying high-strength concrete.
- Tuned `XGBoost` delivers top structural prediction accuracy across 1–365 day curing horizons.

---

## Limitations & Future Work

- Does not capture aggregate mineralogy, ambient curing humidity/temperature, or field-pouring variance.

---

## Project Structure

```text
19-concrete-compressive-strength/
├── 19-concrete-compressive-strength.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (Concrete_Data.xls)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (230.5 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
