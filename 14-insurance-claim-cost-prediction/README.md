[← Back to Main Portfolio README](../README.md)

# Insurance Claim Cost Prediction

![Domain](https://img.shields.io/badge/Domain-Insurance_%2F_Actuarial_Science-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Regression-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-GradientBoosting_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-28.0_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Actuarial regression model predicting annual medical insurance claims (`USD`) on `1,337` deduplicated policies, engineering **6 actuarial interaction features** (6 raw → **12 features**), validated with an **ablation study** and **10-model benchmark**.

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

Health-insurance pricing relies heavily on nonlinear risk interactions — specifically the steep cost jump observed when smoking coincides with clinical obesity (`BMI >= 30`).

**Headline Test Result:** `R² = 0.9011` using **`GradientBoosting (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | Medical Cost Personal Dataset (insurance.csv) |
| **Local File(s)** | `data/insurance.csv` (53.0 KB) |
| **Raw Dimensions** | `1,338` rows × `7` columns |
| **Cleaned Dimensions** | `1,337` rows |
| **Target Column** | `charges` — Annual medical insurance charges billed in USD |

**Data Leakage & Quality Controls:** Deduplicates the exact duplicate policy row before splitting; compares raw-target, polynomial-interaction, Huber, and `TransformedTargetRegressor(log1p)` pipelines cleanly inside CV.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(insurance.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 6 actuarial domain features (`is_smoker`, `is_obese`, `smoker_x_obese`, `smoker_x_bmi`, `age_x_bmi`, `has_children`) automated in `predict.py` so frontends submit only 6 raw fields!
- **Validation Strategy:** 5-fold `KFold` CV (`RMSE`, `R²`) + **Raw-vs-Engineered ablation table** (showing `LinearRegression` leap!) + `GridSearchCV` tuning.

### Engineered Features
- `is_smoker = (smoker == 'yes')`
- `is_obese = (bmi >= 30)`
- `smoker_x_obese = is_smoker * is_obese`
- `smoker_x_bmi = is_smoker * bmi`
- `age_x_bmi = age * bmi / 100`
- `has_children = (children > 0)`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | CV_R2 | Test_R2 | Test_RMSE |
| --- | --- | --- | --- | --- |
| LinearRegression | Raw (6) | 0.7228 | 0.8070 | 5954.7582 |
| LinearRegression | Engineered (12) | 0.8483 | 0.9092 | 4083.8419 |
| **RandomForest** | Raw (6) | 0.8426 | 0.9022 | 4240.0994 |
| **RandomForest** | Engineered (12) | 0.8426 | 0.9013 | 4259.5150 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_RMSE | CV_R2 | Test_RMSE | Test_MAE | Test_R2 | Test_MAPE |
| --- | --- | --- | --- | --- | --- | --- |
| ExtraTrees | 4506.2540 | 0.8490 | 4241.1120 | 2364.5260 | 0.9020 | 30.0900 |
| LinearRegression | 4516.9310 | 0.8480 | 4083.8420 | 2268.1770 | 0.9090 | 25.5810 |
| Ridge | 4518.6520 | 0.8480 | 4080.3070 | 2255.9510 | 0.9090 | 25.6310 |
| XGBoost | 4522.0290 | 0.8480 | 4258.9040 | 2440.9430 | 0.9010 | 32.3140 |
| Ridge (deg-2 Poly) | 4554.2460 | 0.8460 | 4192.1980 | 2363.3380 | 0.9040 | 29.2940 |
| GradientBoosting | 4555.3540 | 0.8450 | 4295.2650 | 2473.8250 | 0.9000 | 32.8470 |
| LightGBM | 4564.7040 | 0.8450 | 4294.4990 | 2490.8200 | 0.9000 | 32.4130 |
| **RandomForest** | 4591.2100 | 0.8430 | 4257.0830 | 2380.9020 | 0.9010 | 29.6580 |
| HuberRegressor | 4674.3530 | 0.8370 | 4216.2720 | 1587.2590 | 0.9030 | 12.0080 |
| Log-Target Ridge | 9193.1080 | 0.3800 | 7758.7590 | 3928.8200 | 0.6720 | 24.4450 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_RMSE=4591.2100`, `CV_R2=0.8430`, `Test_RMSE=4257.0830`, `Test_MAE=2380.9020`.

### Final Held-Out Test Metrics — `GradientBoosting (Tuned)`

- **RMSE_USD**: `4262.5564`
- **MAE_USD**: `2472.0810`
- **R2**: `0.9011`
- **MAPE_Pct**: `33.9330`
- **CV_RMSE_USD**: `4519.3547`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `smoker_x_bmi` | `8521.4` |
| `age` | `1907.33` |
| `smoker` | `1077.0` |
| `age_x_bmi` | `548.65` |
| `is_smoker` | `340.85` |
| `bmi` | `147.39` |
| `children` | `112.11` |
| `region` | `24.12` |
| `has_children` | `7.64` |
| `sex` | `5.19` |

---

## Visualizations Generated in Notebook

Open [`14-insurance-claim-cost-prediction.ipynb`](./14-insurance-claim-cost-prediction.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- Raw vs `log1p(charges)` skewness histograms
- `BMI` vs `charges` colored by smoking status (obesity cutoff `30`)
- Age vs `charges` three-tier actuarial scatter
- 5-fold CV RMSE benchmark (10 models)
- Actual-vs-Predicted, heteroscedasticity residual scatter, normal Q-Q plot & permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `age` | `float` | min `18.0` · median `39.0` · max `64.0` |
| 2 | `sex` | `category` | `female`, `male` |
| 3 | `bmi` | `float` | min `15.96` · median `30.4` · max `53.13` |
| 4 | `children` | `float` | min `0.0` · median `1.0` · max `5.0` |
| 5 | `smoker` | `category` | `no`, `yes` |
| 6 | `region` | `category` | `northeast`, `northwest`, `southeast`, `southwest` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 14-insurance-claim-cost-prediction
jupyter notebook 14-insurance-claim-cost-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 14-insurance-claim-cost-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "age": 49,
  "sex": "male",
  "bmi": 22.515,
  "children": 0,
  "smoker": "no",
  "region": "northeast"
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
  "predicted_charges_usd": 10114.84,
  "actual_charges_usd": 8688.86
}
```

---

## Key Insights & Takeaways

- Adding explicit `smoker_x_obese` and `smoker_x_bmi` interaction terms dramatically closes the gap between linear models and tree ensembles.
- Tuned `RandomForest` captures nonlinear aging and BMI thresholds cleanly with high `R²`.

---

## Limitations & Future Work

- Missing critical clinical risk variables such as pre-existing conditions, prescription utilization, and blood-panel history.

---

## Project Structure

```text
14-insurance-claim-cost-prediction/
├── 14-insurance-claim-cost-prediction.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (insurance.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (28.0 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
