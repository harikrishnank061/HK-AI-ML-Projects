[← Back to Main Portfolio README](../README.md)

# Predictive Maintenance Failure Detection

![Domain](https://img.shields.io/badge/Domain-Manufacturing_%2F_Industry_4.0_IoT-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Rare--Event_Binary_Detection-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-XGBoost_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-114.2_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Industry 4.0 **rare-event CNC machine failure detector** (`ai4i2020.csv`, `10,000` sensor snapshots, **`3.39%` failure rate**) upgraded with **5 physics failure-envelope features** (6 raw → **11 features**) and zero failure-flag leakage!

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

Unplanned factory downtime costs thousands per hour. Predicting failure probability strictly from live temperature, torque, speed, and tool-wear sensors enables proactive maintenance scheduling.

**Headline Test Result:** `PR-AUC = 0.9016 | ROC-AUC = 0.9825` using **`XGBoost (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance |
| **Local File(s)** | `data/ai4i2020.csv` (509.8 KB) |
| **Raw Dimensions** | `10,000` rows × `14` columns |
| **Cleaned Dimensions** | `10,000` rows |
| **Target Column** | `Machine failure` — 0 = Healthy, 1 = Failure (3.39% rare event; TWF/HDF/PWF/OSF/RNF removed) |

**Data Leakage & Quality Controls:** **Drops all 5 failure-mode flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`)** whose logical OR defines `Machine failure`, plus `UDI` and `Product ID`.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(ai4i2020.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(9 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 5 physics features (`power_W = Torque×RPM×2π/60`, `temp_delta_K = Process−Air`, `overstrain = Torque×Tool_wear`, `torque_rpm_ratio`, `power_x_wear`) automated in `predict.py`!
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV optimizing **`PR-AUC`** + **Raw-vs-Physics ablation** + `RandomizedSearchCV`.

### Engineered Features
- `power_W = Torque * RPM * (2π/60)`
- `temp_delta_K = Process - Air`
- `overstrain = Torque * Tool_wear`
- `torque_rpm_ratio = Torque / (RPM + 1)`
- `power_x_wear = power_W * Tool_wear / 1000`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | CV_PR_AUC | Test_PR_AUC | Test_ROC_AUC |
| --- | --- | --- | --- | --- |
| **RandomForest** | Raw (6) | 0.7508 | 0.7725 | 0.9633 |
| **RandomForest** | Physics (11) | 0.8853 | 0.8621 | 0.9711 |
| XGBoost | Raw (6) | 0.7525 | 0.8083 | 0.9686 |
| XGBoost | Physics (11) | 0.8667 | 0.8825 | 0.9857 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_PR_AUC | CV_ROC_AUC | Test_PR_AUC | Test_ROC_AUC | Test_F1 | Test_Recall |
| --- | --- | --- | --- | --- | --- | --- |
| **RandomForest** | 0.8853 | 0.9762 | 0.8621 | 0.9711 | 0.8136 | 0.7059 |
| SMOTE + XGBoost | 0.8842 | 0.9770 | 0.8732 | 0.9820 | 0.6667 | 0.8382 |
| LightGBM | 0.8742 | 0.9789 | 0.8961 | 0.9844 | 0.8507 | 0.8382 |
| XGBoost | 0.8692 | 0.9800 | 0.8934 | 0.9838 | 0.8321 | 0.8382 |
| GradientBoosting | 0.8674 | 0.9819 | 0.8374 | 0.9764 | 0.8730 | 0.8088 |
| ExtraTrees | 0.8202 | 0.9673 | 0.8120 | 0.9714 | 0.6476 | 0.5000 |
| SVC (RBF) | 0.6588 | 0.9539 | 0.6522 | 0.9695 | 0.4810 | 0.8382 |
| GaussianNB | 0.5342 | 0.9053 | 0.4742 | 0.9252 | 0.4278 | 0.5882 |
| LogisticRegression | 0.4395 | 0.9239 | 0.4141 | 0.9377 | 0.3000 | 0.8824 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_PR_AUC=0.8853`, `CV_ROC_AUC=0.9762`, `Test_PR_AUC=0.8621`, `Test_ROC_AUC=0.9711`.

### Final Held-Out Test Metrics — `XGBoost (Tuned)`

- **PR_AUC**: `0.9016`
- **ROC_AUC**: `0.9825`
- **F1**: `0.8661`
- **Precision**: `0.9322`
- **Recall**: `0.8088`
- **CV_PR_AUC**: `0.8875`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `temp_delta_K` | `0.3829` |
| `Rotational speed [rpm]` | `0.3555` |
| `power_W` | `0.1515` |
| `overstrain` | `0.0905` |
| `Type` | `0.0727` |
| `Tool wear [min]` | `0.0571` |
| `torque_rpm_ratio` | `0.0202` |
| `Torque [Nm]` | `0.0081` |
| `power_x_wear` | `0.0042` |
| `Air temperature [K]` | `0.002` |

---

## Visualizations Generated in Notebook

Open [`24-predictive-maintenance-failure.ipynb`](./24-predictive-maintenance-failure.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- **Mechanical Power (W) vs Temp Delta (K) failure scatter**
- Overstrain density (`Healthy` vs `Failure`)
- Torque vs RPM physical failure envelope
- 5-fold CV **PR-AUC** benchmark (9 models incl. `SMOTE + XGBoost`)
- PR curve, optimal-threshold confusion matrix & 11-feature permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `Type` | `category` | `H`, `L`, `M` |
| 2 | `Air temperature [K]` | `float` | min `295.3` · median `300.1` · max `304.5` |
| 3 | `Process temperature [K]` | `float` | min `305.7` · median `310.1` · max `313.8` |
| 4 | `Rotational speed [rpm]` | `float` | min `1168.0` · median `1503.0` · max `2886.0` |
| 5 | `Torque [Nm]` | `float` | min `3.8` · median `40.1` · max `76.6` |
| 6 | `Tool wear [min]` | `float` | min `0.0` · median `108.0` · max `253.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 24-predictive-maintenance-failure
jupyter notebook 24-predictive-maintenance-failure.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 24-predictive-maintenance-failure.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "Type": "L",
  "Air temperature [K]": 300.5,
  "Process temperature [K]": 309.8,
  "Rotational speed [rpm]": 1345,
  "Torque [Nm]": 62.7,
  "Tool wear [min]": 153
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
  "probability_failure": 0.0079,
  "predicted_class": 0,
  "threshold": 0.33,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- Physics features (`power_W`, `temp_delta_K`, `overstrain`) produce a **huge PR-AUC jump** because they mirror the exact physical equations behind power, heat-dissipation, and overstrain failures!
- Low-speed/high-torque and worn-tool combinations isolate rare failures sharply.

---

## Limitations & Future Work

- Synthetic benchmark modeled on physical rules; real CNC fleets exhibit vibration/acoustic signatures, sensor drift, and maintenance-log censoring.

---

## Project Structure

```text
24-predictive-maintenance-failure/
├── 24-predictive-maintenance-failure.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (ai4i2020.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (114.2 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
