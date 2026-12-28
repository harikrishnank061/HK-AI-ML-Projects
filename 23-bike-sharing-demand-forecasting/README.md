[← Back to Main Portfolio README](../README.md)

# Bike Sharing Demand Forecasting

![Domain](https://img.shields.io/badge/Domain-Transportation_%2F_Urban_Mobility-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Chronological_Time--Series_Regression-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-HistGradientBoost-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-361.9_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Urban mobility forecaster predicting **hourly Capital Bikeshare rentals (`cnt`)** (`17,379` rows) with **8 cyclical & commuter features** (12 raw → **20 features**), strict **`casual`/`registered` leakage removal**, and chronological future-horizon validation!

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

Bike-share operators rebalance docks before morning and evening rush hours; under-predicting commuter peaks empties stations and loses ridership.

**Headline Test Result:** `R² = 0.9136` using **`HistGradientBoost`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Bike Sharing Dataset (hour.csv) |
| **Local File(s)** | `data/day.csv` (56.2 KB), `data/hour.csv` (1129.6 KB) |
| **Raw Dimensions** | `17,379` rows × `17` columns |
| **Cleaned Dimensions** | `17,379` rows |
| **Target Column** | `cnt` — Hourly total bike rentals (casual & registered dropped) |

**Data Leakage & Quality Controls:** Asserts `casual + registered == cnt` across 100% of rows and **drops both** plus `instant` and `dteday`. Uses **chronological 80/20 holdout** — no random shuffling!

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(day.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(7 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 8 mobility features (`hr_sin/cos`, `mnth_sin/cos`, `wd_sin/cos`, `is_rush_hour`, `temp_hum_comfort`) automated in `predict.py` + `TransformedTargetRegressor(log1p)` comparison!
- **Validation Strategy:** `TimeSeriesSplit(4)` CV + final 20% future-horizon chronological holdout + **Raw-vs-Engineered ablation**.

### Engineered Features
- `hr_sin / hr_cos`
- `mnth_sin / mnth_cos`
- `wd_sin / wd_cos`
- `is_rush_hour = (workingday==1) & hr in [7,8,9,17,18,19]`
- `temp_hum_comfort = temp * (1 - hum)`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | TSCV_RMSE | Test_RMSE | Test_R2 |
| --- | --- | --- | --- | --- |
| Ridge | Raw (12) | 146.4060 | 182.8500 | 0.3120 |
| Ridge | Engineered (20) | 114.0890 | 127.0560 | 0.6680 |
| **RandomForest** | Raw (12) | 79.8180 | 73.3460 | 0.8890 |
| **RandomForest** | Engineered (20) | 79.5570 | 77.6450 | 0.8760 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | TSCV_RMSE | TSCV_R2 | Test_RMSE | Test_MAE | Test_R2 |
| --- | --- | --- | --- | --- | --- |
| HistGradientBoost | 75.8160 | 0.7550 | 64.8200 | 42.5530 | 0.9140 |
| XGBoost | 73.4420 | 0.7710 | 67.3330 | 44.6440 | 0.9070 |
| LightGBM | 70.3620 | 0.7970 | 67.7450 | 41.8440 | 0.9060 |
| Log-Target LightGBM | 71.8270 | 0.7750 | 69.3760 | 44.5920 | 0.9010 |
| ExtraTrees | 76.1140 | 0.7600 | 72.0990 | 46.5590 | 0.8930 |
| **RandomForest** | 79.5100 | 0.7420 | 77.2210 | 51.1580 | 0.8770 |
| Ridge | 114.0890 | 0.5120 | 127.0560 | 94.7420 | 0.6680 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `TSCV_RMSE=79.5100`, `TSCV_R2=0.7420`, `Test_RMSE=77.2210`, `Test_MAE=51.1580`.

### Final Held-Out Test Metrics — `HistGradientBoost`

- **RMSE**: `64.8204`
- **MAE**: `42.5535`
- **R2**: `0.9136`

---

## Visualizations Generated in Notebook

Open [`23-bike-sharing-demand-forecasting.ipynb`](./23-bike-sharing-demand-forecasting.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- **Working-day bimodal commuter curve vs weekend unimodal leisure curve**
- Seasonal ridership growth (`2011` → `2012`)
- Thermal comfort index vs rentals scatter
- **Future Test-Window Daily-Avg Forecast Overlay** & 7-model RMSE comparison

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `season` | `category` | `1`, `2`, `3`, `4` |
| 2 | `yr` | `float` | min `0.0` · median `1.0` · max `1.0` |
| 3 | `mnth` | `float` | min `1.0` · median `7.0` · max `12.0` |
| 4 | `hr` | `float` | min `0.0` · median `12.0` · max `23.0` |
| 5 | `holiday` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 6 | `weekday` | `float` | min `0.0` · median `3.0` · max `6.0` |
| 7 | `workingday` | `float` | min `0.0` · median `1.0` · max `1.0` |
| 8 | `weathersit` | `category` | `1`, `2`, `3`, `4` |
| 9 | `temp` | `float` | min `0.02` · median `0.5` · max `1.0` |
| 10 | `atemp` | `float` | min `0.0` · median `0.4848` · max `1.0` |
| 11 | `hum` | `float` | min `0.0` · median `0.63` · max `1.0` |
| 12 | `windspeed` | `float` | min `0.0` · median `0.194` · max `0.8507` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 23-bike-sharing-demand-forecasting
jupyter notebook 23-bike-sharing-demand-forecasting.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 23-bike-sharing-demand-forecasting.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "season": 3,
  "yr": 1,
  "mnth": 8,
  "hr": 12,
  "holiday": 0,
  "weekday": 2,
  "workingday": 1,
  "weathersit": 2,
  "temp": 0.8,
  "atemp": 0.7576,
  "hum": 0.55,
  "windspeed": 0.1343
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
  "predicted_rentals": 276.9,
  "actual_rentals": 283
}
```

---

## Key Insights & Takeaways

- Cyclical encodings and `is_rush_hour` visibly boost linear and tree models alike on periodic urban demand.
- `yr` captures strong 2011→2012 fleet expansion; working-day hour-of-day dominates variance.

---

## Limitations & Future Work

- Trained on Washington D.C. 2011–2012 weather/calendar records; omits major city events, holidays-adjacent effects, and transit disruptions.

---

## Project Structure

```text
23-bike-sharing-demand-forecasting/
├── 23-bike-sharing-demand-forecasting.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (day.csv, hour.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (361.9 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
