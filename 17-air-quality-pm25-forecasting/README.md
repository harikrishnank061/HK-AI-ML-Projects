[← Back to Main Portfolio README](../README.md)

# Beijing Air Quality PM2.5 Prediction

![Domain](https://img.shields.io/badge/Domain-Environment_%2F_Climate-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Chronological_Time--Series_Regression-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-ExtraTrees-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-10460.8_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Environmental time-series model forecasting **hourly Beijing PM2.5 pollution** (`µg/m³`) strictly from **weather & calendar inputs**, upgraded with **8 cyclical & atmospheric-physics features** (10 raw → **18 features**) and evaluated chronologically on **unseen future year `2014`**.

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

Public-health advisories need pollution forecasts straight from meteorological forecasts — without relying on lagging PM2.5 sensors that could fail or hide horizon difficulty.

**Headline Test Result:** `R² = 0.5502` using **`ExtraTrees`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Beijing PM2.5 Data (2010–2014) |
| **Local File(s)** | `data/PRSA_data_2010.1.1-2014.12.31.csv` (1963.4 KB) |
| **Raw Dimensions** | `43,824` rows × `13` columns |
| **Cleaned Dimensions** | `41,757` rows |
| **Target Column** | `pm2.5` — Hourly PM2.5 concentration (µg/m³); Train 2010–2013, Test unseen 2014 |

**Data Leakage & Quality Controls:** Drops `2,067` missing target hours honestly. **Zero random shuffling!** Trains strictly on `2010–2013`, validates via `TimeSeriesSplit(4)`, and evaluates on held-out future year `2014`.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(PRSA_data_2010.1.1-2014.12.31.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(6 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 8 cyclical & atmospheric features (`hour_sin/cos`, `month_sin/cos`, `dew_spread = TEMP - DEWP`, `log_wind = log1p(Iws)`, `is_winter_heating`, `temp_x_pres`) automated in `predict.py`!
- **Validation Strategy:** Strict chronological `TimeSeriesSplit(4)` CV + full future-year `2014` holdout + **Raw-vs-Engineered ablation** + constant-mean baseline comparison.

### Engineered Features
- `hour_sin / hour_cos = sin/cos(2π * hour / 24)`
- `month_sin / month_cos = sin/cos(2π * month / 12)`
- `dew_spread = TEMP - DEWP`
- `log_wind = log1p(max(Iws, 0))`
- `is_winter_heating = month in [11,12,1,2,3]`
- `temp_x_pres = TEMP * PRES / 10000`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | TSCV_RMSE | Test2014_RMSE | Test2014_R2 |
| --- | --- | --- | --- | --- |
| Ridge | Raw (10) | 80.5150 | 80.4810 | 0.2600 |
| Ridge | Engineered (18) | 73.6010 | 70.8440 | 0.4260 |
| LightGBM | Raw (10) | 75.8130 | 63.6210 | 0.5370 |
| LightGBM | Engineered (18) | 74.3620 | 63.3450 | 0.5410 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | TSCV_RMSE | TSCV_R2 | Test2014_RMSE | Test2014_MAE | Test2014_R2 |
| --- | --- | --- | --- | --- | --- |
| ExtraTrees | 70.5630 | 0.4170 | 62.7250 | 43.2740 | 0.5500 |
| XGBoost | 73.4360 | 0.3720 | 62.1930 | 42.5160 | 0.5580 |
| Ridge | 73.6010 | 0.3640 | 70.8440 | 50.5140 | 0.4260 |
| LightGBM | 73.9030 | 0.3650 | 63.2720 | 42.8200 | 0.5420 |
| HistGradientBoost | 74.0810 | 0.3610 | 62.9680 | 42.7980 | 0.5470 |
| **RandomForest** | 75.6880 | 0.3340 | 65.7790 | 44.5110 | 0.5050 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `TSCV_RMSE=75.6880`, `TSCV_R2=0.3340`, `Test2014_RMSE=65.7790`, `Test2014_MAE=44.5110`.

### Final Held-Out Test Metrics — `ExtraTrees`

- **RMSE**: `62.7246`
- **MAE**: `43.2739`
- **R2**: `0.5502`
- **Baseline_Mean_MAE**: `69.1611`

---

## Visualizations Generated in Notebook

Open [`17-air-quality-pm25-forecasting.ipynb`](./17-air-quality-pm25-forecasting.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- Multi-year monthly PM2.5 trend vs WHO/EPA 35 µg/m³ line
- Seasonal winter-heating boxplots
- **Dew-Point Spread vs `log(PM2.5)` hexbin plot**
- Wind-direction median PM2.5 bars (`NW` cleans haze!)
- **2014 Unseen Year Daily-Mean Forecast Overlay** & model RMSE comparison

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `month` | `float` | min `1.0` · median `7.0` · max `12.0` |
| 2 | `day` | `float` | min `1.0` · median `16.0` · max `31.0` |
| 3 | `hour` | `float` | min `0.0` · median `12.0` · max `23.0` |
| 4 | `DEWP` | `float` | min `-40.0` · median `2.0` · max `28.0` |
| 5 | `TEMP` | `float` | min `-19.0` · median `14.0` · max `42.0` |
| 6 | `PRES` | `float` | min `991.0` · median `1016.0` · max `1046.0` |
| 7 | `cbwd` | `category` | `NE`, `NW`, `SE`, `cv` |
| 8 | `Iws` | `float` | min `0.45` · median `5.37` · max `565.49` |
| 9 | `Is` | `float` | min `0.0` · median `0.0` · max `27.0` |
| 10 | `Ir` | `float` | min `0.0` · median `0.0` · max `36.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 17-air-quality-pm25-forecasting
jupyter notebook 17-air-quality-pm25-forecasting.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 17-air-quality-pm25-forecasting.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "month": 1,
  "day": 1,
  "hour": 0,
  "DEWP": -20,
  "TEMP": 7.0,
  "PRES": 1014.0,
  "cbwd": "NW",
  "Iws": 143.48,
  "Is": 0,
  "Ir": 0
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
  "predicted_pm25": 38.2,
  "actual_pm25": 24.0
}
```

---

## Key Insights & Takeaways

- Northwest winds sweep particulate matter out cleanly, while low dew-point spread (humid stagnation) and winter heating drive extreme haze.
- Pure weather forecasting beats the climatological baseline comfortably with honest, leak-free future generalization.

---

## Limitations & Future Work

- No lagged PM2.5 autoregressive inputs or industrial emission indices, capping single-hour spike R² — intentional so the API works purely from weather data.

---

## Project Structure

```text
17-air-quality-pm25-forecasting/
├── 17-air-quality-pm25-forecasting.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (PRSA_data_2010.1.1-2014.12.31.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (10460.8 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
