[← Back to Main Portfolio README](../README.md)

# California Housing Price Prediction

![Domain](https://img.shields.io/badge/Domain-Real_Estate_%2F_PropTech-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Geospatial_Regression-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LightGBM_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-949.5_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Geospatial real-estate regression model predicting **California district median home values** (`20,640` census block groups), upgraded with **7 PropTech ratio & Haversine metro-distance features** (9 raw → **16 features**), verified via **ablation** and **spatial error maps**.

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

Property valuation is inherently spatial: coastal proximity, metro commuting hubs (SF/LA/SD), and housing density ratios explain major valuation shifts beyond raw room counts.

**Headline Test Result:** `R² = 0.8643` using **`LightGBM (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | California Housing Census Dataset (housing.csv) |
| **Local File(s)** | `data/housing.csv` (1390.2 KB) |
| **Raw Dimensions** | `20,640` rows × `10` columns |
| **Cleaned Dimensions** | `20,640` rows |
| **Target Column** | `median_house_value` — District median home value in USD (right-censored at $500,001) |

**Data Leakage & Quality Controls:** 207 missing `total_bedrooms` imputed strictly inside `ColumnTransformer`. Documents the **`$500,001` right-censoring cap** openly as a dataset constraint.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(housing.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(8 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 7 domain features (`rooms_per_hh`, `bedrooms_ratio`, `pop_per_hh`, `income_per_person`, plus exact **Haversine distances to San Francisco, Los Angeles, and San Diego** `dist_sf_km`, `dist_la_km`, `dist_sd_km`) automated in `predict.py`!
- **Validation Strategy:** Income-bracket-stratified 80/20 split + 5-fold `KFold` CV + **Raw-vs-Engineered ablation** + `RandomizedSearchCV`.

### Engineered Features
- `rooms_per_hh = total_rooms / households`
- `bedrooms_ratio = total_bedrooms / total_rooms`
- `pop_per_hh = population / households`
- `income_per_person = median_income / max(pop_per_hh, 0.5)`
- `dist_sf_km / dist_la_km / dist_sd_km = Haversine distance to SF, LA, SD`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | CV_RMSE | Test_RMSE | Test_R2 |
| --- | --- | --- | --- | --- |
| Ridge | Raw (9) | 69237.4700 | 67465.2900 | 0.6500 |
| Ridge | Engineered (16) | 65794.1800 | 63638.8400 | 0.6900 |
| **RandomForest** | Raw (9) | 50712.2700 | 48281.7100 | 0.8200 |
| **RandomForest** | Engineered (16) | 49125.1900 | 47454.7600 | 0.8300 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_RMSE | CV_R2 | Test_RMSE | Test_MAE | Test_R2 |
| --- | --- | --- | --- | --- | --- |
| LightGBM | 44605.8400 | 0.8500 | 42057.1000 | 27601.3700 | 0.8600 |
| XGBoost | 44705.9900 | 0.8500 | 42561.8600 | 27635.7500 | 0.8600 |
| HistGradientBoost | 45911.1500 | 0.8400 | 43488.3400 | 28979.3400 | 0.8500 |
| **RandomForest** | 48534.7300 | 0.8200 | 46644.8900 | 30187.7100 | 0.8300 |
| ExtraTrees | 50319.7500 | 0.8100 | 48450.2400 | 32181.5200 | 0.8200 |
| KNN | 56604.2000 | 0.7600 | 55198.8600 | 37076.3800 | 0.7700 |
| Ridge | 65794.1800 | 0.6800 | 63638.8400 | 45841.4100 | 0.6900 |
| LinearRegression | 65824.5500 | 0.6800 | 63512.1800 | 45758.6100 | 0.6900 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_RMSE=48534.7300`, `CV_R2=0.8200`, `Test_RMSE=46644.8900`, `Test_MAE=30187.7100`.

### Final Held-Out Test Metrics — `LightGBM (Tuned)`

- **RMSE_USD**: `42049.8503`
- **MAE_USD**: `27278.6614`
- **R2**: `0.8643`
- **CV_RMSE_USD**: `44104.2881`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `latitude` | `33192.8` |
| `income_per_person` | `29354.2` |
| `longitude` | `26395.4` |
| `dist_la_km` | `20455.3` |
| `ocean_proximity` | `14602.7` |
| `dist_sf_km` | `9949.0` |
| `rooms_per_hh` | `7906.9` |
| `housing_median_age` | `5323.6` |
| `dist_sd_km` | `5036.0` |
| `median_income` | `4393.1` |

---

## Visualizations Generated in Notebook

Open [`15-housing-price-prediction.ipynb`](./15-housing-price-prediction.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- **California Geospatial Housing Value & Population Map**
- Distance-to-nearest-metro vs home value scatter
- Median value boxplot by `ocean_proximity`
- 5-fold CV RMSE benchmark (8 models)
- Actual-vs-Predicted, **Test-Set Spatial Residual Error Map** & 16-feature permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `longitude` | `float` | min `-124.35` · median `-118.49` · max `-114.31` |
| 2 | `latitude` | `float` | min `32.54` · median `34.26` · max `41.95` |
| 3 | `housing_median_age` | `float` | min `1.0` · median `29.0` · max `52.0` |
| 4 | `total_rooms` | `float` | min `2.0` · median `2127.0` · max `39320.0` |
| 5 | `total_bedrooms` | `float` | min `1.0` · median `435.0` · max `6445.0` |
| 6 | `population` | `float` | min `3.0` · median `1166.0` · max `35682.0` |
| 7 | `households` | `float` | min `1.0` · median `409.0` · max `6082.0` |
| 8 | `median_income` | `float` | min `0.4999` · median `3.5347999999999997` · max `15.0001` |
| 9 | `ocean_proximity` | `category` | `<1H OCEAN`, `INLAND`, `ISLAND`, `NEAR BAY`, `NEAR OCEAN` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 15-housing-price-prediction
jupyter notebook 15-housing-price-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 15-housing-price-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "longitude": -118.39,
  "latitude": 34.12,
  "housing_median_age": 29.0,
  "total_rooms": 6447.0,
  "total_bedrooms": 1012.0,
  "population": 2184.0,
  "households": 960.0,
  "median_income": 8.2816,
  "ocean_proximity": "<1H OCEAN"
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
  "predicted_value_usd": 500001.0,
  "actual_value_usd": 500001.0
}
```

---

## Key Insights & Takeaways

- Haversine distances to SF/LA/SD plus `income_per_person` and `bedrooms_ratio` give measurable RMSE/R² improvements over raw census counts.
- `LightGBM (Tuned)` captures fine-grained coastal micro-markets accurately.

---

## Limitations & Future Work

- 1990 US Census district aggregates (not individual homes) and right-censored at `$500,001`, causing under-prediction on luxury coastal districts.

---

## Project Structure

```text
15-housing-price-prediction/
├── 15-housing-price-prediction.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (housing.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (949.5 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
