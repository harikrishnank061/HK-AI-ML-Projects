[← Back to Main Portfolio README](../README.md)

# Building Energy Efficiency (Multi-Output)

![Domain](https://img.shields.io/badge/Domain-Energy_%2F_Green_Architecture-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Multi--Output_Regression_%28Heating_%2B_Cooling%29-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-XGBoost-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-334.1_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Green-architecture **Multi-Output Regression** pipeline reading the raw **UCI Excel workbook (`ENB2012_data.xlsx`)** and predicting **BOTH `Heating Load (Y1)` and `Cooling Load (Y2)` simultaneously** in a single exported model!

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

Architects trade off compactness, glazing area, height, and orientation early in CAD design to cut HVAC energy demand before construction begins.

**Headline Test Result:** `Avg R² = 0.9948` using **`XGBoost`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Energy Efficiency (ENB2012_data.xlsx) |
| **Local File(s)** | `data/ENB2012_data.xlsx` (74.4 KB) |
| **Raw Dimensions** | `768` rows × `10` columns |
| **Cleaned Dimensions** | `768` rows |
| **Target Column** | `heating_load, cooling_load` — Simultaneous prediction of Heating Load (Y1) and Cooling Load (Y2) |

**Data Leakage & Quality Controls:** Clean `768`-building simulation matrix with zero nulls; standard scaling fits strictly inside each CV fold.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(ENB2012_data.xlsx)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(9 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 8 geometric envelope features wrapped in `MultiOutputRegressor` / native multi-target estimators comparing linear, degree-2 polynomial Ridge, SVR, KNN, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, and `LightGBM`.
- **Validation Strategy:** 80/20 split + 5-fold `KFold` CV (`neg_root_mean_squared_error`, uniform-average `R²`).

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Avg_RMSE | CV_Avg_R2 | Heating_RMSE | Cooling_RMSE | Avg_R2 |
| --- | --- | --- | --- | --- | --- |
| XGBoost | 0.7054 | 0.9934 | 0.4088 | 0.9074 | 0.9948 |
| GradientBoosting | 0.7317 | 0.9927 | 0.3978 | 1.0516 | 0.9933 |
| LightGBM | 0.8784 | 0.9903 | 0.4370 | 1.0683 | 0.9929 |
| **RandomForest** | 1.2211 | 0.9779 | 0.4910 | 1.8980 | 0.9794 |
| ExtraTrees | 1.2866 | 0.9744 | 0.4689 | 1.7393 | 0.9826 |
| SVR (MultiOutput) | 2.4597 | 0.9338 | 1.9974 | 2.4880 | 0.9475 |
| Ridge (deg-2 Poly) | 2.5111 | 0.9312 | 2.1898 | 2.6230 | 0.9399 |
| KNN | 2.5343 | 0.9306 | 2.2379 | 2.5041 | 0.9421 |
| LinearRegression | 3.0694 | 0.8988 | 3.0254 | 3.1454 | 0.9027 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Avg_RMSE=1.2211`, `CV_Avg_R2=0.9779`, `Heating_RMSE=0.4910`, `Cooling_RMSE=1.8980`.

### Final Held-Out Test Metrics — `XGBoost`

- **Heating_RMSE**: `0.4088`
- **Cooling_RMSE**: `0.9074`
- **Heating_R2**: `0.9984`
- **Cooling_R2**: `0.9911`
- **Avg_R2**: `0.9948`

---

## Visualizations Generated in Notebook

Open [`18-energy-efficiency-building-load.ipynb`](./18-energy-efficiency-building-load.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- Heating vs Cooling correlation scatter colored by `overall_height`
- Heating Load boxplot vs `glazing_area` & building height
- 10×10 geometry-to-load correlation matrix
- Combined 5-fold CV RMSE benchmark across 9 models
- Side-by-side Actual-vs-Predicted scatter plots for **both Heating (`Y1`) and Cooling (`Y2`)**

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `relative_compactness` | `float` | min `0.62` · median `0.75` · max `0.98` |
| 2 | `surface_area` | `float` | min `514.5` · median `673.75` · max `808.5` |
| 3 | `wall_area` | `float` | min `245.0` · median `318.5` · max `416.5` |
| 4 | `roof_area` | `float` | min `110.25` · median `183.75` · max `220.5` |
| 5 | `overall_height` | `float` | min `3.5` · median `5.25` · max `7.0` |
| 6 | `orientation` | `float` | min `2.0` · median `3.5` · max `5.0` |
| 7 | `glazing_area` | `float` | min `0.0` · median `0.25` · max `0.4` |
| 8 | `glazing_area_distribution` | `float` | min `0.0` · median `3.0` · max `5.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 18-energy-efficiency-building-load
jupyter notebook 18-energy-efficiency-building-load.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 18-energy-efficiency-building-load.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "relative_compactness": 0.62,
  "surface_area": 808.5,
  "wall_area": 367.5,
  "roof_area": 220.5,
  "overall_height": 3.5,
  "orientation": 2.0,
  "glazing_area": 0.4,
  "glazing_area_distribution": 3.0
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "heating_load": 15.0,
  "cooling_load": 16.6,
  "actual_heating": 16.47,
  "actual_cooling": 16.9
}
```

---

## Key Insights & Takeaways

- `XGBoost` achieves remarkable multi-output precision: **`Heating R²=0.9984`**, **`Cooling R²=0.9911`**, **`Avg R²=0.9948`**!
- `overall_height` (1-story vs 2-story) creates two sharply distinct thermal load clusters.

---

## Limitations & Future Work

- Simulated residential archetypes in one climate zone (Athens, Greece); real buildings vary in occupancy, HVAC efficiency, and insulation aging.

---

## Project Structure

```text
18-energy-efficiency-building-load/
├── 18-energy-efficiency-building-load.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (ENB2012_data.xlsx)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (334.1 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
