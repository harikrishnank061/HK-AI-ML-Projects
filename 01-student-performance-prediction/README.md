[← Back to Main Portfolio README](../README.md)

# Student Performance Prediction

![Domain](https://img.shields.io/badge/Domain-Education-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Regression-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LightGBM_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-59.7_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Predicts secondary-school students' final course grades (`G3`, integer 0–20) across **Mathematics** (`395` rows) and **Portuguese** (`649` rows) combined into **1,044 records**. Inspired by classic multi-feature education analytics, this project rigorously contrasts an **Early-Warning Regime** (no prior grades `G1`/`G2`) against a **Full-Term Forecasting Regime** (with `G1`/`G2`) so stakeholders understand realistic predictive horizons.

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

Academic advisors need early signals to identify at-risk students before final exams. Because midterm grades (`G1`, `G2`) correlate strongly with `G3`, naively presenting a single `R²` without testing a no-prior-grade baseline hides real intervention difficulty.

**Headline Test Result:** `R² = 0.8749` using **`LightGBM (Tuned)`** (executed across `19` notebook cells with `6` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Student Performance (Cortez & Silva, 2008) |
| **Local File(s)** | `data/student-mat.csv` (55.7 KB), `data/student-por.csv` (91.0 KB) |
| **Raw Dimensions** | `1,044` rows × `34` columns |
| **Cleaned Dimensions** | `1,044` rows |
| **Target Column** | `G3` — Final period grade on a 0–20 integer scale |

**Data Leakage & Quality Controls:** Audits `G1`/`G2` temporal dominance explicitly via dual-regime comparison; zero-grade (`G3=0`) exam-absence dropouts are analyzed as a separate error slice.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(student-mat.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** In EDA & regime benchmarking: `parent_edu_avg`, `alcohol_total = Dalc + Walc`, `log_absences = log1p(absences)`, `support_count`, `grade_trend = G2 - G1`, and `g1_g2_mean`. The exported pipeline accepts all **33 raw features + `subject`** so frontends require zero manual pre-calculation.
- **Validation Strategy:** Stratified train/test split on binned `G3` quantiles (80/20) + 5-fold `KFold` CV (`RMSE`, `MAE`, `R²`) + `RandomizedSearchCV` tuning.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_RMSE | CV_RMSE_Std | CV_R2 | Test_RMSE | Test_MAE | Test_R2 |
| --- | --- | --- | --- | --- | --- | --- |
| GradientBoosting | 1.4048 | 0.1447 | 0.8658 | 1.5186 | 0.9716 | 0.8493 |
| LightGBM | 1.4310 | 0.1475 | 0.8611 | 1.5764 | 1.0013 | 0.8376 |
| XGBoost | 1.4578 | 0.1747 | 0.8550 | 1.5538 | 0.9879 | 0.8422 |
| ElasticNet | 1.4933 | 0.1599 | 0.8489 | 1.6134 | 1.0074 | 0.8299 |
| Lasso | 1.4959 | 0.1625 | 0.8483 | 1.6108 | 1.0032 | 0.8304 |
| **RandomForest** | 1.4993 | 0.1394 | 0.8469 | 1.5634 | 0.9854 | 0.8403 |
| Ridge | 1.5246 | 0.1504 | 0.8423 | 1.6434 | 1.0561 | 0.8235 |
| LinearRegression | 1.5311 | 0.1489 | 0.8409 | 1.6454 | 1.0628 | 0.8231 |
| ExtraTrees | 1.5483 | 0.1645 | 0.8367 | 1.5442 | 0.9906 | 0.8442 |
| SVR (RBF) | 1.6035 | 0.1484 | 0.8259 | 1.6967 | 1.1058 | 0.8118 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_RMSE=1.4993`, `CV_RMSE_Std=0.1394`, `CV_R2=0.8469`, `Test_RMSE=1.5634`.

### Final Held-Out Test Metrics — `LightGBM (Tuned)`

- **RMSE**: `1.3832`
- **MAE**: `0.9323`
- **R2**: `0.8749`
- **CV_RMSE**: `1.4293`
- **Early_Warning_Best_R2**: `0.2383`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `G2` | `3.1864` |
| `absences` | `0.4772` |
| `subject` | `0.1586` |
| `G1` | `0.1243` |
| `age` | `0.0475` |
| `famrel` | `0.0341` |
| `activities` | `0.0126` |
| `traveltime` | `0.0104` |
| `studytime` | `0.0061` |
| `reason` | `0.006` |

---

## Visualizations Generated in Notebook

Open [`01-student-performance-prediction.ipynb`](./01-student-performance-prediction.ipynb) on GitHub to view all **`6` embedded high-DPI multi-panel figure blocks**:

- Final grade `G3` distribution by subject & pass cutoff
- `G2` vs `G3` progression colored by past failures
- Zero-grade dropout rate by prior failures
- Study-time / higher-ed / failures / alcohol bivariate box & violin plots
- Full numeric correlation matrix + Mann-Whitney U / Kruskal-Wallis tests
- Early-Warning vs Full-Term `R²` & `RMSE` benchmark bars
- Actual-vs-Predicted, residuals, histogram, normal Q-Q plot & top-15 permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `school` | `category` | `GP`, `MS` |
| 2 | `sex` | `category` | `F`, `M` |
| 3 | `age` | `int` | min `15.0` · median `17.0` · max `22.0` |
| 4 | `address` | `category` | `R`, `U` |
| 5 | `famsize` | `category` | `GT3`, `LE3` |
| 6 | `Pstatus` | `category` | `A`, `T` |
| 7 | `Medu` | `int` | min `0.0` · median `3.0` · max `4.0` |
| 8 | `Fedu` | `int` | min `0.0` · median `2.0` · max `4.0` |
| 9 | `Mjob` | `category` | `at_home`, `health`, `other`, `services`, `teacher` |
| 10 | `Fjob` | `category` | `at_home`, `health`, `other`, `services`, `teacher` |
| 11 | `reason` | `category` | `course`, `home`, `other`, `reputation` |
| 12 | `guardian` | `category` | `father`, `mother`, `other` |
| 13 | `traveltime` | `int` | min `1.0` · median `1.0` · max `4.0` |
| 14 | `studytime` | `int` | min `1.0` · median `2.0` · max `4.0` |
| 15 | `failures` | `int` | min `0.0` · median `0.0` · max `3.0` |
| 16 | `schoolsup` | `category` | `no`, `yes` |
| 17 | `famsup` | `category` | `no`, `yes` |
| 18 | `paid` | `category` | `no`, `yes` |
| 19 | `activities` | `category` | `no`, `yes` |
| 20 | `nursery` | `category` | `no`, `yes` |
| 21 | `higher` | `category` | `no`, `yes` |
| 22 | `internet` | `category` | `no`, `yes` |
| 23 | `romantic` | `category` | `no`, `yes` |
| 24 | `famrel` | `int` | min `1.0` · median `4.0` · max `5.0` |
| 25 | `freetime` | `int` | min `1.0` · median `3.0` · max `5.0` |
| 26 | `goout` | `int` | min `1.0` · median `3.0` · max `5.0` |
| 27 | `Dalc` | `int` | min `1.0` · median `1.0` · max `5.0` |
| 28 | `Walc` | `int` | min `1.0` · median `2.0` · max `5.0` |
| 29 | `health` | `int` | min `1.0` · median `4.0` · max `5.0` |
| 30 | `absences` | `int` | min `0.0` · median `2.0` · max `75.0` |
| 31 | `G1` | `int` | min `0.0` · median `11.0` · max `19.0` |
| 32 | `G2` | `int` | min `0.0` · median `11.0` · max `19.0` |
| 33 | `subject` | `category` | `Math`, `Portuguese` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 01-student-performance-prediction
jupyter notebook 01-student-performance-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 01-student-performance-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "school": "GP",
  "sex": "M",
  "age": 17,
  "address": "U",
  "famsize": "GT3",
  "Pstatus": "T",
  "Medu": 3,
  "Fedu": 2,
  "Mjob": "services",
  "Fjob": "services",
  "reason": "course",
  "guardian": "mother",
  "traveltime": 1,
  "studytime": 1,
  "failures": 3,
  "schoolsup": "no",
  "famsup": "yes",
  "paid": "yes",
  "activities": "yes",
  "nursery": "yes",
  "higher": "yes",
  "internet": "yes",
  "romantic": "no",
  "famrel": 5,
  "freetime": 5,
  "goout": 5,
  "Dalc": 2,
  "Walc": 4,
  "health": 5,
  "absences": 2,
  "G1": 8,
  "G2": 8,
  "subject": "Portuguese"
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "predicted_G3": 7.67,
  "actual_G3": 7.0
}
```

---

## Key Insights & Takeaways

- `G2` carries the dominant forecasting signal in the full-term regime, while `failures`, `higher`, `absences`, and `subject` remain statistically significant in early-warning screening.
- Zero-grade final exam absences create a left-tail discontinuity that accounts for the largest absolute residuals.

---

## Limitations & Future Work

- Cohort comes from two Portuguese secondary schools (2005–2006) and may not generalize directly to other curricula or grading scales.
- Extreme `G3=0` dropout cases require dedicated binary dropout-risk modeling alongside grade regression.

---

## Project Structure

```text
01-student-performance-prediction/
├── 01-student-performance-prediction.ipynb                   # Executed notebook (19 cells, 6 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (student-mat.csv, student-por.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (59.7 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
