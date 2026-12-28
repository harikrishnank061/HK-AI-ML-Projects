[← Back to Main Portfolio README](../README.md)

# Wine Quality Prediction (Red & White)

![Domain](https://img.shields.io/badge/Domain-Food_Science_%2F_Enology-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Multiclass_Classification_%283_tiers%29-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LightGBM_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-712.3_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Combined **Red (`1,599`) + White (`4,898`) UCI Wine Quality** multiclass classifier predicting 3 sommelier tiers (`Low <=4`, `Standard 5–6`, `Premium >=7`) after deduplicating exact lab replicates.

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

Winemakers use routine lab chemistry (`alcohol`, `volatile acidity`, `sulphates`, `density`, `pH`) to screen batches early before costly expert sensory panels.

**Headline Test Result:** `Macro-F1 = 0.5508` using **`LightGBM (Tuned)`** (executed across `12` notebook cells with `4` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Wine Quality (Red + White) |
| **Local File(s)** | `data/winequality-red.csv` (82.2 KB), `data/winequality-white.csv` (258.2 KB) |
| **Raw Dimensions** | `6,497` rows × `13` columns |
| **Cleaned Dimensions** | `5,320` rows |
| **Target Column** | `quality_tier` — 0=Low (<=4), 1=Standard (5-6), 2=Premium (>=7) |

**Data Leakage & Quality Controls:** Deduplicates exact physicochemical duplicates across combined red/white tables before stratified splitting.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(winequality-red.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(9 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** Merges both varietals with a `wine_type` categorical feature + standardized 11 lab metrics across 9 classifiers.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV optimizing **`ROC-AUC OvR`** and auditing **`Macro-F1`** + `RandomizedSearchCV`.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Macro_F1 | CV_ROC_OvR | Test_Acc | Test_Macro_F1 | Test_Weighted_F1 | Test_ROC_OvR |
| --- | --- | --- | --- | --- | --- | --- |
| **RandomForest** | 0.4813 | 0.8363 | 0.7979 | 0.4770 | 0.7708 | 0.8160 |
| ExtraTrees | 0.5196 | 0.8304 | 0.7829 | 0.4946 | 0.7682 | 0.8148 |
| GradientBoosting | 0.5082 | 0.8225 | 0.7791 | 0.5034 | 0.7535 | 0.7929 |
| XGBoost | 0.4949 | 0.8215 | 0.7923 | 0.4940 | 0.7645 | 0.8103 |
| LightGBM | 0.5650 | 0.8181 | 0.7481 | 0.5754 | 0.7571 | 0.8109 |
| SVC (RBF) | 0.5178 | 0.8162 | 0.6100 | 0.4916 | 0.6490 | 0.7961 |
| KNN | 0.4721 | 0.7933 | 0.7876 | 0.4712 | 0.7586 | 0.7640 |
| LogisticRegression | 0.4584 | 0.7756 | 0.5404 | 0.4546 | 0.5848 | 0.7915 |
| GaussianNB | 0.4738 | 0.7214 | 0.6466 | 0.4860 | 0.6712 | 0.7092 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Macro_F1=0.4813`, `CV_ROC_OvR=0.8363`, `Test_Acc=0.7979`, `Test_Macro_F1=0.4770`.

### Final Held-Out Test Metrics — `LightGBM (Tuned)`

- **Accuracy**: `0.7444`
- **Macro_F1**: `0.5508`
- **Weighted_F1**: `0.7520`
- **ROC_AUC_OvR**: `0.8075`
- **CV_ROC_OvR**: `0.8210`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `alcohol` | `0.0827` |
| `free sulfur dioxide` | `0.0641` |
| `volatile acidity` | `0.0404` |
| `total sulfur dioxide` | `0.0325` |
| `sulphates` | `0.0285` |
| `chlorides` | `0.021` |
| `pH` | `0.0163` |
| `residual sugar` | `0.0163` |
| `density` | `0.0161` |
| `citric acid` | `0.016` |

---

## Visualizations Generated in Notebook

Open [`16-wine-quality-prediction.ipynb`](./16-wine-quality-prediction.ipynb) on GitHub to view all **`4` embedded high-DPI multi-panel figure blocks**:

- Sensory quality histogram (Red vs White)
- Boxplots of `alcohol`, `volatile acidity`, `density`, and `citric acid` by quality tier & varietal
- `alcohol` vs `volatile acidity` separation scatter
- 12-feature correlation matrix
- 5-fold CV OvR ROC-AUC benchmark, normalized 3×3 confusion matrix, **One-vs-Rest ROC curves** & permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `fixed acidity` | `float` | min `3.8` · median `7.0` · max `15.9` |
| 2 | `volatile acidity` | `float` | min `0.08` · median `0.3` · max `1.58` |
| 3 | `citric acid` | `float` | min `0.0` · median `0.31` · max `1.66` |
| 4 | `residual sugar` | `float` | min `0.6` · median `2.7` · max `65.8` |
| 5 | `chlorides` | `float` | min `0.009` · median `0.047` · max `0.611` |
| 6 | `free sulfur dioxide` | `float` | min `1.0` · median `28.0` · max `289.0` |
| 7 | `total sulfur dioxide` | `float` | min `6.0` · median `116.0` · max `440.0` |
| 8 | `density` | `float` | min `0.98711` · median `0.99465` · max `1.03898` |
| 9 | `pH` | `float` | min `2.72` · median `3.21` · max `4.01` |
| 10 | `sulphates` | `float` | min `0.22` · median `0.51` · max `2.0` |
| 11 | `alcohol` | `float` | min `8.0` · median `10.4` · max `14.9` |
| 12 | `wine_type` | `category` | `red`, `white` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 16-wine-quality-prediction
jupyter notebook 16-wine-quality-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 16-wine-quality-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "fixed acidity": 7.1,
  "volatile acidity": 0.25,
  "citric acid": 0.39,
  "residual sugar": 2.1,
  "chlorides": 0.036,
  "free sulfur dioxide": 30.0,
  "total sulfur dioxide": 124.0,
  "density": 0.9908,
  "pH": 3.28,
  "sulphates": 0.43,
  "alcohol": 12.2,
  "wine_type": "white"
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "predicted_tier": "Premium (>=7)",
  "probabilities": {
    "Low (<=4)": 0.001,
    "Standard (5-6)": 0.4081,
    "Premium (>=7)": 0.591
  },
  "actual_tier": "Premium (>=7)"
}
```

---

## Key Insights & Takeaways

- `alcohol`, `volatile acidity`, and `density` drive the strongest quality signal across both red and white wines.
- Sensory labels are inherently noisy/ordinal, making `ROC-AUC OvR > 0.80` a realistic ceiling without grape/terroir features.

---

## Limitations & Future Work

- Severe class concentration around grades `5–6` limits `Low` tier recall; ordinal regression or vintage/region metadata could improve tail grading.

---

## Project Structure

```text
16-wine-quality-prediction/
├── 16-wine-quality-prediction.ipynb                   # Executed notebook (12 cells, 4 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (winequality-red.csv, winequality-white.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (712.3 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
