[← Back to Main Portfolio README](../README.md)

# Precision Agriculture Crop Recommendation

![Domain](https://img.shields.io/badge/Domain-Agriculture_%2F_AgTech-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Multiclass_Classification_%2822_crops%29-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-GaussianNB-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-3.4_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Precision-agriculture **22-class recommender** (`2,200` perfectly balanced soil & climate records) predicting optimal crop species and returning **Top-3 probability-ranked recommendations**.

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

Data-driven crop selection matches soil NPK chemistry and local rainfall/humidity to maximize farm yield and reduce fertilizer waste.

**Headline Test Result:** `Macro-F1 = 0.9954` using **`GaussianNB`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | Precision Agriculture Soil & Climate Dataset (crop_recommendation.csv) |
| **Local File(s)** | `data/crop_recommendation.csv` (144.4 KB) |
| **Raw Dimensions** | `2,200` rows × `8` columns |
| **Cleaned Dimensions** | `2,200` rows |
| **Target Column** | `label` — 22 crop species (100 samples each, balanced) |

**Data Leakage & Quality Controls:** Zero nulls, zero duplicates, exact 100 samples per class × 22 crops; scaling fits strictly inside CV folds.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(crop_recommendation.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(9 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 7 agro-climatic features (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`) benchmarked across 9 classifiers including **`GaussianNB`**, `RandomForest`, `ExtraTrees`, `SVC`, `XGBoost`, and `LightGBM`.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV (`Accuracy`, `Macro-F1`).

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Acc | CV_Macro_F1 | Test_Acc | Test_Macro_F1 |
| --- | --- | --- | --- | --- |
| GaussianNB | 0.9949 | 0.9949 | 0.9955 | 0.9954 |
| **RandomForest** | 0.9938 | 0.9937 | 0.9955 | 0.9955 |
| LightGBM | 0.9926 | 0.9926 | 0.9886 | 0.9886 |
| ExtraTrees | 0.9926 | 0.9926 | 0.9955 | 0.9955 |
| XGBoost | 0.9909 | 0.9909 | 0.9886 | 0.9883 |
| DecisionTree | 0.9841 | 0.9841 | 0.9818 | 0.9817 |
| SVC (RBF) | 0.9812 | 0.9810 | 0.9909 | 0.9909 |
| LogisticRegression | 0.9727 | 0.9724 | 0.9750 | 0.9749 |
| KNN | 0.9682 | 0.9680 | 0.9818 | 0.9816 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Acc=0.9938`, `CV_Macro_F1=0.9937`, `Test_Acc=0.9955`, `Test_Macro_F1=0.9955`.

### Final Held-Out Test Metrics — `GaussianNB`

- **Accuracy**: `0.9955`
- **Macro_F1**: `0.9954`
- **Misclassified_of_440**: `2`

---

## Visualizations Generated in Notebook

Open [`20-crop-recommendation-system.ipynb`](./20-crop-recommendation-system.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- **Normalized 22×7 Agro-Climatic Fingerprint Heatmap** (showing each crop's exact soil/weather niche)
- 5-fold CV Macro-F1 benchmark (9 classifiers)
- **Full 22×22 Confusion Matrix** pinpointing rare overlaps

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `N` | `float` | min `0.0` · median `37.0` · max `140.0` |
| 2 | `P` | `float` | min `5.0` · median `51.0` · max `145.0` |
| 3 | `K` | `float` | min `5.0` · median `32.0` · max `205.0` |
| 4 | `temperature` | `float` | min `8.825674745` · median `25.5986932` · max `43.67549305` |
| 5 | `humidity` | `float` | min `14.25803981` · median `80.473145665` · max `99.98187601` |
| 6 | `ph` | `float` | min `3.504752314` · median `6.42504527` · max `9.93509073` |
| 7 | `rainfall` | `float` | min `20.21126747` · median `94.86762427` · max `298.5601175` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 20-crop-recommendation-system
jupyter notebook 20-crop-recommendation-system.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 20-crop-recommendation-system.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "N": 13.0,
  "P": 23.0,
  "K": 6.0,
  "temperature": 23.96,
  "humidity": 90.26,
  "ph": 7.37,
  "rainfall": 102.7
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "top_3_crops": {
    "orange": 1.0,
    "mothbeans": 0.0,
    "pigeonpeas": 0.0
  },
  "actual_crop": "orange"
}
```

---

## Key Insights & Takeaways

- **`GaussianNB` wins (`99.55%` accuracy, only 2 errors out of 440, `3.4 KB` model!)** — proving that probabilistic Bayesian models shine when per-class distributions are well-separated Gaussians!
- Only minor overlap occurs between closely matched humid-climate crops like `rice` and `jute`.

---

## Limitations & Future Work

- Synthetic/curated benchmark lacks soil texture, altitude, pest pressure, irrigation type, and market-price economics.

---

## Project Structure

```text
20-crop-recommendation-system/
├── 20-crop-recommendation-system.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (crop_recommendation.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (3.4 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
