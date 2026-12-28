[← Back to Main Portfolio README](../README.md)

# Fetal Health Classification

![Domain](https://img.shields.io/badge/Domain-Healthcare_%2F_Obstetrics-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Multiclass_Classification_%283_classes%29-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-XGBoost_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-289.1_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Ingests the raw **UCI Cardiotocography Excel workbook (`CTG.xls`)**, removes expert-derived label leakage, and classifies fetal CTG traces into **3 imbalanced obstetric states**: `Normal` (`77.8%`), `Suspect` (`13.9%`), and `Pathological` (`8.3%`).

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

Automated CTG triage supports obstetric teams by flagging rare `Pathological` distress traces early rather than optimizing raw accuracy on the `Normal` majority.

**Headline Test Result:** `Macro-F1 = 0.8665` using **`XGBoost (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Cardiotocography (CTG.xls) |
| **Local File(s)** | `data/CTG.xls` (1703.0 KB) |
| **Raw Dimensions** | `2,129` rows × `46` columns |
| **Cleaned Dimensions** | `2,126` rows |
| **Target Column** | `fetal_health` — 0 = Normal, 1 = Suspect, 2 = Pathological |

**Data Leakage & Quality Controls:** Carefully parses sheet `'Data'` (`header=1`) for length-normalized rates (`AC.1`–`DP.1`) and **drops all morphologic pattern leakage flags** (`A`–`SUSP`, `CLASS`), leaving strictly `21` pure CTG signal measurements.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(CTG.xls)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** Excel multi-sheet parsing + length-normalized rate extraction + `SimpleImputer` + `StandardScaler` + `SMOTE` inside flat `imblearn.pipeline.Pipeline` benchmarked against class-weighted boosting and `RandomForest`.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV optimizing **`Macro-F1`** and auditing **`Pathological Recall`** + `RandomizedSearchCV`.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Macro_F1 | CV_ROC_OvR | Test_Acc | Test_Macro_F1 | Test_Weighted_F1 | Pathological_Recall | Test_ROC_OvR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.9259 | 0.9873 | 0.9390 | 0.8859 | 0.9372 | 0.9143 | 0.9811 |
| XGBoost | 0.9227 | 0.9882 | 0.9390 | 0.8840 | 0.9367 | 0.8571 | 0.9840 |
| GradientBoosting | 0.9225 | 0.9856 | 0.9390 | 0.8794 | 0.9371 | 0.8857 | 0.9596 |
| **SMOTE + RandomForest** | 0.9065 | 0.9860 | 0.9319 | 0.8751 | 0.9329 | 0.8857 | 0.9825 |
| **RandomForest** | 0.8959 | 0.9862 | 0.9319 | 0.8725 | 0.9283 | 0.8857 | 0.9825 |
| ExtraTrees | 0.8652 | 0.9796 | 0.9225 | 0.8436 | 0.9205 | 0.8000 | 0.9777 |
| SVC (RBF) | 0.8488 | 0.9785 | 0.8850 | 0.8267 | 0.8936 | 0.8571 | 0.9721 |
| KNN | 0.8311 | 0.9617 | 0.8944 | 0.7814 | 0.8882 | 0.6857 | 0.9632 |
| LogisticRegression | 0.7778 | 0.9626 | 0.8545 | 0.7793 | 0.8679 | 0.8571 | 0.9593 |
| GaussianNB | 0.7312 | 0.9102 | 0.8192 | 0.6730 | 0.8329 | 0.4571 | 0.8770 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Macro_F1=0.8959`, `CV_ROC_OvR=0.9862`, `Test_Acc=0.9319`, `Test_Macro_F1=0.8725`.

### Final Held-Out Test Metrics — `XGBoost (Tuned)`

- **Accuracy**: `0.9296`
- **Macro_F1**: `0.8665`
- **Weighted_F1**: `0.9266`
- **Pathological_Recall**: `0.8286`
- **ROC_AUC_OvR**: `0.9831`
- **CV_Macro_F1**: `0.9288`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `abnormal_short_term_variability` | `0.1434` |
| `percentage_of_time_with_abnormal_long_term_variability` | `0.0784` |
| `accelerations` | `0.0762` |
| `histogram_mean` | `0.0329` |
| `uterine_contractions` | `0.0287` |
| `histogram_mode` | `0.0103` |
| `mean_value_of_short_term_variability` | `0.0087` |
| `histogram_median` | `0.0086` |
| `histogram_number_of_peaks` | `0.0074` |
| `histogram_min` | `0.0017` |

---

## Visualizations Generated in Notebook

Open [`05-fetal-health-classification.ipynb`](./05-fetal-health-classification.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- 3-class imbalanced distribution chart
- Boxplots across abnormal short/long-term variability, accelerations, prolonged decelerations & histogram mean
- 21-feature CTG correlation heatmap
- 5-fold CV Macro-F1 benchmark across 10 models (incl. `SMOTE + RandomForest`)
- Raw + normalized 3×3 confusion matrix, **One-vs-Rest multiclass ROC curves** & Macro-F1 permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `baseline_value` | `float` | min `106.0` · median `133.0` · max `160.0` |
| 2 | `accelerations` | `float` | min `0.0` · median `0.0016299929327119789` · max `0.01928374655647383` |
| 3 | `fetal_movement` | `float` | min `0.0` · median `0.0` · max `0.48063380281690143` |
| 4 | `uterine_contractions` | `float` | min `0.0` · median `0.004481794123702539` · max `0.014925373134328358` |
| 5 | `light_decelerations` | `float` | min `0.0` · median `0.0` · max `0.015384615384615385` |
| 6 | `severe_decelerations` | `float` | min `0.0` · median `0.0` · max `0.0013531799729364006` |
| 7 | `prolongued_decelerations` | `float` | min `0.0` · median `0.0` · max `0.0053475935828877` |
| 8 | `abnormal_short_term_variability` | `float` | min `12.0` · median `49.0` · max `87.0` |
| 9 | `mean_value_of_short_term_variability` | `float` | min `0.2` · median `1.2` · max `7.0` |
| 10 | `percentage_of_time_with_abnormal_long_term_variability` | `float` | min `0.0` · median `0.0` · max `91.0` |
| 11 | `mean_value_of_long_term_variability` | `float` | min `0.0` · median `7.4` · max `50.7` |
| 12 | `histogram_width` | `float` | min `3.0` · median `67.5` · max `180.0` |
| 13 | `histogram_min` | `float` | min `50.0` · median `93.0` · max `159.0` |
| 14 | `histogram_max` | `float` | min `122.0` · median `162.0` · max `238.0` |
| 15 | `histogram_number_of_peaks` | `float` | min `0.0` · median `3.0` · max `18.0` |
| 16 | `histogram_number_of_zeroes` | `float` | min `0.0` · median `0.0` · max `10.0` |
| 17 | `histogram_mode` | `float` | min `60.0` · median `139.0` · max `187.0` |
| 18 | `histogram_mean` | `float` | min `73.0` · median `136.0` · max `182.0` |
| 19 | `histogram_median` | `float` | min `77.0` · median `139.0` · max `186.0` |
| 20 | `histogram_variance` | `float` | min `0.0` · median `7.0` · max `269.0` |
| 21 | `histogram_tendency` | `float` | min `-1.0` · median `0.0` · max `1.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 05-fetal-health-classification
jupyter notebook 05-fetal-health-classification.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 05-fetal-health-classification.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "baseline_value": 132.0,
  "accelerations": 0.005050505050505051,
  "fetal_movement": 0.0,
  "uterine_contractions": 0.0016835016835016834,
  "light_decelerations": 0.0025252525252525255,
  "severe_decelerations": 0.0,
  "prolongued_decelerations": 0.0,
  "abnormal_short_term_variability": 25.0,
  "mean_value_of_short_term_variability": 1.5,
  "percentage_of_time_with_abnormal_long_term_variability": 0.0,
  "mean_value_of_long_term_variability": 11.0,
  "histogram_width": 92.0,
  "histogram_min": 76.0,
  "histogram_max": 168.0,
  "histogram_number_of_peaks": 4.0,
  "histogram_number_of_zeroes": 2.0,
  "histogram_mode": 141.0,
  "histogram_mean": 138.0,
  "histogram_median": 140.0,
  "histogram_variance": 16.0,
  "histogram_tendency": 1.0
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "predicted_label": "Normal",
  "probabilities": {
    "Normal": 0.9998,
    "Suspect": 0.0002,
    "Pathological": 0.0
  },
  "actual_label": "Normal"
}
```

---

## Key Insights & Takeaways

- Boosting ensembles (`XGBoost`, `LightGBM`) and `RandomForest` excel on the 21 pure CTG waveform features, with strong One-vs-Rest AUC.
- Abnormal short-term variability (`ASTV`), abnormal long-term variability (`ALTV`), and prolonged decelerations cleanly isolate distressed traces.

---

## Limitations & Future Work

- `Suspect` traces sit on a subjective obstetric borderline between `Normal` and `Pathological`, driving most cross-class confusions.
- Not clinically certified; intended solely as a research and portfolio showcase.

---

## Project Structure

```text
05-fetal-health-classification/
├── 05-fetal-health-classification.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (CTG.xls)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (289.1 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
