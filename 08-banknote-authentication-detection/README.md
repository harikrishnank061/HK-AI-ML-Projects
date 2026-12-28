[← Back to Main Portfolio README](../README.md)

# Banknote Authentication Detection

![Domain](https://img.shields.io/badge/Domain-Security_%2F_Forensics-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-SVC_RBF_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-3.1_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Anti-counterfeiting forensic detector classifying **Genuine vs Counterfeit banknotes** (`1,372` raw → `1,348` deduplicated) from **Wavelet Transform** image statistics, featuring a **4-model 2D decision-boundary gallery**.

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

High-speed automated currency scanners need compact, near-zero-latency classifiers with razor-sharp separation between genuine prints and counterfeits.

**Headline Test Result:** `ROC-AUC = 1.0000 | F1 = 1.0000` using **`SVC RBF (Tuned)`** (executed across `12` notebook cells with `4` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Banknote Authentication |
| **Local File(s)** | `data/data_banknote_authentication.txt` (45.3 KB) |
| **Raw Dimensions** | `1,372` rows × `5` columns |
| **Cleaned Dimensions** | `1,348` rows |
| **Target Column** | `class` — 0 = Genuine Banknote, 1 = Counterfeit |

**Data Leakage & Quality Controls:** Removes exact duplicate wavelet rows before splitting so identical scans cannot straddle train and test sets.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(data_banknote_authentication.txt)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 4 continuous wavelet features (`variance`, `skewness`, `curtosis`, `entropy`) scaled inside `Pipeline`, comparing linear, probabilistic Bayesian, kernel, neural, and tree-ensemble decision geometries.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV + `GridSearchCV` tuning on top kernel/neural models.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Acc | CV_F1 | CV_ROC_AUC | Test_Acc | Test_F1 | Test_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- |
| SVC (RBF) | 0.9991 | 0.9990 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| MLPClassifier | 0.9991 | 0.9990 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| KNN | 0.9972 | 0.9969 | 0.9983 | 1.0000 | 1.0000 | 1.0000 |
| LogisticRegression | 0.9944 | 0.9939 | 0.9999 | 0.9852 | 0.9839 | 1.0000 |
| XGBoost | 0.9944 | 0.9939 | 0.9998 | 1.0000 | 1.0000 | 1.0000 |
| LightGBM | 0.9926 | 0.9919 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |
| GradientBoosting | 0.9926 | 0.9919 | 0.9998 | 1.0000 | 1.0000 | 1.0000 |
| **RandomForest** | 0.9917 | 0.9909 | 0.9997 | 0.9963 | 0.9959 | 1.0000 |
| DecisionTree | 0.9777 | 0.9755 | 0.9793 | 0.9963 | 0.9959 | 0.9959 |
| GaussianNB | 0.8414 | 0.8175 | 0.9426 | 0.8444 | 0.8333 | 0.9457 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Acc=0.9917`, `CV_F1=0.9909`, `CV_ROC_AUC=0.9997`, `Test_Acc=0.9963`.

### Final Held-Out Test Metrics — `SVC RBF (Tuned)`

- **Accuracy**: `1.0000`
- **Precision**: `1.0000`
- **Recall**: `1.0000`
- **F1**: `1.0000`
- **ROC_AUC**: `1.0000`
- **CV_F1**: `1.0000`

---

## Visualizations Generated in Notebook

Open [`08-banknote-authentication-detection.ipynb`](./08-banknote-authentication-detection.ipynb) on GitHub to view all **`4` embedded high-DPI multi-panel figure blocks**:

- Full 4×4 pairwise KDE-scatter geometry matrix
- Wavelet feature correlation heatmap
- **4-Panel 2D Decision Boundary Gallery** (`LogisticRegression`, `GaussianNB`, `SVC RBF`, `RandomForest`)
- 5-fold CV F1 benchmark across 10 classifiers
- Confusion matrix & ROC curve

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `variance` | `float` | min `-7.0421` · median `0.518735` · max `6.8248` |
| 2 | `skewness` | `float` | min `-13.7731` · median `2.33415` · max `12.9516` |
| 3 | `curtosis` | `float` | min `-5.2861` · median `0.605495` · max `17.9274` |
| 4 | `entropy` | `float` | min `-8.5482` · median `-0.57889` · max `2.4495` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 08-banknote-authentication-detection
jupyter notebook 08-banknote-authentication-detection.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 08-banknote-authentication-detection.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "variance": 5.1302,
  "skewness": 8.6703,
  "curtosis": -2.8913,
  "entropy": -1.5086
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_counterfeit": 0.00093,
  "label": "Genuine",
  "actual_label": "Genuine"
}
```

---

## Key Insights & Takeaways

- Nonlinear classifiers (`SVC RBF`, `MLP`, `KNN`, `RandomForest`, `XGBoost`) cleanly resolve the curved overlap boundary that defeats linear logistic regression.
- Even on deduplicated notes, the winning tuned `SVC (RBF)` model is only **`3.1 KB`** and achieves flawless test separation.

---

## Limitations & Future Work

- Wavelet statistics come from standardized optical bench scans; real-world ATM/mobile cameras introduce lighting noise, creases, and wear requiring adversarial robustness testing.

---

## Project Structure

```text
08-banknote-authentication-detection/
├── 08-banknote-authentication-detection.ipynb                   # Executed notebook (12 cells, 4 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (data_banknote_authentication.txt)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (3.1 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
