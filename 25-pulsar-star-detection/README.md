[← Back to Main Portfolio README](../README.md)

# Pulsar Star Detection (HTRU2)

![Domain](https://img.shields.io/badge/Domain-Astrophysics_%2F_Radio_Astronomy-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Imbalanced_Binary_Detection-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-XGBoost_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-33.7_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Radio-astronomy signal detector separating **real neutron-star pulsars (`9.16%`)** from radio-frequency interference (`RFI`) across **`17,898` HTRU2 survey candidates**, upgraded with **6 signal-morphology ratio features** (8 raw → **14 features**) and 10 classifiers!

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

Modern radio telescopes generate millions of candidate signals per survey; astronomers need ultra-high precision-recall filtering to confirm rare pulsars without drowning in terrestrial RFI.

**Headline Test Result:** `PR-AUC = 0.9329 | ROC-AUC = 0.9784` using **`XGBoost (Tuned)`** (executed across `12` notebook cells with `3` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — HTRU2 Pulsar Survey |
| **Local File(s)** | `data/HTRU_2.csv` (1689.6 KB) |
| **Raw Dimensions** | `17,898` rows × `9` columns |
| **Cleaned Dimensions** | `17,898` rows |
| **Target Column** | `is_pulsar` — 0 = RFI / Noise, 1 = Real Pulsar Star (9.16% positive) |

**Data Leakage & Quality Controls:** Zero missing values; standard scaling fits strictly inside CV folds before evaluating held-out candidates.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(HTRU_2.csv)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 6 morphology features (`ip_cv`, `dm_cv`, `ip_dm_mean_ratio`, `ip_skew_kurt_diff`, `dm_skew_kurt_diff`, `ip_kurt_x_std`) automated in `predict.py`!
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV (`PR-AUC`, `ROC-AUC`, `F1`) + **Raw-vs-Engineered ablation** + `RandomizedSearchCV`.

### Engineered Features
- `ip_cv = ip_std / (|ip_mean| + 1)`
- `dm_cv = dm_std / (|dm_mean| + 1)`
- `ip_dm_mean_ratio = ip_mean / (|dm_mean| + 1)`
- `ip_skew_kurt_diff = ip_skewness - ip_kurtosis`
- `dm_skew_kurt_diff = dm_skewness - dm_kurtosis`
- `ip_kurt_x_std = ip_kurtosis * ip_std`

### Feature Engineering Ablation Study (`Raw` vs `Engineered`)

| Model | Features | CV_PR_AUC | Test_PR_AUC | Test_ROC_AUC |
| --- | --- | --- | --- | --- |
| **RandomForest** | Raw (8) | 0.9270 | 0.9262 | 0.9721 |
| **RandomForest** | Engineered (14) | 0.9229 | 0.9353 | 0.9781 |
| XGBoost | Raw (8) | 0.9322 | 0.9309 | 0.9768 |
| XGBoost | Engineered (14) | 0.9311 | 0.9338 | 0.9780 |

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_PR_AUC | CV_ROC_AUC | CV_F1 | Test_Acc | Test_Prec | Test_Recall | Test_F1 | Test_PR_AUC | Test_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLPClassifier | 0.9326 | 0.9821 | 0.8831 | 0.9782 | 0.9167 | 0.8384 | 0.8758 | 0.9322 | 0.9766 |
| XGBoost | 0.9325 | 0.9799 | 0.8897 | 0.9810 | 0.9194 | 0.8689 | 0.8934 | 0.9334 | 0.9784 |
| LightGBM | 0.9274 | 0.9793 | 0.8897 | 0.9816 | 0.9281 | 0.8659 | 0.8959 | 0.9327 | 0.9763 |
| ExtraTrees | 0.9266 | 0.9772 | 0.8782 | 0.9813 | 0.9454 | 0.8445 | 0.8921 | 0.9299 | 0.9713 |
| Calibrated LinearSVC | 0.9249 | 0.9783 | 0.8781 | 0.9799 | 0.9476 | 0.8262 | 0.8827 | 0.9339 | 0.9746 |
| LogisticRegression | 0.9244 | 0.9776 | 0.8795 | 0.9810 | 0.9483 | 0.8384 | 0.8900 | 0.9333 | 0.9735 |
| **RandomForest** | 0.9244 | 0.9744 | 0.8855 | 0.9810 | 0.9194 | 0.8689 | 0.8934 | 0.9344 | 0.9766 |
| GradientBoosting | 0.9133 | 0.9762 | 0.8746 | 0.9799 | 0.9103 | 0.8659 | 0.8875 | 0.9104 | 0.9773 |
| KNN | 0.8900 | 0.9540 | 0.8766 | 0.9802 | 0.9213 | 0.8567 | 0.8878 | 0.9102 | 0.9552 |
| GaussianNB | 0.8384 | 0.9555 | 0.7428 | 0.9441 | 0.6448 | 0.8689 | 0.7403 | 0.8379 | 0.9456 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_PR_AUC=0.9244`, `CV_ROC_AUC=0.9744`, `CV_F1=0.8855`, `Test_Acc=0.9810`.

### Final Held-Out Test Metrics — `XGBoost (Tuned)`

- **Accuracy**: `0.9813`
- **Precision**: `0.9117`
- **Recall**: `0.8811`
- **F1**: `0.8961`
- **PR_AUC**: `0.9329`
- **ROC_AUC**: `0.9784`
- **CV_PR_AUC**: `0.9326`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `ip_kurt_x_std` | `0.549` |
| `ip_kurtosis` | `0.0481` |
| `dm_std` | `0.0285` |
| `ip_skewness` | `0.0025` |
| `dm_cv` | `0.0019` |
| `dm_skew_kurt_diff` | `0.0016` |
| `ip_skew_kurt_diff` | `0.001` |
| `dm_kurtosis` | `0.0006` |
| `ip_cv` | `0.0002` |
| `dm_skewness` | `0.0001` |

---

## Visualizations Generated in Notebook

Open [`25-pulsar-star-detection.ipynb`](./25-pulsar-star-detection.ipynb) on GitHub to view all **`3` embedded high-DPI multi-panel figure blocks**:

- Pulse-profile excess kurtosis vs skewness scatter
- `ip_kurt_x_std` sharpness × spread KDE density
- Feature correlation heatmap
- 5-fold CV **PR-AUC** benchmark (10 models)
- Confusion matrix, PR curve, ROC curve & 14-feature permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `ip_mean` | `float` | min `5.8125` · median `115.078125` · max `192.6171875` |
| 2 | `ip_std` | `float` | min `24.77204176` · median `46.94747911` · max `98.77891067` |
| 3 | `ip_kurtosis` | `float` | min `-1.876011181` · median `0.22324002399999998` · max `8.069522046` |
| 4 | `ip_skewness` | `float` | min `-1.791885981` · median `0.19871040099999998` · max `68.10162173` |
| 5 | `dm_mean` | `float` | min `0.213210702` · median `2.801839465` · max `223.3921405` |
| 6 | `dm_std` | `float` | min `7.370432165` · median `18.461315589999998` · max `110.6422106` |
| 7 | `dm_kurtosis` | `float` | min `-3.139269611` · median `8.433514689` · max `34.53984419` |
| 8 | `dm_skewness` | `float` | min `-1.976975603` · median `83.06455613` · max `1191.000837` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 25-pulsar-star-detection
jupyter notebook 25-pulsar-star-detection.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 25-pulsar-star-detection.ipynb
```

---

## Deploying / Loading the Exported Model

```python
# Option A (Recommended for Frontends / APIs): Automatic feature engineering via predict.py
from predict import predict_raw

payload = {
  "ip_mean": 135.75,
  "ip_std": 44.2327,
  "ip_kurtosis": -0.0188,
  "ip_skewness": 0.2274,
  "dm_mean": 2.4189,
  "dm_std": 13.725,
  "dm_kurtosis": 9.4362,
  "dm_skewness": 123.4651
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
  "probability_pulsar": 0.0013,
  "label": "RFI / Noise",
  "threshold": 0.44,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- `ip_kurtosis` and engineered signal contrast features provide razor-sharp separation between periodic neutron stars and broadband RFI.
- Tuned gradient boosting delivers strong discovery recall with low false-alarm burden.

---

## Limitations & Future Work

- Binary labels come from human-verified HTRU2 South candidates; very faint or millisecond pulsars near the noise floor remain hardest to detect.

---

## Project Structure

```text
25-pulsar-star-detection/
├── 25-pulsar-star-detection.ipynb                   # Executed notebook (12 cells, 3 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── predict.py                     # Raw-input wrapper computing engineered features
├── data/                          # Local public dataset (HTRU_2.csv)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (33.7 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
