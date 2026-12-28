[← Back to Main Portfolio README](../README.md)

# Breast Cancer Diagnosis

![Domain](https://img.shields.io/badge/Domain-Healthcare_%2F_Oncology-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LogisticRegression_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-2.1_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Oncology cytology classifier distinguishing **Malignant (`M=1`) vs Benign (`B=0`)** tumors across `569` digitized fine-needle aspirate (FNA) biopsy cases and `30` nuclear morphology features (`mean`, `se`, `worst` statistics).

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

Automated cytology screening prioritizes suspicious biopsies for rapid pathology review while minimizing missed malignancies (False Negatives).

**Headline Test Result:** `ROC-AUC = 0.9960 | F1 = 0.9639` using **`LogisticRegression (Tuned)`** (executed across `12` notebook cells with `5` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Breast Cancer Wisconsin (Diagnostic) |
| **Local File(s)** | `data/wdbc.data` (121.2 KB) |
| **Raw Dimensions** | `569` rows × `32` columns |
| **Cleaned Dimensions** | `569` rows |
| **Target Column** | `target` — 0 = Benign, 1 = Malignant |

**Data Leakage & Quality Controls:** Drops the non-predictive patient `id` identifier before training; checks exact duplicate feature vectors and runs all scaling strictly inside CV pipelines.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(wdbc.data)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** All 30 standardized nuclear geometry features (`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave_points`, `symmetry`, `fractal_dimension` × 3 aggregations), paired with **PCA dimensionality compression analysis** quantifying severe collinearity.
- **Validation Strategy:** Stratified 80/20 split + 5-fold `StratifiedKFold` CV across 10 model families (`LogisticRegression`, `GaussianNB`, `KNN`, `SVC`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `MLPClassifier`) + `GridSearchCV`.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_F1 | CV_Recall | Test_Acc | Test_Prec | Test_Recall | Test_F1 | Test_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.9958 | 0.9640 | 0.9529 | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 |
| SVC (RBF) | 0.9955 | 0.9608 | 0.9471 | 0.9825 | 1.0000 | 0.9524 | 0.9756 | 0.9947 |
| LightGBM | 0.9945 | 0.9579 | 0.9471 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9954 |
| MLPClassifier | 0.9944 | 0.9587 | 0.9588 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9921 |
| XGBoost | 0.9932 | 0.9614 | 0.9529 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9947 |
| ExtraTrees | 0.9917 | 0.9578 | 0.9412 | 0.9825 | 1.0000 | 0.9524 | 0.9756 | 0.9987 |
| GradientBoosting | 0.9900 | 0.9523 | 0.9412 | 0.9649 | 1.0000 | 0.9048 | 0.9500 | 0.9944 |
| **RandomForest** | 0.9883 | 0.9461 | 0.9353 | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9944 |
| KNN | 0.9875 | 0.9605 | 0.9353 | 0.9561 | 0.9744 | 0.9048 | 0.9383 | 0.9835 |
| GaussianNB | 0.9870 | 0.9170 | 0.9118 | 0.9211 | 0.9231 | 0.8571 | 0.8889 | 0.9891 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.9883`, `CV_F1=0.9461`, `CV_Recall=0.9353`, `Test_Acc=0.9737`.

### Final Held-Out Test Metrics — `LogisticRegression (Tuned)`

- **Accuracy**: `0.9737`
- **Precision**: `0.9756`
- **Recall**: `0.9524`
- **F1**: `0.9639`
- **ROC_AUC**: `0.9960`
- **PR_AUC**: `0.9943`
- **CV_ROC_AUC**: `0.9958`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `symmetry_worst` | `0.0102` |
| `texture_worst` | `0.00971` |
| `concavity_worst` | `0.00796` |
| `concave_points_mean` | `0.00324` |
| `concave_points_worst` | `0.0032` |
| `concavity_mean` | `0.00294` |
| `radius_worst` | `0.0023` |
| `area_worst` | `0.00181` |
| `perimeter_worst` | `0.00164` |
| `texture_se` | `0.0014` |

---

## Visualizations Generated in Notebook

Open [`03-breast-cancer-diagnosis.ipynb`](./03-breast-cancer-diagnosis.ipynb) on GitHub to view all **`5` embedded high-DPI multi-panel figure blocks**:

- Diagnosis class donut chart & KDE separation across top morphology traits
- Multicollinearity correlation heatmap of the 10 nuclear `mean` features
- **PCA cumulative explained variance curve** & 2D tumor projection scatter
- 5-fold CV ROC-AUC benchmark across 10 classifier families
- Confusion matrix at oncology screening threshold (`0.35`), ROC + PR curves, **learning curve** (bias-variance audit) & top-15 permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `radius_mean` | `float` | min `6.981` · median `13.37` · max `28.11` |
| 2 | `texture_mean` | `float` | min `9.71` · median `18.84` · max `39.28` |
| 3 | `perimeter_mean` | `float` | min `43.79` · median `86.24` · max `188.5` |
| 4 | `area_mean` | `float` | min `143.5` · median `551.1` · max `2501.0` |
| 5 | `smoothness_mean` | `float` | min `0.05263` · median `0.09587` · max `0.1634` |
| 6 | `compactness_mean` | `float` | min `0.01938` · median `0.09263` · max `0.3454` |
| 7 | `concavity_mean` | `float` | min `0.0` · median `0.06154` · max `0.4268` |
| 8 | `concave_points_mean` | `float` | min `0.0` · median `0.0335` · max `0.2012` |
| 9 | `symmetry_mean` | `float` | min `0.106` · median `0.1792` · max `0.304` |
| 10 | `fractal_dimension_mean` | `float` | min `0.04996` · median `0.06154` · max `0.09744` |
| 11 | `radius_se` | `float` | min `0.1115` · median `0.3242` · max `2.873` |
| 12 | `texture_se` | `float` | min `0.3602` · median `1.108` · max `4.885` |
| 13 | `perimeter_se` | `float` | min `0.757` · median `2.287` · max `21.98` |
| 14 | `area_se` | `float` | min `6.802` · median `24.53` · max `542.2` |
| 15 | `smoothness_se` | `float` | min `0.001713` · median `0.00638` · max `0.03113` |
| 16 | `compactness_se` | `float` | min `0.002252` · median `0.02045` · max `0.1354` |
| 17 | `concavity_se` | `float` | min `0.0` · median `0.02589` · max `0.396` |
| 18 | `concave_points_se` | `float` | min `0.0` · median `0.01093` · max `0.05279` |
| 19 | `symmetry_se` | `float` | min `0.007882` · median `0.01873` · max `0.07895` |
| 20 | `fractal_dimension_se` | `float` | min `0.0008948` · median `0.003187` · max `0.02984` |
| 21 | `radius_worst` | `float` | min `7.93` · median `14.97` · max `36.04` |
| 22 | `texture_worst` | `float` | min `12.02` · median `25.41` · max `49.54` |
| 23 | `perimeter_worst` | `float` | min `50.41` · median `97.66` · max `251.2` |
| 24 | `area_worst` | `float` | min `185.2` · median `686.5` · max `4254.0` |
| 25 | `smoothness_worst` | `float` | min `0.07117` · median `0.1313` · max `0.2226` |
| 26 | `compactness_worst` | `float` | min `0.02729` · median `0.2119` · max `1.058` |
| 27 | `concavity_worst` | `float` | min `0.0` · median `0.2267` · max `1.252` |
| 28 | `concave_points_worst` | `float` | min `0.0` · median `0.09993` · max `0.291` |
| 29 | `symmetry_worst` | `float` | min `0.1565` · median `0.2822` · max `0.6638` |
| 30 | `fractal_dimension_worst` | `float` | min `0.05504` · median `0.08004` · max `0.2075` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 03-breast-cancer-diagnosis
jupyter notebook 03-breast-cancer-diagnosis.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 03-breast-cancer-diagnosis.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "radius_mean": 11.41,
  "texture_mean": 10.82,
  "perimeter_mean": 73.34,
  "area_mean": 403.3,
  "smoothness_mean": 0.09373,
  "compactness_mean": 0.06685,
  "concavity_mean": 0.03512,
  "concave_points_mean": 0.02623,
  "symmetry_mean": 0.1667,
  "fractal_dimension_mean": 0.06113,
  "radius_se": 0.1408,
  "texture_se": 0.4607,
  "perimeter_se": 1.103,
  "area_se": 10.5,
  "smoothness_se": 0.00604,
  "compactness_se": 0.01529,
  "concavity_se": 0.01514,
  "concave_points_se": 0.00646,
  "symmetry_se": 0.01344,
  "fractal_dimension_se": 0.00221,
  "radius_worst": 12.82,
  "texture_worst": 15.97,
  "perimeter_worst": 83.74,
  "area_worst": 510.5,
  "smoothness_worst": 0.1548,
  "compactness_worst": 0.239,
  "concavity_worst": 0.2102,
  "concave_points_worst": 0.08958,
  "symmetry_worst": 0.3016,
  "fractal_dimension_worst": 0.08523
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_malignant": 0.0004,
  "predicted_class": 0,
  "threshold": 0.35,
  "actual_class": 0
}
```

---

## Key Insights & Takeaways

- Severe multicollinearity (`r > 0.98` across `radius`/`perimeter`/`area`) lets ~10 principal components capture 95% of variance, explaining why L2-regularized `LogisticRegression` excels.
- Screening threshold (`0.35`) balances ultra-high malignant recall with very strong precision.

---

## Limitations & Future Work

- Features are derived from digitized FNA microscopy images; real-world deployment would require raw image-segmentation pipelines and multi-hospital calibration.
- Educational ML portfolio project, not for clinical diagnosis.

---

## Project Structure

```text
03-breast-cancer-diagnosis/
├── 03-breast-cancer-diagnosis.ipynb                   # Executed notebook (12 cells, 5 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (wdbc.data)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (2.1 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
