[← Back to Main Portfolio README](../README.md)

# Heart Disease Prediction

![Domain](https://img.shields.io/badge/Domain-Healthcare_%2F_Cardiology-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary_Classification-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-LogisticRegression_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-2.3_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Clinical binary risk classifier predicting **coronary artery disease (CAD)** presence (`num > 0`) on the **UCI Cleveland Heart Disease cohort** (`303` patients, `13` diagnostic attributes). Built for medical screening workflows where **sensitivity (recall)** and **probability calibration** matter as much as accuracy.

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

Cardiovascular disease remains a leading global cause of mortality. Screening tools must produce trustworthy, well-calibrated risk probabilities and avoid false negatives that delay life-saving angiography.

**Headline Test Result:** `ROC-AUC = 0.9633 | F1 = 0.9180` using **`LogisticRegression (Tuned)`** (executed across `15` notebook cells with `5` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Heart Disease (Cleveland Clinic) |
| **Local File(s)** | `data/processed.cleveland.data` (18.0 KB) |
| **Raw Dimensions** | `303` rows × `14` columns |
| **Cleaned Dimensions** | `303` rows |
| **Target Column** | `target` — 0 = No Coronary Artery Disease, 1 = Disease Present (num > 0) |

**Data Leakage & Quality Controls:** Missing values encoded as `'?'` in `ca` (4 rows) and `thal` (2 rows) are converted to `NaN` and imputed **strictly inside** `ColumnTransformer` pipelines — never across the full dataset prior to splitting.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(processed.cleveland.data)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** One-hot encoding for nominal clinical codes (`cp`, `restecg`, `slope`, `thal`), median/mode imputation, and `StandardScaler` normalization bundled inside a single portable `Pipeline`.
- **Validation Strategy:** `RepeatedStratifiedKFold(5×3 = 15 folds)` to reduce variance on the small `n=303` cohort, followed by `GridSearchCV` tuning and threshold optimization.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_ROC_AUC | CV_ROC_Std | CV_F1 | Test_Acc | Test_Prec | Test_Recall | Test_F1 | Test_ROC_AUC | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression | 0.8933 | 0.0422 | 0.7985 | 0.8806 | 0.8286 | 0.9355 | 0.8788 | 0.9597 | 0.0828 |
| ExtraTrees | 0.8765 | 0.0511 | 0.7676 | 0.8657 | 0.8438 | 0.8710 | 0.8571 | 0.9471 | 0.1019 |
| SVC (RBF) | 0.8733 | 0.0453 | 0.7726 | 0.9254 | 0.8824 | 0.9677 | 0.9231 | 0.9651 | 0.0831 |
| **RandomForest** | 0.8717 | 0.0488 | 0.7582 | 0.8955 | 0.8529 | 0.9355 | 0.8923 | 0.9543 | 0.0961 |
| GaussianNB | 0.8686 | 0.0555 | 0.7408 | 0.7015 | 0.6222 | 0.9032 | 0.7368 | 0.8584 | 0.3058 |
| KNN | 0.8686 | 0.0440 | 0.7472 | 0.8806 | 0.8286 | 0.9355 | 0.8788 | 0.9731 | 0.0792 |
| GradientBoosting | 0.8643 | 0.0481 | 0.7641 | 0.9104 | 0.8788 | 0.9355 | 0.9062 | 0.9633 | 0.0827 |
| XGBoost | 0.8626 | 0.0475 | 0.7501 | 0.8657 | 0.8235 | 0.9032 | 0.8615 | 0.9427 | 0.0947 |
| LightGBM | 0.8566 | 0.0513 | 0.7413 | 0.8806 | 0.8966 | 0.8387 | 0.8667 | 0.9659 | 0.0803 |
| DecisionTree | 0.8104 | 0.0922 | 0.7292 | 0.7612 | 0.7273 | 0.7742 | 0.7500 | 0.8293 | 0.1762 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_ROC_AUC=0.8717`, `CV_ROC_Std=0.0488`, `CV_F1=0.7582`, `Test_Acc=0.8955`.

### Final Held-Out Test Metrics — `LogisticRegression (Tuned)`

- **Accuracy**: `0.9254`
- **Precision**: `0.9333`
- **Recall**: `0.9032`
- **F1**: `0.9180`
- **ROC_AUC**: `0.9633`
- **PR_AUC**: `0.9491`
- **Brier_Score**: `0.0940`
- **CV_ROC_AUC**: `0.8989`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `ca` | `0.0614` |
| `oldpeak` | `0.0228` |
| `cp` | `0.0222` |
| `exang` | `0.0217` |
| `thal` | `0.0141` |
| `sex` | `0.0124` |
| `thalach` | `0.0118` |
| `slope` | `0.0088` |
| `trestbps` | `0.0043` |
| `restecg` | `0.0017` |

---

## Visualizations Generated in Notebook

Open [`02-heart-disease-prediction.ipynb`](./02-heart-disease-prediction.ipynb) on GitHub to view all **`5` embedded high-DPI multi-panel figure blocks**:

- Angiographic severity grades (`num: 0–4`)
- Age density, max heart rate (`thalach`), ST depression (`oldpeak`) distributions
- CAD prevalence by chest-pain type (`cp`) and thalassemia result (`thal`)
- Full clinical correlation heatmap + Welch t-test / Chi-Square significance table
- Repeated 5×3 CV ROC-AUC error-bar chart & test-set multi-metric heatmap
- Multi-model ROC curves, confusion matrix, **Brier calibration curve**, decision-threshold trade-off & permutation importance

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `age` | `float` | min `29.0` · median `56.0` · max `77.0` |
| 2 | `sex` | `float` | min `0.0` · median `1.0` · max `1.0` |
| 3 | `cp` | `category` | `1.0`, `2.0`, `3.0`, `4.0` |
| 4 | `trestbps` | `float` | min `94.0` · median `130.0` · max `200.0` |
| 5 | `chol` | `float` | min `126.0` · median `241.0` · max `564.0` |
| 6 | `fbs` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 7 | `restecg` | `category` | `0.0`, `1.0`, `2.0` |
| 8 | `thalach` | `float` | min `71.0` · median `153.0` · max `202.0` |
| 9 | `exang` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 10 | `oldpeak` | `float` | min `0.0` · median `0.8` · max `6.2` |
| 11 | `slope` | `category` | `1.0`, `2.0`, `3.0` |
| 12 | `ca` | `float` | min `0.0` · median `0.0` · max `3.0` |
| 13 | `thal` | `category` | `3.0`, `6.0`, `7.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 02-heart-disease-prediction
jupyter notebook 02-heart-disease-prediction.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 02-heart-disease-prediction.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "age": 58.0,
  "sex": 1.0,
  "cp": 3.0,
  "trestbps": 132.0,
  "chol": 224.0,
  "fbs": 0.0,
  "restecg": 2.0,
  "thalach": 173.0,
  "exang": 0.0,
  "oldpeak": 3.2,
  "slope": 1.0,
  "ca": 2.0,
  "thal": 7.0
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_disease": 0.7231,
  "predicted_class": 1,
  "threshold": 0.54,
  "actual_class": 1
}
```

---

## Key Insights & Takeaways

- Regularized linear models (`LogisticRegression`) compete with or outperform heavy tree ensembles on small, well-structured clinical cohorts (`n=303`).
- Asymptomatic chest pain, reversible thalassemia defects, fluoroscopy vessel count (`ca`), and ST depression (`oldpeak`) drive the strongest risk separation.

---

## Limitations & Future Work

- Small single-center dataset (`303` patients, historical 1988 Cleveland cohort); external validation across modern multi-center EHR populations is mandatory before any clinical use.
- **Not a medical device** — strictly for educational and portfolio demonstration.

---

## Project Structure

```text
02-heart-disease-prediction/
├── 02-heart-disease-prediction.ipynb                   # Executed notebook (15 cells, 5 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (processed.cleveland.data)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (2.3 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
