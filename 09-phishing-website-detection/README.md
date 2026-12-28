[← Back to Main Portfolio README](../README.md)

# Phishing Website Detection

![Domain](https://img.shields.io/badge/Domain-Cybersecurity-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Binary_Detection-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-XGBoost_%28Tuned%29-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-290.1_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Web threat-intelligence detector classifying **Phishing vs Legitimate URLs** directly from the native **UCI ARFF dataset** (`11,055` raw → deduplicated unique URL signatures), mirroring real-world cybersecurity URL screening workflows.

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

Browser extensions and SOC gateways block credential-harvesting domains using structural URL, SSL certificate, WHOIS, and anchor-link heuristics.

**Headline Test Result:** `ROC-AUC = 0.9956 | F1 = 0.9662` using **`XGBoost (Tuned)`** (executed across `12` notebook cells with `4` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | UCI Machine Learning Repository — Phishing Websites (Training Dataset.arff) |
| **Local File(s)** | `data/Training Dataset.arff` (782.1 KB) |
| **Raw Dimensions** | `11,055` rows × `31` columns |
| **Cleaned Dimensions** | `5,785` rows |
| **Target Column** | `is_phishing` — 0 = Legitimate URL, 1 = Phishing URL (-1/0/+1 threat indicators) |

**Data Leakage & Quality Controls:** Parses `.arff` natively with `scipy.io.arff` and **deduplicates exact 30-feature URL signatures** before splitting to prevent optimistic mirror-domain leakage across train/test.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(Training Dataset.arff)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(10 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 30 domain, SSL, WHOIS, JavaScript, and link-topology indicators encoded in `{-1, 0, +1}`, benchmarked across 10 classifiers including `BernoulliNB`, `GaussianNB`, `SVC`, `MLP`, `RandomForest`, `ExtraTrees`, `XGBoost`, and `LightGBM`.
- **Validation Strategy:** Stratified 80/20 split on **deduplicated unique signatures** + 5-fold `StratifiedKFold` CV + `RandomizedSearchCV`.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Acc | CV_F1 | CV_ROC_AUC | Test_Acc | Test_Prec | Test_Recall | Test_F1 | Test_ROC_AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LightGBM | 0.9566 | 0.9579 | 0.9939 | 0.9663 | 0.9713 | 0.9631 | 0.9672 | 0.9960 |
| XGBoost | 0.9574 | 0.9587 | 0.9938 | 0.9628 | 0.9695 | 0.9581 | 0.9638 | 0.9961 |
| ExtraTrees | 0.9596 | 0.9608 | 0.9937 | 0.9663 | 0.9745 | 0.9598 | 0.9671 | 0.9941 |
| **RandomForest** | 0.9581 | 0.9592 | 0.9933 | 0.9646 | 0.9760 | 0.9548 | 0.9653 | 0.9944 |
| MLPClassifier | 0.9427 | 0.9443 | 0.9882 | 0.9568 | 0.9628 | 0.9531 | 0.9579 | 0.9912 |
| SVC (RBF) | 0.9484 | 0.9496 | 0.9865 | 0.9611 | 0.9742 | 0.9497 | 0.9618 | 0.9932 |
| KNN | 0.9244 | 0.9277 | 0.9806 | 0.9430 | 0.9388 | 0.9514 | 0.9451 | 0.9861 |
| LogisticRegression | 0.9250 | 0.9268 | 0.9769 | 0.9343 | 0.9468 | 0.9246 | 0.9356 | 0.9831 |
| GaussianNB | 0.6538 | 0.7486 | 0.9692 | 0.6543 | 0.5988 | 1.0000 | 0.7491 | 0.9742 |
| BernoulliNB | 0.9015 | 0.9057 | 0.9626 | 0.9049 | 0.9092 | 0.9062 | 0.9077 | 0.9700 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Acc=0.9581`, `CV_F1=0.9592`, `CV_ROC_AUC=0.9933`, `Test_Acc=0.9646`.

### Final Held-Out Test Metrics — `XGBoost (Tuned)`

- **Accuracy**: `0.9654`
- **Precision**: `0.9744`
- **Recall**: `0.9581`
- **F1**: `0.9662`
- **ROC_AUC**: `0.9956`
- **PR_AUC**: `0.9958`
- **CV_ROC_AUC**: `0.9941`

### Top Feature Importances (Permutation / Model-Agnostic)

| Feature | Importance |
| --- | ---: |
| `URL_of_Anchor` | `0.0849` |
| `SSLfinal_State` | `0.0629` |
| `Prefix_Suffix` | `0.0097` |
| `web_traffic` | `0.0075` |
| `SFH` | `0.0057` |
| `Links_in_tags` | `0.0051` |
| `having_Sub_Domain` | `0.0037` |
| `Links_pointing_to_page` | `0.0033` |
| `having_IP_Address` | `0.0031` |
| `URL_Length` | `0.0021` |

---

## Visualizations Generated in Notebook

Open [`09-phishing-website-detection.ipynb`](./09-phishing-website-detection.ipynb) on GitHub to view all **`4` embedded high-DPI multi-panel figure blocks**:

- 30-feature signed Pearson correlation bar chart (`Legit` vs `Phishing`)
- **`SSLfinal_State × URL_of_Anchor` phishing prevalence heatmap**
- Red-flag (`-1`) indicator count histogram
- 5-fold CV ROC-AUC benchmark (deduplicated)
- Confusion matrix, ROC curve & top-14 permutation feature importances

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `having_IP_Address` | `category` | `-1`, `1` |
| 2 | `URL_Length` | `category` | `-1`, `0`, `1` |
| 3 | `Shortining_Service` | `category` | `-1`, `1` |
| 4 | `having_At_Symbol` | `category` | `-1`, `1` |
| 5 | `double_slash_redirecting` | `category` | `-1`, `1` |
| 6 | `Prefix_Suffix` | `category` | `-1`, `1` |
| 7 | `having_Sub_Domain` | `category` | `-1`, `0`, `1` |
| 8 | `SSLfinal_State` | `category` | `-1`, `0`, `1` |
| 9 | `Domain_registeration_length` | `category` | `-1`, `1` |
| 10 | `Favicon` | `category` | `-1`, `1` |
| 11 | `port` | `category` | `-1`, `1` |
| 12 | `HTTPS_token` | `category` | `-1`, `1` |
| 13 | `Request_URL` | `category` | `-1`, `1` |
| 14 | `URL_of_Anchor` | `category` | `-1`, `0`, `1` |
| 15 | `Links_in_tags` | `category` | `-1`, `0`, `1` |
| 16 | `SFH` | `category` | `-1`, `0`, `1` |
| 17 | `Submitting_to_email` | `category` | `-1`, `1` |
| 18 | `Abnormal_URL` | `category` | `-1`, `1` |
| 19 | `Redirect` | `category` | `0`, `1` |
| 20 | `on_mouseover` | `category` | `-1`, `1` |
| 21 | `RightClick` | `category` | `-1`, `1` |
| 22 | `popUpWidnow` | `category` | `-1`, `1` |
| 23 | `Iframe` | `category` | `-1`, `1` |
| 24 | `age_of_domain` | `category` | `-1`, `1` |
| 25 | `DNSRecord` | `category` | `-1`, `1` |
| 26 | `web_traffic` | `category` | `-1`, `0`, `1` |
| 27 | `Page_Rank` | `category` | `-1`, `1` |
| 28 | `Google_Index` | `category` | `-1`, `1` |
| 29 | `Links_pointing_to_page` | `category` | `-1`, `0`, `1` |
| 30 | `Statistical_report` | `category` | `-1`, `1` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 09-phishing-website-detection
jupyter notebook 09-phishing-website-detection.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 09-phishing-website-detection.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "having_IP_Address": -1,
  "URL_Length": -1,
  "Shortining_Service": -1,
  "having_At_Symbol": 1,
  "double_slash_redirecting": -1,
  "Prefix_Suffix": -1,
  "having_Sub_Domain": 1,
  "SSLfinal_State": 1,
  "Domain_registeration_length": -1,
  "Favicon": 1,
  "port": 1,
  "HTTPS_token": -1,
  "Request_URL": 1,
  "URL_of_Anchor": 0,
  "Links_in_tags": -1,
  "SFH": 0,
  "Submitting_to_email": 1,
  "Abnormal_URL": 1,
  "Redirect": 1,
  "on_mouseover": 1,
  "RightClick": 1,
  "popUpWidnow": 1,
  "Iframe": 1,
  "age_of_domain": -1,
  "DNSRecord": -1,
  "web_traffic": 1,
  "Page_Rank": 1,
  "Google_Index": -1,
  "Links_pointing_to_page": -1,
  "Statistical_report": 1
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "probability_phishing": 0.0005,
  "label": "Legitimate",
  "actual_label": "Legitimate"
}
```

---

## Key Insights & Takeaways

- `SSLfinal_State`, `URL_of_Anchor`, `Prefix_Suffix`, and `web_traffic` are the strongest phishing threat indicators.
- Tuned `XGBoost` achieves strong generalization even after removing exact mirror duplicates.

---

## Limitations & Future Work

- Pre-extracted feature flags omit raw URL string obfuscation and live DOM rendering; pairing with live lexical extraction (as in a browser gateway) extends real-time coverage.

---

## Project Structure

```text
09-phishing-website-detection/
├── 09-phishing-website-detection.ipynb                   # Executed notebook (12 cells, 4 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (Training Dataset.arff)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (290.1 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
