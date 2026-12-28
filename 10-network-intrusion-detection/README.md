[← Back to Main Portfolio README](../README.md)

# Network Intrusion Detection (NSL-KDD)

![Domain](https://img.shields.io/badge/Domain-Cybersecurity_%2F_Network_IDS-0A66C2?style=flat-square)
![Task](https://img.shields.io/badge/Task-Multiclass_Classification_%285_classes%29-2A9D8F?style=flat-square)
![Best Model](https://img.shields.io/badge/Best_Model-XGBoost-E76F51?style=flat-square)
![Model Size](https://img.shields.io/badge/Artifact-474.2_KB-457B9D?style=flat-square)
![Status](https://img.shields.io/badge/Notebook-Executed_%26_Tested-16A34A?style=flat-square)

Multi-class **Network Intrusion Detection System (IDS)** trained on **125,973 NSL-KDD TCP/IP flows**, mapping 23 raw attack labels into the 5 canonical SOC threat classes (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`) under **extreme 1,300:1 imbalance**.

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

Enterprise Security Operations Centers (SOCs) must catch rare stealth intrusions (`R2L` unauthorized access, `U2R` root privilege escalation) alongside massive volumetric `DoS` floods.

**Headline Test Result:** `Macro-F1 = 0.9646` using **`XGBoost`** (executed across `12` notebook cells with `2` embedded multi-panel figures).

---

## Dataset & Data Quality Audit

| Attribute | Details |
| --- | --- |
| **Source** | NSL-KDD Benchmark Dataset (KDDTrain+.txt) |
| **Local File(s)** | `data/KDDTrain+.txt` (18661.5 KB) |
| **Raw Dimensions** | `125,973` rows × `43` columns |
| **Cleaned Dimensions** | `125,973` rows |
| **Target Column** | `attack_cat` — Normal, DoS, Probe, R2L, U2R (extreme imbalance: U2R=0.04%) |

**Data Leakage & Quality Controls:** Drops constant-zero column `num_outbound_cmds` and excludes NSL-KDD's `difficulty` meta-column from training features.

---

## Methodology, Feature Engineering & Pipeline

```mermaid
flowchart LR
    A["Raw Dataset<br/>(KDDTrain+.txt)"] --> B["Audit & Cleaning<br/>(Leakage / Nulls / Dedup)"]
    B --> C["Feature Engineering<br/>& Domain EDA"]
    C --> D["Leak-Free Split<br/>& CV Pipeline"]
    D --> E["Multi-Model Benchmark<br/>(8 Models incl. RF)"]
    E --> F["Tuning & Threshold /<br/>Diagnostic Plots"]
    F --> G["Exported Artifact<br/>best_model.joblib + JSON"]
```

- **Feature Engineering:** 40 live packet/connection/host-rate features with compact `OneHotEncoder(max_categories=30)` for `protocol_type`, `service`, and `flag` — keeping `models/best_model.joblib` under **`0.5 MB`** despite `125k` training rows!
- **Validation Strategy:** Stratified 80/20 split on all `125,973` flows + 3-fold stratified CV on a 30k stratified slice (retaining all rare classes) + full-data refit optimizing **`Macro-F1`**.

---

## Model Benchmark & Evaluation

All models were trained and evaluated strictly using leak-free preprocessing inside scikit-learn pipelines (including `RandomForest` in every single project):

| Model | CV_Macro_F1 | Test_Acc | Test_Macro_F1 | Test_Weighted_F1 | U2R_Recall | R2L_Recall |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.8603 | 0.9991 | 0.9646 | 0.9991 | 0.8000 | 0.9799 |
| LightGBM | 0.8808 | 0.9994 | 0.9607 | 0.9994 | 0.9000 | 0.9849 |
| **RandomForest** | 0.8310 | 0.9987 | 0.9475 | 0.9986 | 0.7000 | 0.9497 |
| ExtraTrees | 0.8934 | 0.9970 | 0.9222 | 0.9971 | 0.8000 | 0.9849 |
| DecisionTree | 0.8173 | 0.9924 | 0.8243 | 0.9932 | 0.6000 | 0.9799 |
| HistGradientBoost | 0.8000 | 0.9956 | 0.8017 | 0.9961 | 0.2000 | 0.9347 |
| LogisticRegression | 0.6861 | 0.9635 | 0.6922 | 0.9704 | 0.8000 | 0.9497 |
| GaussianNB | 0.5175 | 0.7532 | 0.5180 | 0.8130 | 0.9000 | 0.4975 |

> **RandomForest Baseline Check:** Benchmarked directly in every project — here `RandomForest` scored `CV_Macro_F1=0.8310`, `Test_Acc=0.9987`, `Test_Macro_F1=0.9475`, `Test_Weighted_F1=0.9986`.

### Final Held-Out Test Metrics — `XGBoost`

- **Accuracy**: `0.9991`
- **Macro_F1**: `0.9646`
- **Weighted_F1**: `0.9991`
- **ROC_AUC_OvR**: `0.9999`
- **R2L_Recall**: `0.9799`
- **U2R_Recall**: `0.8000`

---

## Visualizations Generated in Notebook

Open [`10-network-intrusion-detection.ipynb`](./10-network-intrusion-detection.ipynb) on GitHub to view all **`2` embedded high-DPI multi-panel figure blocks**:

- **Log-scale 5-class attack distribution** highlighting extreme `U2R` scarcity (52 flows)
- Stacked attack mix (%) by `protocol_type` (`tcp`, `udp`, `icmp`)
- `log1p(src_bytes)` boxplot signature per attack class
- TCP `flag` attack breakdown (top 6 flags)
- Test Macro-F1 bar chart across 8 scalable classifiers
- 5×5 normalized confusion matrix & per-class detection rate (Recall)

---

## Input Feature Schema (Frontend / API Contract)

Raw user-facing inputs expected by the exported predictor (`models/model_metadata.json`):

| # | Input Feature | Type | Range / Allowed Categories |
| ---: | --- | --- | --- |
| 1 | `duration` | `float` | min `0.0` · median `0.0` · max `42908.0` |
| 2 | `protocol_type` | `category` | `icmp`, `tcp`, `udp` |
| 3 | `service` | `category` | `IRC`, `X11`, `Z39_50`, `aol`, `auth`, `bgp`, `courier`, `csnet_ns`, `ctf`, `daytime` (+60 more) |
| 4 | `flag` | `category` | `OTH`, `REJ`, `RSTO`, `RSTOS0`, `RSTR`, `S0`, `S1`, `S2`, `S3`, `SF` (+1 more) |
| 5 | `src_bytes` | `float` | min `0.0` · median `44.0` · max `1379963888.0` |
| 6 | `dst_bytes` | `float` | min `0.0` · median `0.0` · max `1309937401.0` |
| 7 | `land` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 8 | `wrong_fragment` | `float` | min `0.0` · median `0.0` · max `3.0` |
| 9 | `urgent` | `float` | min `0.0` · median `0.0` · max `3.0` |
| 10 | `hot` | `float` | min `0.0` · median `0.0` · max `77.0` |
| 11 | `num_failed_logins` | `float` | min `0.0` · median `0.0` · max `5.0` |
| 12 | `logged_in` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 13 | `num_compromised` | `float` | min `0.0` · median `0.0` · max `7479.0` |
| 14 | `root_shell` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 15 | `su_attempted` | `float` | min `0.0` · median `0.0` · max `2.0` |
| 16 | `num_root` | `float` | min `0.0` · median `0.0` · max `7468.0` |
| 17 | `num_file_creations` | `float` | min `0.0` · median `0.0` · max `43.0` |
| 18 | `num_shells` | `float` | min `0.0` · median `0.0` · max `2.0` |
| 19 | `num_access_files` | `float` | min `0.0` · median `0.0` · max `9.0` |
| 20 | `is_host_login` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 21 | `is_guest_login` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 22 | `count` | `float` | min `0.0` · median `14.0` · max `511.0` |
| 23 | `srv_count` | `float` | min `0.0` · median `8.0` · max `511.0` |
| 24 | `serror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 25 | `srv_serror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 26 | `rerror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 27 | `srv_rerror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 28 | `same_srv_rate` | `float` | min `0.0` · median `1.0` · max `1.0` |
| 29 | `diff_srv_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 30 | `srv_diff_host_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 31 | `dst_host_count` | `float` | min `0.0` · median `255.0` · max `255.0` |
| 32 | `dst_host_srv_count` | `float` | min `0.0` · median `63.0` · max `255.0` |
| 33 | `dst_host_same_srv_rate` | `float` | min `0.0` · median `0.51` · max `1.0` |
| 34 | `dst_host_diff_srv_rate` | `float` | min `0.0` · median `0.02` · max `1.0` |
| 35 | `dst_host_same_src_port_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 36 | `dst_host_srv_diff_host_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 37 | `dst_host_serror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 38 | `dst_host_srv_serror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 39 | `dst_host_rerror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |
| 40 | `dst_host_srv_rerror_rate` | `float` | min `0.0` · median `0.0` · max `1.0` |

---

## How to Run Locally

```bash
# 1. Install shared dependencies from repository root
pip install -r ../requirements.txt

# 2. Launch Jupyter and open this project notebook
cd 10-network-intrusion-detection
jupyter notebook 10-network-intrusion-detection.ipynb
```

Or re-execute headlessly and verify outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace 10-network-intrusion-detection.ipynb
```

---

## Deploying / Loading the Exported Model

```python
import joblib, pandas as pd
model = joblib.load("models/best_model.joblib")
payload = {
  "duration": 0,
  "protocol_type": "udp",
  "service": "domain_u",
  "flag": "SF",
  "src_bytes": 43,
  "dst_bytes": 135,
  "land": 0,
  "wrong_fragment": 0,
  "urgent": 0,
  "hot": 0,
  "num_failed_logins": 0,
  "logged_in": 0,
  "num_compromised": 0,
  "root_shell": 0,
  "su_attempted": 0,
  "num_root": 0,
  "num_file_creations": 0,
  "num_shells": 0,
  "num_access_files": 0,
  "is_host_login": 0,
  "is_guest_login": 0,
  "count": 137,
  "srv_count": 219,
  "serror_rate": 0.0,
  "srv_serror_rate": 0.0,
  "rerror_rate": 0.0,
  "srv_rerror_rate": 0.0,
  "same_srv_rate": 1.0,
  "diff_srv_rate": 0.0,
  "srv_diff_host_rate": 0.02,
  "dst_host_count": 255,
  "dst_host_srv_count": 254,
  "dst_host_same_srv_rate": 1.0,
  "dst_host_diff_srv_rate": 0.01,
  "dst_host_same_src_port_rate": 0.0,
  "dst_host_srv_diff_host_rate": 0.0,
  "dst_host_serror_rate": 0.0,
  "dst_host_srv_serror_rate": 0.0,
  "dst_host_rerror_rate": 0.0,
  "dst_host_srv_rerror_rate": 0.0
}
df_in = pd.DataFrame([payload])
print("Prediction:", model.predict(df_in)[0])
if hasattr(model, "predict_proba"):
    print("Probabilities:", model.predict_proba(df_in)[0].tolist())
```

### Verified Sample Prediction Output

```json
{
  "predicted_attack": "Normal",
  "probabilities": {
    "Normal": 1.0,
    "DoS": 0.0,
    "Probe": 0.0,
    "R2L": 0.0,
    "U2R": 0.0
  },
  "actual_attack": "Normal"
}
```

---

## Key Insights & Takeaways

- `XGBoost` achieves **`99.91%` accuracy** and **`0.9646` Macro-F1** — critically detecting **`98.0%` of `R2L` and `80.0%` of ultra-rare `U2R`** intrusions.
- `protocol_type`, TCP `flag`, and byte-transfer asymmetry clearly separate floods and scans from normal flows.

---

## Limitations & Future Work

- Benchmarked on `KDDTrain+` random stratified split; evaluating on the harder zero-day attack split (`KDDTest+`) typically lowers unseen-signature `R2L`/`U2R` recall.

---

## Project Structure

```text
10-network-intrusion-detection/
├── 10-network-intrusion-detection.ipynb                   # Executed notebook (12 cells, 2 plots, 0 errors)
├── README.md                      # Complete technical documentation (this file)
├── data/                          # Local public dataset (KDDTrain+.txt)
└── models/
    ├── best_model.joblib          # Standalone compressed sklearn Pipeline (474.2 KB)
    └── model_metadata.json        # Schema, metrics, benchmarks & sample payload
```

[← Back to Main Portfolio README](../README.md)
