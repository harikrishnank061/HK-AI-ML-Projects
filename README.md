<div align="center">

# AI & Machine Learning Portfolio

**25 End-to-End, Leak-Free, Executed & Deployment-Ready Prediction, Detection, Forecasting & NLP Projects**

![Projects](https://img.shields.io/badge/Projects-25_Complete-0A66C2?style=for-the-badge)
![Verified](https://img.shields.io/badge/End--to--End_Audit-25%2F25_PASS-16A34A?style=for-the-badge)
![RandomForest](https://img.shields.io/badge/RandomForest_Benchmarked-25%2F25-2A9D8F?style=for-the-badge)
![Repo Size](https://img.shields.io/badge/Total_Size-55.1_MB-457B9D?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.5-189AB4?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32?style=for-the-badge)

</div>

---

Welcome to my **complete AI & Machine Learning engineering portfolio**. Every single one of the **25 directories** is an independent, real-world project built on a **distinct public dataset** with:
- **Zero-error executed Jupyter notebook** (`.ipynb`) featuring schema audit, data-leakage checks, rich EDA, statistical hypothesis testing, domain feature engineering, multi-model cross-validation (**`RandomForest` included in all 25/25 projects!**), tuning, and diagnostic visualizations (**`78` embedded multi-panel figure blocks** across `310` cells).
- **Standalone deployment-ready model artifact** (`models/best_model.joblib`) + schema contract (`models/model_metadata.json`), plus **`predict.py` raw-input wrappers** on all feature-engineered pipelines so any **FastAPI / Flask API or HTML frontend** can run live inference immediately.
- **Individual professional `README.md`** documenting problem motivation, dataset audit, methodology diagram, benchmark tables, visualizations, API contract, limitations, and reproduction commands.

---

## Table of Contents
1. [Portfolio Architecture](#portfolio-architecture)
2. [Browse All 25 Projects by Domain](#browse-all-25-projects-by-domain)
3. [Complete 25-Project Master Benchmark Matrix](#complete-25-project-master-benchmark-matrix)
4. [Engineering & ML Skills Showcased](#engineering--ml-skills-showcased)
5. [Standard Project Structure & Repository Tree](#standard-project-structure--repository-tree)
6. [Quickstart: Run Notebooks or Serve Any Model via FastAPI](#quickstart-run-notebooks-or-serve-any-model-via-fastapi)
7. [Automated Audit & Verification Report](#automated-audit--verification-report)

---

## Portfolio Architecture

```mermaid
flowchart TB
    R["25 Distinct Public Datasets<br/>(CSV · TSV · XLS · XLSX · ARFF · TXT)"] --> A["Audit & Leakage Defense<br/>(Dedup · Sentinel Zeros · Target Leakage Drops)"]
    A --> FE["Domain Feature Engineering<br/>(Physics · Abrams' Law · Haversine · Cyclical · NLP Regex)"]
    FE --> CV["Rigorous Validation<br/>(RepeatedStratifiedKFold · StratifiedKFold · TimeSeriesSplit)"]
    CV --> MB["Multi-Model Benchmarking<br/>(RandomForest + Logistic/Linear + NB + SVM + KNN + GBDT + XGB + LGBM + MLP)"]
    MB --> T["Tuning & Decision Optimization<br/>(Cost Matrix 5:1 · Threshold Tuning · Calibration · Ablation)"]
    T --> D["Deployment Package (Per Project)<br/>best_model.joblib + model_metadata.json + predict.py"]
    D --> UI["Ready for FastAPI / Flask / HTML Frontends"]
```

---

## Browse All 25 Projects by Domain

Every link below opens straight inside this GitHub repository — click any project title, notebook, or README:

### Healthcare & Clinical AI
- **[Heart Disease Prediction](./02-heart-disease-prediction/)** — `Binary Classification` · `303` rows · `LogisticRegression (Tuned)` (**AUC=0.9633, F1=0.9180**) · [`Notebook`](./02-heart-disease-prediction/02-heart-disease-prediction.ipynb) · [`README`](./02-heart-disease-prediction/README.md)
- **[Breast Cancer Diagnosis](./03-breast-cancer-diagnosis/)** — `Binary Classification` · `569` rows · `LogisticRegression (Tuned)` (**AUC=0.9960, F1=0.9639**) · [`Notebook`](./03-breast-cancer-diagnosis/03-breast-cancer-diagnosis.ipynb) · [`README`](./03-breast-cancer-diagnosis/README.md)
- **[Diabetes Risk Prediction](./04-diabetes-risk-prediction/)** — `Binary Classification` · `768` rows · `RandomForest (Tuned)` (**AUC=0.8143, F1=0.7042**) · [`Notebook`](./04-diabetes-risk-prediction/04-diabetes-risk-prediction.ipynb) · [`README`](./04-diabetes-risk-prediction/README.md) · [`predict.py`](./04-diabetes-risk-prediction/predict.py)
- **[Fetal Health Classification](./05-fetal-health-classification/)** — `Multiclass Classification (3 classes)` · `2,126` rows · `XGBoost (Tuned)` (**Macro-F1=0.8665**) · [`Notebook`](./05-fetal-health-classification/05-fetal-health-classification.ipynb) · [`README`](./05-fetal-health-classification/README.md)

### Cybersecurity & Forensics
- **[Banknote Authentication Detection](./08-banknote-authentication-detection/)** — `Binary Classification` · `1,348` rows · `SVC RBF (Tuned)` (**AUC=1.0000, F1=1.0000**) · [`Notebook`](./08-banknote-authentication-detection/08-banknote-authentication-detection.ipynb) · [`README`](./08-banknote-authentication-detection/README.md)
- **[Phishing Website Detection](./09-phishing-website-detection/)** — `Binary Detection` · `5,785` rows · `XGBoost (Tuned)` (**AUC=0.9956, F1=0.9662**) · [`Notebook`](./09-phishing-website-detection/09-phishing-website-detection.ipynb) · [`README`](./09-phishing-website-detection/README.md)
- **[Network Intrusion Detection (NSL-KDD)](./10-network-intrusion-detection/)** — `Multiclass Classification (5 classes)` · `125,973` rows · `XGBoost` (**Macro-F1=0.9646**) · [`Notebook`](./10-network-intrusion-detection/10-network-intrusion-detection.ipynb) · [`README`](./10-network-intrusion-detection/README.md)

### Finance, Banking & Risk
- **[Credit Risk & Loan Default Prediction](./06-credit-risk-loan-default/)** — `Cost-Sensitive Binary Classification` · `1,000` rows · `SVC (RBF) (Tuned)` (**AUC=0.7946, Cost 154→109**) · [`Notebook`](./06-credit-risk-loan-default/06-credit-risk-loan-default.ipynb) · [`README`](./06-credit-risk-loan-default/README.md)
- **[Bank Marketing Subscription Prediction](./07-bank-marketing-subscription/)** — `Imbalanced Binary Classification` · `41,176` rows · `LightGBM (Tuned)` (**PR-AUC=0.4924, AUC=0.8138**) · [`Notebook`](./07-bank-marketing-subscription/07-bank-marketing-subscription.ipynb) · [`README`](./07-bank-marketing-subscription/README.md)
- **[Insurance Claim Cost Prediction](./14-insurance-claim-cost-prediction/)** — `Regression` · `1,337` rows · `GradientBoosting (Tuned)` (**R²=0.9011**) · [`Notebook`](./14-insurance-claim-cost-prediction/14-insurance-claim-cost-prediction.ipynb) · [`README`](./14-insurance-claim-cost-prediction/README.md) · [`predict.py`](./14-insurance-claim-cost-prediction/predict.py)

### Education, Business, CRM & HR
- **[Student Performance Prediction](./01-student-performance-prediction/)** — `Regression` · `1,044` rows · `LightGBM (Tuned)` (**R²=0.8749**) · [`Notebook`](./01-student-performance-prediction/01-student-performance-prediction.ipynb) · [`README`](./01-student-performance-prediction/README.md)
- **[Telco Customer Churn Prediction](./11-telco-customer-churn-prediction/)** — `Binary Classification` · `7,043` rows · `GradientBoosting (Tuned)` (**AUC=0.8457, F1=0.6378**) · [`Notebook`](./11-telco-customer-churn-prediction/11-telco-customer-churn-prediction.ipynb) · [`README`](./11-telco-customer-churn-prediction/README.md)
- **[Employee Attrition Prediction](./12-employee-attrition-prediction/)** — `Imbalanced Binary Classification` · `1,470` rows · `LogisticRegression (Tuned)` (**PR-AUC=0.5882, AUC=0.8124**) · [`Notebook`](./12-employee-attrition-prediction/12-employee-attrition-prediction.ipynb) · [`README`](./12-employee-attrition-prediction/README.md)
- **[Online Shopper Purchase Intent Prediction](./13-online-shopper-purchase-intent/)** — `Imbalanced Binary Classification` · `12,205` rows · `LightGBM (Tuned)` (**PR-AUC=0.7598, AUC=0.9384**) · [`Notebook`](./13-online-shopper-purchase-intent/13-online-shopper-purchase-intent.ipynb) · [`README`](./13-online-shopper-purchase-intent/README.md)

### Real Estate & PropTech
- **[California Housing Price Prediction](./15-housing-price-prediction/)** — `Geospatial Regression` · `20,640` rows · `LightGBM (Tuned)` (**R²=0.8643**) · [`Notebook`](./15-housing-price-prediction/15-housing-price-prediction.ipynb) · [`README`](./15-housing-price-prediction/README.md) · [`predict.py`](./15-housing-price-prediction/predict.py)

### Science, Environment, Energy & Agriculture
- **[Wine Quality Prediction (Red & White)](./16-wine-quality-prediction/)** — `Multiclass Classification (3 tiers)` · `5,320` rows · `LightGBM (Tuned)` (**Macro-F1=0.5508**) · [`Notebook`](./16-wine-quality-prediction/16-wine-quality-prediction.ipynb) · [`README`](./16-wine-quality-prediction/README.md)
- **[Beijing Air Quality PM2.5 Prediction](./17-air-quality-pm25-forecasting/)** — `Chronological Time-Series Regression` · `41,757` rows · `ExtraTrees` (**R²=0.5502**) · [`Notebook`](./17-air-quality-pm25-forecasting/17-air-quality-pm25-forecasting.ipynb) · [`README`](./17-air-quality-pm25-forecasting/README.md) · [`predict.py`](./17-air-quality-pm25-forecasting/predict.py)
- **[Building Energy Efficiency (Multi-Output)](./18-energy-efficiency-building-load/)** — `Multi-Output Regression (Heating + Cooling)` · `768` rows · `XGBoost` (**Avg R²=0.9948**) · [`Notebook`](./18-energy-efficiency-building-load/18-energy-efficiency-building-load.ipynb) · [`README`](./18-energy-efficiency-building-load/README.md)
- **[Concrete Compressive Strength Prediction](./19-concrete-compressive-strength/)** — `Regression` · `1,005` rows · `XGBoost (Tuned)` (**R²=0.9418**) · [`Notebook`](./19-concrete-compressive-strength/19-concrete-compressive-strength.ipynb) · [`README`](./19-concrete-compressive-strength/README.md) · [`predict.py`](./19-concrete-compressive-strength/predict.py)
- **[Precision Agriculture Crop Recommendation](./20-crop-recommendation-system/)** — `Multiclass Classification (22 crops)` · `2,200` rows · `GaussianNB` (**Macro-F1=0.9954**) · [`Notebook`](./20-crop-recommendation-system/20-crop-recommendation-system.ipynb) · [`README`](./20-crop-recommendation-system/README.md)

### NLP & Text Intelligence
- **[SMS Spam Detection (NLP + Linguistic Features)](./21-sms-spam-detection-nlp/)** — `Binary Text Classification` · `5,171` rows · `BernoulliNB` (**AUC=0.9966, F1=0.9569**) · [`Notebook`](./21-sms-spam-detection-nlp/21-sms-spam-detection-nlp.ipynb) · [`README`](./21-sms-spam-detection-nlp/README.md) · [`predict.py`](./21-sms-spam-detection-nlp/predict.py)
- **[US Airline Tweet Sentiment Analysis (NLP + Hybrid Features)](./22-airline-sentiment-analysis-nlp/)** — `Multiclass Text Classification (3 classes)` · `14,427` rows · `LogisticReg (Unweighted)` (**Macro-F1=0.7580**) · [`Notebook`](./22-airline-sentiment-analysis-nlp/22-airline-sentiment-analysis-nlp.ipynb) · [`README`](./22-airline-sentiment-analysis-nlp/README.md) · [`predict.py`](./22-airline-sentiment-analysis-nlp/predict.py)

### Transportation, Industry 4.0 IoT & Astrophysics
- **[Bike Sharing Demand Forecasting](./23-bike-sharing-demand-forecasting/)** — `Chronological Time-Series Regression` · `17,379` rows · `HistGradientBoost` (**R²=0.9136**) · [`Notebook`](./23-bike-sharing-demand-forecasting/23-bike-sharing-demand-forecasting.ipynb) · [`README`](./23-bike-sharing-demand-forecasting/README.md) · [`predict.py`](./23-bike-sharing-demand-forecasting/predict.py)
- **[Predictive Maintenance Failure Detection](./24-predictive-maintenance-failure/)** — `Rare-Event Binary Detection` · `10,000` rows · `XGBoost (Tuned)` (**PR-AUC=0.9016, AUC=0.9825**) · [`Notebook`](./24-predictive-maintenance-failure/24-predictive-maintenance-failure.ipynb) · [`README`](./24-predictive-maintenance-failure/README.md) · [`predict.py`](./24-predictive-maintenance-failure/predict.py)
- **[Pulsar Star Detection (HTRU2)](./25-pulsar-star-detection/)** — `Imbalanced Binary Detection` · `17,898` rows · `XGBoost (Tuned)` (**PR-AUC=0.9329, AUC=0.9784**) · [`Notebook`](./25-pulsar-star-detection/25-pulsar-star-detection.ipynb) · [`README`](./25-pulsar-star-detection/README.md) · [`predict.py`](./25-pulsar-star-detection/predict.py)

---

## Complete 25-Project Master Benchmark Matrix

| _Tip: Click any **Project** title to browse its folder, **Notebook** to view embedded plots directly on GitHub, **README** for full documentation, or **predict.py** for the raw-input frontend wrapper._ |
| --- |

| # | Project (Folder · Notebook · Docs) | Domain | Task | Rows | Models | Best Model | RandomForest | Headline Test Score | Size |
| :---: | --- | --- | --- | ---: | :---: | --- | --- | --- | ---: |
| 01 | **[Student Performance Prediction](./01-student-performance-prediction/)**<br>[`Notebook`](./01-student-performance-prediction/01-student-performance-prediction.ipynb) · [`README`](./01-student-performance-prediction/README.md) | Education | Regression | 1,044 | 10 | `LightGBM (Tuned)` | `R2=0.8403` | **R²=0.8749** | 60 KB |
| 02 | **[Heart Disease Prediction](./02-heart-disease-prediction/)**<br>[`Notebook`](./02-heart-disease-prediction/02-heart-disease-prediction.ipynb) · [`README`](./02-heart-disease-prediction/README.md) | Healthcare / Cardiology | Binary Classification | 303 | 10 | `LogisticRegression (Tuned)` | `ROC_AUC=0.9543` | **AUC=0.9633, F1=0.9180** | 2 KB |
| 03 | **[Breast Cancer Diagnosis](./03-breast-cancer-diagnosis/)**<br>[`Notebook`](./03-breast-cancer-diagnosis/03-breast-cancer-diagnosis.ipynb) · [`README`](./03-breast-cancer-diagnosis/README.md) | Healthcare / Oncology | Binary Classification | 569 | 10 | `LogisticRegression (Tuned)` | `ROC_AUC=0.9944` | **AUC=0.9960, F1=0.9639** | 2 KB |
| 04 | **[Diabetes Risk Prediction](./04-diabetes-risk-prediction/)**<br>[`Notebook`](./04-diabetes-risk-prediction/04-diabetes-risk-prediction.ipynb) · [`README`](./04-diabetes-risk-prediction/README.md) · [`predict.py`](./04-diabetes-risk-prediction/predict.py) | Healthcare / Endocrinology | Binary Classification | 768 | 12 | `RandomForest (Tuned)` | `ROC_AUC=0.8219` | **AUC=0.8143, F1=0.7042** | 159 KB |
| 05 | **[Fetal Health Classification](./05-fetal-health-classification/)**<br>[`Notebook`](./05-fetal-health-classification/05-fetal-health-classification.ipynb) · [`README`](./05-fetal-health-classification/README.md) | Healthcare / Obstetrics | Multiclass Classification (3 classes) | 2,126 | 10 | `XGBoost (Tuned)` | `Macro_F1=0.8725` | **Macro-F1=0.8665** | 289 KB |
| 06 | **[Credit Risk & Loan Default Prediction](./06-credit-risk-loan-default/)**<br>[`Notebook`](./06-credit-risk-loan-default/06-credit-risk-loan-default.ipynb) · [`README`](./06-credit-risk-loan-default/README.md) | Finance / Banking | Cost-Sensitive Binary Classification | 1,000 | 10 | `SVC (RBF) (Tuned)` | `PR_AUC=0.6461` | **AUC=0.7946, Cost 154→109** | 27 KB |
| 07 | **[Bank Marketing Subscription Prediction](./07-bank-marketing-subscription/)**<br>[`Notebook`](./07-bank-marketing-subscription/07-bank-marketing-subscription.ipynb) · [`README`](./07-bank-marketing-subscription/README.md) | Finance / Marketing | Imbalanced Binary Classification | 41,176 | 8 | `LightGBM (Tuned)` | `PR_AUC=0.4867` | **PR-AUC=0.4924, AUC=0.8138** | 309 KB |
| 08 | **[Banknote Authentication Detection](./08-banknote-authentication-detection/)**<br>[`Notebook`](./08-banknote-authentication-detection/08-banknote-authentication-detection.ipynb) · [`README`](./08-banknote-authentication-detection/README.md) | Security / Forensics | Binary Classification | 1,348 | 10 | `SVC RBF (Tuned)` | `ROC_AUC=1.0000` | **AUC=1.0000, F1=1.0000** | 3 KB |
| 09 | **[Phishing Website Detection](./09-phishing-website-detection/)**<br>[`Notebook`](./09-phishing-website-detection/09-phishing-website-detection.ipynb) · [`README`](./09-phishing-website-detection/README.md) | Cybersecurity | Binary Detection | 5,785 | 10 | `XGBoost (Tuned)` | `ROC_AUC=0.9944` | **AUC=0.9956, F1=0.9662** | 290 KB |
| 10 | **[Network Intrusion Detection (NSL-KDD)](./10-network-intrusion-detection/)**<br>[`Notebook`](./10-network-intrusion-detection/10-network-intrusion-detection.ipynb) · [`README`](./10-network-intrusion-detection/README.md) | Cybersecurity / Network IDS | Multiclass Classification (5 classes) | 125,973 | 8 | `XGBoost` | `Macro_F1=0.9475` | **Macro-F1=0.9646** | 474 KB |
| 11 | **[Telco Customer Churn Prediction](./11-telco-customer-churn-prediction/)**<br>[`Notebook`](./11-telco-customer-churn-prediction/11-telco-customer-churn-prediction.ipynb) · [`README`](./11-telco-customer-churn-prediction/README.md) | Telecom / Customer Retention | Binary Classification | 7,043 | 10 | `GradientBoosting (Tuned)` | `PR_AUC=0.6522` | **AUC=0.8457, F1=0.6378** | 40 KB |
| 12 | **[Employee Attrition Prediction](./12-employee-attrition-prediction/)**<br>[`Notebook`](./12-employee-attrition-prediction/12-employee-attrition-prediction.ipynb) · [`README`](./12-employee-attrition-prediction/README.md) | HR / People Analytics | Imbalanced Binary Classification | 1,470 | 11 | `LogisticRegression (Tuned)` | `PR_AUC=0.4657` | **PR-AUC=0.5882, AUC=0.8124** | 4 KB |
| 13 | **[Online Shopper Purchase Intent Prediction](./13-online-shopper-purchase-intent/)**<br>[`Notebook`](./13-online-shopper-purchase-intent/13-online-shopper-purchase-intent.ipynb) · [`README`](./13-online-shopper-purchase-intent/README.md) | E-Commerce / Web Analytics | Imbalanced Binary Classification | 12,205 | 9 | `LightGBM (Tuned)` | `PR_AUC=0.7020` | **PR-AUC=0.7598, AUC=0.9384** | 78 KB |
| 14 | **[Insurance Claim Cost Prediction](./14-insurance-claim-cost-prediction/)**<br>[`Notebook`](./14-insurance-claim-cost-prediction/14-insurance-claim-cost-prediction.ipynb) · [`README`](./14-insurance-claim-cost-prediction/README.md) · [`predict.py`](./14-insurance-claim-cost-prediction/predict.py) | Insurance / Actuarial Science | Regression | 1,337 | 10 | `GradientBoosting (Tuned)` | `R2=0.9010` | **R²=0.9011** | 28 KB |
| 15 | **[California Housing Price Prediction](./15-housing-price-prediction/)**<br>[`Notebook`](./15-housing-price-prediction/15-housing-price-prediction.ipynb) · [`README`](./15-housing-price-prediction/README.md) · [`predict.py`](./15-housing-price-prediction/predict.py) | Real Estate / PropTech | Geospatial Regression | 20,640 | 8 | `LightGBM (Tuned)` | `R2=0.8300` | **R²=0.8643** | 950 KB |
| 16 | **[Wine Quality Prediction (Red & White)](./16-wine-quality-prediction/)**<br>[`Notebook`](./16-wine-quality-prediction/16-wine-quality-prediction.ipynb) · [`README`](./16-wine-quality-prediction/README.md) | Food Science / Enology | Multiclass Classification (3 tiers) | 5,320 | 9 | `LightGBM (Tuned)` | `Macro_F1=0.4770` | **Macro-F1=0.5508** | 712 KB |
| 17 | **[Beijing Air Quality PM2.5 Prediction](./17-air-quality-pm25-forecasting/)**<br>[`Notebook`](./17-air-quality-pm25-forecasting/17-air-quality-pm25-forecasting.ipynb) · [`README`](./17-air-quality-pm25-forecasting/README.md) · [`predict.py`](./17-air-quality-pm25-forecasting/predict.py) | Environment / Climate | Chronological Time-Series Regression | 41,757 | 6 | `ExtraTrees` | `R2=0.5050` | **R²=0.5502** | 10461 KB |
| 18 | **[Building Energy Efficiency (Multi-Output)](./18-energy-efficiency-building-load/)**<br>[`Notebook`](./18-energy-efficiency-building-load/18-energy-efficiency-building-load.ipynb) · [`README`](./18-energy-efficiency-building-load/README.md) | Energy / Green Architecture | Multi-Output Regression (Heating + Cooling) | 768 | 9 | `XGBoost` | `Avg_R2=0.9794` | **Avg R²=0.9948** | 334 KB |
| 19 | **[Concrete Compressive Strength Prediction](./19-concrete-compressive-strength/)**<br>[`Notebook`](./19-concrete-compressive-strength/19-concrete-compressive-strength.ipynb) · [`README`](./19-concrete-compressive-strength/README.md) · [`predict.py`](./19-concrete-compressive-strength/predict.py) | Civil Engineering / Materials | Regression | 1,005 | 10 | `XGBoost (Tuned)` | `R2=0.9210` | **R²=0.9418** | 230 KB |
| 20 | **[Precision Agriculture Crop Recommendation](./20-crop-recommendation-system/)**<br>[`Notebook`](./20-crop-recommendation-system/20-crop-recommendation-system.ipynb) · [`README`](./20-crop-recommendation-system/README.md) | Agriculture / AgTech | Multiclass Classification (22 crops) | 2,200 | 9 | `GaussianNB` | `Macro_F1=0.9955` | **Macro-F1=0.9954** | 3 KB |
| 21 | **[SMS Spam Detection (NLP + Linguistic Features)](./21-sms-spam-detection-nlp/)**<br>[`Notebook`](./21-sms-spam-detection-nlp/21-sms-spam-detection-nlp.ipynb) · [`README`](./21-sms-spam-detection-nlp/README.md) · [`predict.py`](./21-sms-spam-detection-nlp/predict.py) | NLP / Messaging Security | Binary Text Classification | 5,171 | 10 | `BernoulliNB` | `PR_AUC=0.9886` | **AUC=0.9966, F1=0.9569** | 268 KB |
| 22 | **[US Airline Tweet Sentiment Analysis (NLP + Hybrid Features)](./22-airline-sentiment-analysis-nlp/)**<br>[`Notebook`](./22-airline-sentiment-analysis-nlp/22-airline-sentiment-analysis-nlp.ipynb) · [`README`](./22-airline-sentiment-analysis-nlp/README.md) · [`predict.py`](./22-airline-sentiment-analysis-nlp/predict.py) | NLP / Customer Experience | Multiclass Text Classification (3 classes) | 14,427 | 9 | `LogisticReg (Unweighted)` | `Macro_F1=0.7143` | **Macro-F1=0.7580** | 436 KB |
| 23 | **[Bike Sharing Demand Forecasting](./23-bike-sharing-demand-forecasting/)**<br>[`Notebook`](./23-bike-sharing-demand-forecasting/23-bike-sharing-demand-forecasting.ipynb) · [`README`](./23-bike-sharing-demand-forecasting/README.md) · [`predict.py`](./23-bike-sharing-demand-forecasting/predict.py) | Transportation / Urban Mobility | Chronological Time-Series Regression | 17,379 | 7 | `HistGradientBoost` | `R2=0.8770` | **R²=0.9136** | 362 KB |
| 24 | **[Predictive Maintenance Failure Detection](./24-predictive-maintenance-failure/)**<br>[`Notebook`](./24-predictive-maintenance-failure/24-predictive-maintenance-failure.ipynb) · [`README`](./24-predictive-maintenance-failure/README.md) · [`predict.py`](./24-predictive-maintenance-failure/predict.py) | Manufacturing / Industry 4.0 IoT | Rare-Event Binary Detection | 10,000 | 9 | `XGBoost (Tuned)` | `PR_AUC=0.8621` | **PR-AUC=0.9016, AUC=0.9825** | 114 KB |
| 25 | **[Pulsar Star Detection (HTRU2)](./25-pulsar-star-detection/)**<br>[`Notebook`](./25-pulsar-star-detection/25-pulsar-star-detection.ipynb) · [`README`](./25-pulsar-star-detection/README.md) · [`predict.py`](./25-pulsar-star-detection/predict.py) | Astrophysics / Radio Astronomy | Imbalanced Binary Detection | 17,898 | 10 | `XGBoost (Tuned)` | `PR_AUC=0.9344` | **PR-AUC=0.9329, AUC=0.9784** | 34 KB |

---

## Engineering & ML Skills Showcased

| Capability | Where Demonstrated |
| --- | --- |
| **Data Leakage Elimination** | Dropped `duration` (`07`), `TWF/HDF/PWF/OSF/RNF` (`24`), `casual`/`registered` (`23`), CTG morphology flags (`05`), constant columns (`10`, `12`), dual `G1/G2` regime audit (`01`), exact deduplication (`08`, `09`, `13`, `14`, `16`, `19`, `21`, `22`). |
| **Domain Feature Engineering + Ablation** | Clinical metabolic ratios & missingness flags (`04`), actuarial `smoker × obesity` interactions (`14`), Haversine SF/LA/SD metro distances (`15`), cyclical `sin/cos` + dew-point spread (`17`, `23`), Abrams' Law `water/binder` (`19`), CNC mechanical power/overstrain physics (`24`), pulsar morphology contrast ratios (`25`), and **10–12 regex/lexicon NLP features** (`21`, `22`). |
| **Real-World Data Ingestion** | Comma CSV, semicolon CSV (`01`, `07`, `16`), TSV (`21`), whitespace-delimited (`06`), headerless `.data`/`.txt` (`02`, `03`, `08`, `10`), legacy `.xls` (`05`, `19`), modern `.xlsx` (`18`), and native **UCI `.arff`** (`09`). |
| **Imbalanced & Cost-Sensitive Learning** | Official **`5×FN + 1×FP` German Credit cost optimization** (`06`), `SMOTE` inside flat `imblearn` pipelines (`04`, `05`, `12`, `24`), `PR-AUC` optimization (`07`, `12`, `13`, `24`, `25`), **CRM Cumulative Gains & Revenue-at-Risk curves** (`07`, `11`). |
| **Advanced Modeling Diversity** | **`RandomForest` benchmarked in 25/25 projects**, plus `ExtraTrees`, `XGBoost`, `LightGBM`, `HistGradientBoosting`, `GradientBoosting`, `LogisticRegression` (L1/L2), `GaussianNB`/`MultinomialNB`/`ComplementNB`/`BernoulliNB`, `SVC`/`LinearSVC`, `KNN`, `MLP`, `Ridge`/`Lasso`/`ElasticNet`/`Huber`, `TransformedTargetRegressor(log1p)`, **`MultiOutputRegressor`** (`18`), and **Word+Char TF-IDF `ColumnTransformer` hybrids** (`21`, `22`). |
| **Chronological & Spatial Rigor** | **`TimeSeriesSplit` + unseen future-window holdout** (`17` unseen 2014, `23` final 20% future period), California spatial residual error maps (`15`), and 2D decision boundary galleries (`08`). |
| **Interpretability & Diagnostics** | Permutation importance, Brier probability calibration curves, learning curves, Welch t-test / Mann-Whitney U / Chi-Square / Kruskal-Wallis tests, normal Q-Q plots, normalized confusion matrices, and One-vs-Rest multiclass ROC curves. |

---

## Standard Project Structure & Repository Tree

Every single project follows one clean, self-contained layout:

```text
<project-slug>/
├── <project-slug>.ipynb        # Complete executed notebook with embedded plots & zero errors
├── README.md                   # Comprehensive docs (motivation, dataset audit, benchmarks, API, limitations)
├── predict.py                  # Standalone raw-input wrapper (on all feature-engineered pipelines)
├── data/                       # Downloaded public dataset (offline reproducible)
└── models/
    ├── best_model.joblib       # Compressed full sklearn Pipeline (zero custom pickle dependencies)
    └── model_metadata.json     # Schema, allowed ranges/categories, metrics, benchmarks & sample I/O
```

### All 25 Folders in This Repository

```text
AI/
├── 01-student-performance-prediction/  # Student Performance Prediction
├── 02-heart-disease-prediction/  # Heart Disease Prediction
├── 03-breast-cancer-diagnosis/  # Breast Cancer Diagnosis
├── 04-diabetes-risk-prediction/  # Diabetes Risk Prediction (includes predict.py)
├── 05-fetal-health-classification/  # Fetal Health Classification
├── 06-credit-risk-loan-default/  # Credit Risk & Loan Default Prediction
├── 07-bank-marketing-subscription/  # Bank Marketing Subscription Prediction
├── 08-banknote-authentication-detection/  # Banknote Authentication Detection
├── 09-phishing-website-detection/  # Phishing Website Detection
├── 10-network-intrusion-detection/  # Network Intrusion Detection (NSL-KDD)
├── 11-telco-customer-churn-prediction/  # Telco Customer Churn Prediction
├── 12-employee-attrition-prediction/  # Employee Attrition Prediction
├── 13-online-shopper-purchase-intent/  # Online Shopper Purchase Intent Prediction
├── 14-insurance-claim-cost-prediction/  # Insurance Claim Cost Prediction (includes predict.py)
├── 15-housing-price-prediction/  # California Housing Price Prediction (includes predict.py)
├── 16-wine-quality-prediction/  # Wine Quality Prediction (Red & White)
├── 17-air-quality-pm25-forecasting/  # Beijing Air Quality PM2.5 Prediction (includes predict.py)
├── 18-energy-efficiency-building-load/  # Building Energy Efficiency (Multi-Output)
├── 19-concrete-compressive-strength/  # Concrete Compressive Strength Prediction (includes predict.py)
├── 20-crop-recommendation-system/  # Precision Agriculture Crop Recommendation
├── 21-sms-spam-detection-nlp/  # SMS Spam Detection (NLP + Linguistic Features) (includes predict.py)
├── 22-airline-sentiment-analysis-nlp/  # US Airline Tweet Sentiment Analysis (NLP + Hybrid Features) (includes predict.py)
├── 23-bike-sharing-demand-forecasting/  # Bike Sharing Demand Forecasting (includes predict.py)
├── 24-predictive-maintenance-failure/  # Predictive Maintenance Failure Detection (includes predict.py)
├── 25-pulsar-star-detection/  # Pulsar Star Detection (HTRU2) (includes predict.py)
├── README.md                              # Flagship repository overview (this file)
├── requirements.txt                       # Shared Python dependencies
└── .gitignore
```

---

## Quickstart: Run Notebooks or Serve Any Model via FastAPI

### 1. Install Dependencies
```bash
git clone https://github.com/harikrishnank061/HK-AI-ML-Projects.git
cd HK-AI-ML-Projects
pip install -r requirements.txt
```

### 2. Run Any Notebook
```bash
cd 02-heart-disease-prediction
jupyter notebook 02-heart-disease-prediction.ipynb
```

### 3. Universal Python Snippet to Call Any of the 25 Models
```python
import importlib.util, json, os, joblib, pandas as pd

def run_project_prediction(slug: str, raw_payload: dict):
    meta = json.load(open(f"25-pulsar-star-detection/models/model_metadata.json", encoding="utf-8"))
    pred_py = f"25-pulsar-star-detection/predict.py"
    if os.path.exists(pred_py):
        spec = importlib.util.spec_from_file_location("proj_pred", pred_py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.predict_raw(raw_payload)
    model = joblib.load(f"25-pulsar-star-detection/models/best_model.joblib")
    df_in = pd.DataFrame([raw_payload])
    out = {"prediction": model.predict(df_in)[0].item() if hasattr(model.predict(df_in)[0], "item") else model.predict(df_in)[0]}
    if hasattr(model, "predict_proba"):
        out["probabilities"] = model.predict_proba(df_in)[0].tolist()
    return out

# Example: Predict CNC machine failure risk on project 24
meta24 = json.load(open("24-predictive-maintenance-failure/models/model_metadata.json", encoding="utf-8"))
print(run_project_prediction("24-predictive-maintenance-failure", meta24["sample_raw_input"]))
```

---

## Automated Audit & Verification Report

Every project in this repository passed an independent automated verification suite:

| Verification Check | Result |
| --- | --- |
| Complete projects verified | **`25 / 25 PASS`** |
| `nbformat` schema validation | **`25 / 25 Valid`** |
| Code-cell execution errors / tracebacks / unexecuted cells | **`0 errors · 0 tracebacks · 0 null cells`** |
| Embedded high-DPI PNG multi-panel figures | **`78 valid PNG figure blocks`** across **`310` cells** |
| `RandomForest` included in model benchmark | **`25 / 25 projects`** |
| Standalone `predict.py` raw-input wrappers tested in fresh subprocess | **`10 / 25 feature-engineered projects PASS`** |
| Fresh-process `joblib.load` + batch/edge-case inference (`min`/`median`/`max`) | **`25 / 25 PASS (0 NaNs)`** |
| Per-project README audit (sections, links, zero placeholders) | **`25 / 25 PASS`** |
| Total repository size (datasets + compressed models) | **`55.11 MB`** (`39.81 MB` data + `15.30 MB` models) |
| Largest single file (GitHub limit = 100 MB) | **`10-network-intrusion-detection\data\KDDTrain+.txt` (`18.22 MB`)** |

---

## Disclaimer & Attribution

All datasets are sourced from public academic and open benchmarks (**UCI Machine Learning Repository**, **NSL-KDD**, **IBM Sample Datasets**, **NIDDK**, **Twitter US Airline Sentiment**, and **California Housing Census**). Healthcare and financial notebooks are built strictly for **educational, research, and portfolio demonstration purposes** and are **not** certified medical or lending tools.
