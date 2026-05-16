# 🔄 Customer Churn Prediction — MLOps Pipeline

A production-grade end-to-end MLOps pipeline for predicting customer churn using the IBM Telco dataset. Built with XGBoost, MLflow, FastAPI, and Evidently AI.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Pipeline Components](#-pipeline-components)
  - [1. Data Preprocessing](#1-data-preprocessing)
  - [2. Model Training](#2-model-training)
  - [3. Model Evaluation](#3-model-evaluation)
  - [4. REST API](#4-rest-api)
  - [5. Drift Monitoring](#5-drift-monitoring)
  - [6. Testing](#6-testing)
  - [7. CI/CD](#7-cicd)
- [API Reference](#-api-reference)
- [MLflow Experiment Tracking](#-mlflow-experiment-tracking)
- [Dataset](#-dataset)
- [Model Details](#-model-details)
- [Project Results](#-project-results)
- [Makefile Commands](#-makefile-commands)

---

## 🎯 Project Overview

This project implements a complete MLOps lifecycle for a **customer churn prediction** model:

- **Problem**: Predict which telecom customers are likely to cancel their subscription
- **Dataset**: IBM Telco Customer Churn (7,043 customers, 21 features)
- **Model**: XGBoost classifier with class-imbalance handling
- **Serving**: FastAPI REST API with single and batch prediction endpoints
- **Tracking**: MLflow experiment tracking with model registry
- **Monitoring**: Evidently AI data drift detection
- **Testing**: 48 automated tests across preprocessing, prediction, and API layers
- **CI/CD**: GitHub Actions pipeline for automated testing and retraining

---

## 🛠 Tech Stack

| Category | Technology | Version |
|---|---|---|
| Language | Python | 3.11+ |
| ML Framework | XGBoost | ≥ 2.0.0 |
| ML Utilities | scikit-learn | ≥ 1.4.0 |
| Data Processing | pandas, numpy | ≥ 2.0.0, ≥ 1.26.0 |
| Experiment Tracking | MLflow | ≥ 2.12.0 |
| API Framework | FastAPI + Uvicorn | ≥ 0.110.0 |
| Data Validation | Pydantic | ≥ 2.0.0 |
| Drift Monitoring | Evidently AI | ≥ 0.4.0 |
| Testing | pytest | ≥ 8.0.0 |
| Serialization | joblib | latest |
| Visualization | matplotlib | ≥ 3.8.0 |

---

## 📁 Project Structure

```
churn_mlops/
│
├── data/
│   ├── raw/                          # Raw CSV dataset (not committed to Git)
│   └── processed/                    # Processed numpy arrays (generated)
│       └── plots/                    # Evaluation plots
│
├── models/                           # Saved model and preprocessor (generated)
│   ├── xgb_model.joblib
│   └── preprocessor.joblib
│
├── src/
│   ├── config.py                     # All constants, paths, hyperparameters
│   ├── preprocess.py                 # Data cleaning and feature engineering
│   ├── train.py                      # Model training + MLflow logging
│   ├── evaluate.py                   # Metrics, plots, threshold analysis
│   └── predict.py                    # Inference module
│
├── api/
│   ├── app.py                        # FastAPI application
│   └── schemas.py                    # Pydantic request/response models
│
├── monitoring/
│   └── drift_report.py               # Evidently drift detection
│
├── tests/
│   ├── test_preprocess.py            # 13 preprocessing tests
│   ├── test_predict.py               # 15 prediction unit tests
│   └── test_api.py                   # 20 API integration tests
│
├── .github/
│   └── workflows/
│       └── ci.yml                    # GitHub Actions CI/CD pipeline
│
├── Makefile                          # Convenience commands
├── requirements.txt                  # Python dependencies
├── pytest.ini                        # pytest configuration
└── README.md                         # This file
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- Git
- A Kaggle account (to download the dataset)

### Step 1 — Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/churn-mlops.git
cd churn_mlops
```

### Step 2 — Create and activate virtual environment

```bash
# Create
python -m venv churn-mlops

# Activate (Windows)
churn-mlops\Scripts\activate

# Activate (Mac/Linux)
source churn-mlops/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download the dataset

Create a file called `download_data.py` in the project root:

```python
import kagglehub, shutil, os
path = kagglehub.dataset_download('blastchar/telco-customer-churn')
src = os.path.join(path, 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
shutil.copy(src, os.path.join('data', 'raw', 'WA_Fn-UseC_-Telco-Customer-Churn.csv'))
print('Dataset ready.')
```

Then run:

```bash
pip install kagglehub
python download_data.py
```

### Step 5 — Run the full pipeline

```bash
# Preprocess data
python src/preprocess.py

# Train model (5 experiments)
python src/train.py

# Evaluate model
python src/evaluate.py

# Start API
set PYTHONPATH=path\to\churn_mlops\api;path\to\churn_mlops\src  # Windows
export PYTHONPATH=path/to/churn_mlops/api:path/to/churn_mlops/src  # Mac/Linux

uvicorn api.app:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for the interactive Swagger UI.

---

## 🔧 Pipeline Components

### 1. Data Preprocessing

**File:** `src/preprocess.py`

Handles the complete data preparation pipeline:

- Loads the raw IBM Telco CSV
- Converts `TotalCharges` from string to numeric (11 new customers have blank values → filled with 0)
- Encodes the target column: `Yes → 1`, `No → 0`
- Drops `customerID` (surrogate key with no predictive value)
- Creates **stratified train / validation / test splits** (70% / 10% / 20%)
- Builds a `ColumnTransformer` with:
  - **Numerical**: `SimpleImputer(median)` → `StandardScaler`
  - **Categorical**: `SimpleImputer(most_frequent)` → `OrdinalEncoder`
- Fits the preprocessor **on training data only** to prevent data leakage
- Saves processed arrays to `data/processed/` and preprocessor to `models/`

> **Why OrdinalEncoder over OneHotEncoder?**  
> Tree-based models split on thresholds — they don't assume linear relationships. OneHotEncoding explodes the feature space unnecessarily. OrdinalEncoder keeps each categorical as a single integer column, which is sufficient for XGBoost to learn arbitrary splits while keeping feature importances interpretable.

```bash
python src/preprocess.py
```

**Output:**
```
Split train | n= 5634 | churn rate=26.48%
Split val   | n=  704 | churn rate=26.42%
Split test  | n= 1409 | churn rate=26.40%
```

---

### 2. Model Training

**File:** `src/train.py`

Runs **5 deterministic hyperparameter trials** and logs everything to MLflow:

| Trial | Configuration |
|---|---|
| Trial 1 | Default baseline (n=200, depth=4, lr=0.1) |
| Trial 2 | Slow learner (n=100, lr=0.05) |
| Trial 3 | Deep trees (n=300, depth=6) |
| Trial 4 | Aggressive subsampling (subsample=0.6) |
| Trial 5 | Shallow + fast (depth=3, lr=0.2) |

**MLflow logs per run:**
- All hyperparameters
- Validation metrics at threshold 0.5 and 0.3
- ROC-AUC and PR-AUC
- Feature importance CSV artifact
- Registered model in MLflow Model Registry

```bash
python src/train.py
```

**View experiments in MLflow UI:**
```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000
```
Open `http://localhost:5000`

---

### 3. Model Evaluation

**File:** `src/evaluate.py`

Loads the best model from MLflow and evaluates it on the held-out test set:

- Computes metrics at thresholds: `[0.3, 0.4, 0.5, 0.6]`
- Prints a threshold comparison table
- Recommends the optimal threshold based on F1 score
- Generates 3 plots saved to `data/processed/plots/`:

| Plot | Description |
|---|---|
| `roc_curve.png` | ROC curve with AUC score and operating point |
| `confusion_matrix.png` | Heatmap with counts and percentages |
| `feature_importance.png` | Top 15 features with importance gradient |

**Metrics computed:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, specificity, NPV

```bash
python src/evaluate.py
```

---

### 4. REST API

**Files:** `api/app.py`, `api/schemas.py`

A production-ready FastAPI application with full input validation, error handling, and logging.

#### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Single customer churn prediction |
| `POST` | `/predict/batch` | Batch prediction (up to 100 customers) |
| `GET` | `/health` | API health check |
| `GET` | `/model/info` | Model metadata and top feature importances |
| `GET` | `/docs` | Interactive Swagger UI (auto-generated) |

#### Risk Levels

| Probability | Risk Level |
|---|---|
| < 30% | 🟢 Low |
| 30% – 50% | 🟡 Medium |
| 50% – 70% | 🟠 High |
| > 70% | 🔴 Very High |

#### Starting the API

```bash
# Windows
set PYTHONPATH=D:\path\to\churn_mlops\api;D:\path\to\churn_mlops\src
uvicorn api.app:app --reload --port 8000

# Mac/Linux
export PYTHONPATH=/path/to/churn_mlops/api:/path/to/churn_mlops/src
uvicorn api.app:app --reload --port 8000
```

#### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.70,
    "TotalCharges": 1028.40
  }'
```

#### Example Response

```json
{
  "churn_probability": 0.7823,
  "churn_prediction": true,
  "risk_level": "Very High",
  "risk_factors": [
    "Contract: Month-to-month",
    "MonthlyCharges: 85.7",
    "tenure: 12"
  ],
  "recommendation": "URGENT: Month-to-month customer with $85.70/mo and only 12 months tenure. Offer a 20% discount to switch to a 1-year contract immediately.",
  "model_version": "xgb-1778918515"
}
```

#### Error Handling

| Status Code | Meaning |
|---|---|
| `200` | Successful prediction |
| `422` | Invalid input (e.g. negative tenure, missing field) |
| `500` | Internal model error |
| `503` | Model not loaded — run preprocessing and training first |

---

### 5. Drift Monitoring

**File:** `monitoring/drift_report.py`

Simulates and detects data drift using Evidently AI:

**Drift injected to simulate 6 months post-deployment:**
- `MonthlyCharges × 1.5` for 30% of rows — simulates a price increase
- `tenure + 12` for 20% of rows — simulates an ageing customer base

Generates an HTML report with:
- Per-feature drift scores
- Data quality summary
- Distribution comparisons (reference vs current)

```bash
python monitoring/drift_report.py
```

Opens `monitoring/drift_report.html` automatically in your browser.

---

### 6. Testing

**48 automated tests** across three test files:

```bash
pytest tests/ -v
```

| Test File | Tests | Coverage |
|---|---|---|
| `test_preprocess.py` | 13 | Data loading, splits, stratification, no-leakage |
| `test_predict.py` | 15 | Risk levels, single/batch prediction, mock model |
| `test_api.py` | 20 | All endpoints, validation errors, edge cases |

**Key test scenarios:**
- Churn rate within 2% across all splits (stratification check)
- No NaN values after preprocessing
- Preprocessor fitted only on training data (leakage prevention)
- API returns 422 for invalid inputs (negative tenure, missing fields)
- Batch endpoint rejects more than 100 customers
- All endpoints return correct response shapes

```
============= 48 passed in 27.91s =============
```

---

### 7. CI/CD

**File:** `.github/workflows/ci.yml`

Runs automatically on every push and pull request to `main`:

```
Push to GitHub
     ↓
Checkout code
     ↓
Setup Python 3.11
     ↓
Cache pip packages
     ↓
Install dependencies
     ↓
Lint with flake8
     ↓
Run pytest (48 tests)
     ↓
Upload coverage report
     ↓
[main branch only] Download dataset → Preprocess → Retrain
     ↓
Upload MLflow artifacts
```

**Required GitHub Secrets** (for automatic retraining on main):
- `KAGGLE_USERNAME` — your Kaggle username
- `KAGGLE_KEY` — your Kaggle API token

Add these at: `GitHub repo → Settings → Secrets and variables → Actions → New repository secret`

---

## 📡 API Reference

### POST /predict

**Request body:** `CustomerFeatures`

| Field | Type | Constraints | Description |
|---|---|---|---|
| `gender` | string | — | "Male" or "Female" |
| `SeniorCitizen` | int | 0 or 1 | Senior citizen flag |
| `Partner` | string | — | "Yes" or "No" |
| `Dependents` | string | — | "Yes" or "No" |
| `tenure` | int | 0–100 | Months with the company |
| `PhoneService` | string | — | "Yes" or "No" |
| `MultipleLines` | string | — | "Yes", "No", or "No phone service" |
| `InternetService` | string | — | "DSL", "Fiber optic", or "No" |
| `OnlineSecurity` | string | — | "Yes", "No", or "No internet service" |
| `OnlineBackup` | string | — | "Yes", "No", or "No internet service" |
| `DeviceProtection` | string | — | "Yes", "No", or "No internet service" |
| `TechSupport` | string | — | "Yes", "No", or "No internet service" |
| `StreamingTV` | string | — | "Yes", "No", or "No internet service" |
| `StreamingMovies` | string | — | "Yes", "No", or "No internet service" |
| `Contract` | string | — | "Month-to-month", "One year", "Two year" |
| `PaperlessBilling` | string | — | "Yes" or "No" |
| `PaymentMethod` | string | — | "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)" |
| `MonthlyCharges` | float | ≥ 0 | Monthly bill amount |
| `TotalCharges` | float | ≥ 0 | Total billed amount |

**Response:** `PredictionResponse`

| Field | Type | Description |
|---|---|---|
| `churn_probability` | float | Probability of churn (0–1) |
| `churn_prediction` | bool | Binary prediction at operating threshold |
| `risk_level` | string | "Low", "Medium", "High", or "Very High" |
| `risk_factors` | list[str] | Top 3 features driving the prediction |
| `recommendation` | string | Tailored business action |
| `model_version` | string | Model identifier |

---

## 📊 MLflow Experiment Tracking

All training runs are tracked in a local SQLite database (`mlruns.db`).

**Start the MLflow UI:**
```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000
```

Open `http://localhost:5000` to see:
- All 5 hyperparameter trial runs
- Metric comparison charts (ROC-AUC, F1, Precision, Recall)
- Hyperparameter values per run
- Feature importance artifacts
- Registered model versions

---

## 📦 Dataset

**IBM Telco Customer Churn**

- **Source:** [Kaggle — blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Rows:** 7,043 customers
- **Columns:** 21 (20 features + 1 target)
- **Target:** `Churn` — whether the customer left in the last month
- **Class distribution:** ~73% No Churn / ~27% Churn (imbalanced)

**Key features:**
- Demographics: gender, SeniorCitizen, Partner, Dependents
- Services: PhoneService, InternetService, StreamingTV, etc.
- Account: tenure, Contract, PaymentMethod, MonthlyCharges, TotalCharges

---

## 🤖 Model Details

**Algorithm:** XGBoost Classifier

**Class imbalance handling:**  
`scale_pos_weight = 2.7` — tells XGBoost to penalise misclassifying churners ~2.7× more than non-churners, compensating for the 73/27 class split without oversampling.

**Default hyperparameters:**

```python
{
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 2.7,
    "eval_metric": "logloss",
    "random_state": 42
}
```

**Operating threshold:** 0.5 (default)  
> In production, tune this based on business costs — the cost of missing a churner (false negative) vs the cost of unnecessary retention spend (false positive).

**Top predictive features** (by XGBoost feature importance):
1. `tenure` — longer tenure = lower churn risk
2. `Contract` — month-to-month customers churn at ~3× the rate of annual contracts
3. `MonthlyCharges` — higher charges correlate with higher churn
4. `TotalCharges` — proxy for customer lifetime value
5. `InternetService` — Fiber optic customers churn more than DSL

---

## 📈 Project Results

| Metric | Value (threshold=0.5) |
|---|---|
| ROC-AUC | ~0.845 |
| PR-AUC | ~0.670 |
| Accuracy | ~0.800 |
| Precision | ~0.660 |
| Recall | ~0.730 |
| F1 Score | ~0.693 |

*Exact values vary by trial — check MLflow UI for precise per-run metrics.*

---

## ⚙️ Makefile Commands

```bash
make install        # Install all dependencies
make preprocess     # Run data preprocessing
make train          # Train model with 5 hyperparameter trials
make evaluate       # Evaluate model on test set, generate plots
make serve          # Start FastAPI server on port 8000
make test           # Run all 48 tests
make test-cov       # Run tests with coverage report
make mlflow-ui      # Open MLflow UI on port 5000
make drift-report   # Generate Evidently drift report
make pipeline       # Run preprocess + train + evaluate in sequence
make clean          # Remove generated files (processed data, models, mlruns.db)
```

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes
4. Run the tests: `pytest tests/ -v`
5. Commit: `git commit -m "Add your feature"`
6. Push: `git push origin feature/your-feature-name`
7. Open a Pull Request


---

