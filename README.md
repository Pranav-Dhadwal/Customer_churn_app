# Customer Churn Prediction

An end-to-end machine learning pipeline for predicting customer churn on Telco data — with a Flask web app for single and batch predictions.

---

## Live demo

https://churn-predictor-1-5v7x.onrender.com

---

## Tech Stack

### Programming Language
- Python

### Data Handling
- Pandas
- NumPy

### Machine Learning
- Scikit-Learn
- XGBoost

### Data Visualization
- Matplotlib
- Seaborn

### Deployment & Web Framework
- Flask
- Docker
- Render

---

## Project Architecture

```
Customer_churn_project/
│
├── src/
│   ├── logger_exception.py          # Custom logger and exception handler
│   ├── utils.py                     # Shared utility functions (save/load objects)
│   │
│   ├── components/
│   │   ├── data_ingestion.py        # Reads Excel, converts to CSV, splits 80/20
│   │   ├── data_validation.py       # Schema checks, type validation, null/duplicate audit
│   │   ├── data_transformation.py   # Cleaning, scaling, one-hot encoding, numpy export
│   │   ├── model_selection.py       # Benchmarks multiple models, picks the champion
│   │   └── model_trainer.py         # Tunes XGBoost, optimizes decision threshold
│   │
│   └── pipeline/
│       ├── train_pipeline.py        # Orchestrates all 4 training phases end-to-end
│       └── predict_pipeline.py      # Loads model + rules, runs inference at serving time
│
├── artifacts/
│   ├── data/                        # Raw, train, and test CSV files
│   ├── transformed/                 # Processed numpy arrays (train.npy, test.npy)
│   ├── models/                      # Saved model (model.pkl)
│   ├── rules/                       # Schema, transformation config, scaling params, model columns
│   ├── reports/                     # Validation status, champion metadata, threshold
│   └── logs/                        # Timestamped execution logs
│
├── UI_templates/
│   ├── index.html                   # Landing page
│   ├── single_prediction.html       # Form-based single customer prediction
│   ├── batch_prediction.html        # CSV upload for bulk predictions
│   └── model_status.html            # Model performance dashboard
│
├── app.py                           # Flask application (4 routes)
├── eda.ipynb                        # Exploratory data analysis notebook
├── Dockerfile                       # Container setup
├── requirements.txt                 # Python dependencies
├── setup.py                         # Package configuration
```

---

## Pipeline Overview

The training pipeline runs in 4 sequential phases:

```
Phase 1: Data Ingestion
  └─ Reads Telco_customer_churn.xlsx → saves CSV → stratified 80/20 split

Phase 2: Data Transformation
  └─ Cleans Total Charges → validates against schema.yaml → standard scales
     numericals → one-hot encodes categoricals → exports train/test .npy arrays

Phase 3: Model Selection
  └─ Benchmarks XGBoost, GradientBoosting, RandomForest, LogisticRegression
     → selects champion by recall on churn class

Phase 4: Model Trainer
  └─ Tunes XGBoost with RandomizedSearchCV (30 iterations, 5-fold CV)
     → checks overfitting via train/CV recall gap (tolerance: 0.08)
     → finds optimal decision threshold via precision-recall curve
     → saves model.pkl + threshold.json
```

---

## Setup & Installation

**Prerequisites:** Python 3.13+

```bash
# 1. Clone the repository
git clone https://github.com/Pranav-Dhadwal/Customer_churn_app.git
cd Customer_churn_project

# 2. Create and activate virtual environment
python -m venv churn_env

# Windows
churn_env\Scripts\activate

# macOS / Linux
source churn_env/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install the project as a package
pip install -e .
```

---

## Running the Training Pipeline

```bash
python -m src.pipeline.train_pipeline
```

This will run all 4 phases and save artifacts to the `artifacts/` directory. Logs are written to `artifacts/logs/` with a timestamp.

You can also run individual components in isolation:

```bash
# Data ingestion only
python -m src.components.data_ingestion

# Data validation only
python -m src.components.data_validation

# Data transformation only
python -m src.components.data_transformation

# Model selection scouting only
python -m src.components.model_selection

# Final model training only
python -m src.components.model_trainer
```

---

## Running the Web App

```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

### App Routes

| Route | Method | Description |
|---|---|---|
| `/` | GET | Landing page |
| `/predict` | GET, POST | Single customer prediction form |
| `/batch_predict` | GET, POST | Upload CSV for bulk predictions |
| `/model_status` | GET | Model performance metrics dashboard |

---

## Input Features

The model uses 19 input features:

| Feature | Type | Description |
|---|---|---|
| Gender | Categorical | Male / Female |
| Senior Citizen | Categorical | Yes / No |
| Partner | Categorical | Yes / No |
| Dependents | Categorical | Yes / No |
| Tenure Months | Numerical | Months with the company |
| Phone Service | Categorical | Yes / No |
| Multiple Lines | Categorical | Yes / No / No phone service |
| Internet Service | Categorical | DSL / Fiber optic / No |
| Online Security | Categorical | Yes / No / No internet service |
| Online Backup | Categorical | Yes / No / No internet service |
| Device Protection | Categorical | Yes / No / No internet service |
| Tech Support | Categorical | Yes / No / No internet service |
| Streaming TV | Categorical | Yes / No / No internet service |
| Streaming Movies | Categorical | Yes / No / No internet service |
| Contract | Categorical | Month-to-month / One year / Two year |
| Paperless Billing | Categorical | Yes / No |
| Payment Method | Categorical | Electronic check / Mailed check / Bank transfer / Credit card |
| Monthly Charges | Numerical | Monthly bill amount ($) |
| Total Charges | Numerical | Total amount charged ($) |

---

## Model Details

- **Algorithm:** XGBoost Classifier
- **Tuning:** RandomizedSearchCV — 30 iterations, 5-fold stratified cross-validation
- **Objective:** Maximise recall on the churn class (`scale_pos_weight` handles class imbalance)
- **Threshold:** Optimised via precision-recall curve (saved to `artifacts/reports/threshold.json`)
- **Overfitting guard:** Pipeline halts if train recall − CV recall > 0.08

---

## Dependencies

| Package | Purpose |
|---|---|
| pandas, numpy | Data processing |
| scikit-learn | Model evaluation, preprocessing, cross-validation |
| xgboost | Champion model |
| openpyxl | Reading Excel source data |
| flask, gunicorn | Web application server |
| matplotlib, seaborn | EDA visualisations |
| pyyaml | Schema and config loading |

Install all with:
```bash
pip install -r requirements.txt
```

---

## Dataset

**Source:** IBM Telco Customer Churn Dataset
https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset
**Size:** ~7,000 customers, 33 columns  
**Target:** `Churn Value` (1 = churned, 0 = retained)  
**Class imbalance:** ~26% churn rate — handled via `scale_pos_weight` in XGBoost

---