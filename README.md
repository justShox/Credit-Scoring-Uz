# Credit Scoring Model — Uzbekistan

A machine learning pipeline to predict whether a loan applicant will default, built on real contract and client data.

---

## Problem Statement

Predict if a client is **defaulted** based on their profile, contract details, and payment history.

**Default is defined as:**
- `cumulative_delays > 90` days, OR
- `sorovnoma_status` in `[2, 4]` (Monitoring bekor qilindi / Komitet bekor qildi)

---

## Project Structure

```
credit_scoring/
│
├── data/
│   ├── raw/                        # Original CSV files
│   └── processed/                  # Cleaned and featured data
│       ├── data_with_target.csv
│       └── data_preprocessed.csv
│
├── notebooks/
│   ├── 01_eda.ipynb                # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb      # Feature Engineering & Preprocessing
│   └── 03_modeling.ipynb           # Model Training & Evaluation
│
├── models/
│   ├── best_model.pkl              # Trained Random Forest model
│   └── scaler.pkl                  # Fitted StandardScaler
│
├── reports/
│   └── 10_feature_importance.png   # Feature importance plot
│
├── requirements.txt
└── README.md
```

---

## Dataset

| Column | Description |
|---|---|
| `birth_date` | Client date of birth |
| `jins` | Gender |
| `viloyat_id` | Region ID |
| `tuman_id` | District ID |
| `mfy_id` | Mahalla ID |
| `sorovnoma_status` | Application status |
| `oila_status` | Marital status |
| `oila_azo_soni` | Family size |
| `oila_home_type` | Home type |
| `oila_main_xarajat` | Main family expenses |
| `work_type` | Employment type |
| `work_salary` | Monthly salary |
| `tovars_amount` | Total goods amount |
| `contract_kmuddati_months` | Contract duration in months |
| `contract_summa` | Contract amount |
| `cumulative_delays` | Total days of payment delay |

---

## Key Findings from EDA

- **91%** of data is from one region → `viloyat_id` dropped
- **8,086** unissued contracts have **75% default rate**
- Younger clients default more: under 25 → **58% default rate**
- `contract_kmuddati_months` strongest correlation with default (-0.52)
- `work_salary` very weak signal (0.03 correlation)

---

## Modeling Results

| Model | R1 AUC (no weight) | R2 AUC (balanced + CV) |
|---|---|---|
| Logistic Regression | 0.7998 | 0.7938 |
| Gradient Boosting | 0.8454 | 0.8537 |
| **Random Forest** | **0.8510** | **0.8606** |

**Best Model: Random Forest + class_weight='balanced'**

| Metric | Score |
|---|---|
| ROC-AUC | 0.8606 |
| Precision | 0.7738 |
| Recall | 0.7334 |
| F1 | 0.7529 |

---

## Top Features

1. `tovars_amount` — total goods value
2. `contract_summa` — loan amount
3. `contract_kmuddati_months` — contract duration
4. `age` — client age
5. `work_salary` — monthly salary

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place raw data in data/raw/data.csv

# 3. Run notebooks in order
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/02_preprocessing.ipynb
jupyter notebook notebooks/03_modeling.ipynb
```

---

## Requirements

See `requirements.txt`