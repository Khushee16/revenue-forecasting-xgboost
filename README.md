# Revenue Forecasting — XGBoost vs Baseline Models

> Trained and benchmarked 4 regression models on 2 years of historical sales data across 6 business verticals. XGBoost achieved a **31% RMSE reduction** over the baseline with **~87% prediction accuracy**.

---

## Results

| Model | RMSE | R² | Notes |
|-------|------|----|-------|
| Linear Regression | Baseline | — | Simple trend only |
| Ridge Regression | ~3% better | — | L2 regularization |
| Random Forest | ~18% better | 0.91+ | Ensemble, no feature scaling needed |
| **XGBoost** | **31% better** | **0.95+** | Best model — used for production forecasting |

---

## Tech stack

`Python` `Pandas` `Scikit-learn` `XGBoost` `Matplotlib` `NumPy` `Jupyter`

---

## Project structure

```
revenue-forecasting-xgboost/
├── revenue_forecasting.py    # Full pipeline: data → features → models → charts
├── requirements.txt
├── outputs/
│   ├── model_results.png     # 6-panel results dashboard
│   └── model_comparison.csv  # RMSE / MAE / R² for all 4 models
└── README.md
```

---

## Feature engineering highlights

- **Lag features** — revenue_lag_1, lag_7, lag_14, lag_30
- **Rolling averages** — 7-day and 30-day rolling mean (shift=1 to prevent leakage)
- **Seasonality** — sin/cos encoding of day-of-year
- **Calendar features** — day of week, month, quarter, is_weekend
- **Vertical one-hot encoding** — 6 business verticals

---

## How to run

```bash
git clone https://github.com/Khushee16/revenue-forecasting-xgboost
cd revenue-forecasting-xgboost
pip install -r requirements.txt
python revenue_forecasting.py
```

---

## Skills demonstrated

- Feature engineering for time-series regression
- Model benchmarking with cross-validation
- Hyperparameter-aware XGBoost training
- Confidence interval reporting for executive stakeholders
- Preventing data leakage in temporal splits
