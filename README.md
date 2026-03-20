# AI-Powered Media Sales Dashboard

A Streamlit application that uses machine learning to predict campaign performance across media channels and recommend optimal media mix allocation. Built as a technical demonstration of applied AI in media sales strategy.

## Overview

This dashboard addresses a core challenge in media sales: predicting how a campaign will perform across different channel combinations before committing budget. It combines synthetic data generation, a Random Forest ML model, and constrained optimization to provide three capabilities:

1. **Campaign Planner** — Configure a campaign (industry, budget, audience, timing) and set channel allocation with interactive sliders. The ML model predicts impressions, CPM, CTR, conversion rate, and ROAS. An AI recommendation engine suggests channel reallocation moves to improve performance.

2. **Portfolio Analyzer** — Upload past campaign data (or explore the built-in sample dataset) with interactive visualizations: budget vs. ROAS scatter plots, industry box plots, channel efficiency correlations, and top/bottom performer breakdowns.

3. **Media Mix Optimizer** — Given a fixed budget and optional constraints (e.g., "minimum 20% linear TV"), uses scipy's SLSQP optimizer to find the channel allocation that maximizes predicted ROAS. Shows before/after comparisons with delta metrics.

## Quick Start

```bash
# One-command setup: creates venv, installs deps, generates data, trains model, launches app
chmod +x run.sh && ./run.sh
```

Or step by step:

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python data/generate_data.py
python model/train.py
streamlit run app.py
```

## Project Structure

```
media-sales-dashboard/
├── app.py                    # Streamlit application (3 tabs)
├── data/
│   ├── generate_data.py      # Synthetic campaign data generator (~3,000 records)
│   ├── campaigns.csv          # Generated dataset (created by generate_data.py)
│   └── __init__.py
├── model/
│   ├── train.py              # Random Forest training pipeline
│   ├── model.joblib           # Trained model (created by train.py)
│   ├── scaler.joblib          # Fitted StandardScaler
│   ├── feature_columns.json   # Feature column order for prediction
│   └── __init__.py
├── requirements.txt
├── run.sh                    # One-command setup & launch script
└── README.md
```

## Technical Details

### Data Generation
- 3,000 synthetic campaign records with realistic relationships between features and targets
- 8 industry verticals, 6 media channels, 4 audience segments, 4 market tiers
- Budgets follow a log-normal distribution ($25K–$5M)
- Performance metrics derived from channel CPM baselines, audience propensity models, and seasonal effects

### Model
- **Algorithm:** MultiOutputRegressor wrapping RandomForestRegressor (200 trees, max depth 15)
- **Feature engineering:** log-transformed budget, exploded channel mix percentages, one-hot encoded categoricals
- **Targets:** impressions, CPM, CTR, conversion rate, ROAS (5 simultaneous predictions)
- **Validation:** train/test split with per-target R² evaluation

### Optimization
- **Method:** Sequential Least Squares Programming (SLSQP) via scipy.optimize
- **Objective:** maximize predicted ROAS
- **Constraints:** allocations sum to 100%, per-channel minimum bounds, non-negativity

## Tech Stack

- **Frontend:** Streamlit, Plotly
- **ML:** scikit-learn (Random Forest, StandardScaler)
- **Optimization:** scipy.optimize (SLSQP)
- **Data:** pandas, numpy

## Author

**CJ Fleming** — Media sales leader with 15+ years of experience across linear TV, digital, and emerging platforms. Columbia University AI certification. This project demonstrates the intersection of media sales domain expertise and applied machine learning.
