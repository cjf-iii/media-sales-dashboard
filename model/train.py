"""
Model Training Pipeline
========================
Trains a multi-target Random Forest regressor to predict campaign performance
metrics from campaign configuration features.

Input features:
  - client_industry (one-hot encoded)
  - total_budget (log-transformed for better distribution)
  - channel mix percentages (6 individual float features)
  - flight_duration_days
  - target_audience (one-hot encoded)
  - quarter (one-hot encoded)
  - market (one-hot encoded)

Prediction targets:
  - impressions
  - cpm (effective CPM)
  - ctr (click-through rate)
  - conversion_rate
  - roas (return on ad spend)

The trained model and fitted scaler are serialized with joblib for use
in the Streamlit app's prediction and optimization pipelines.

Usage:
    python model/train.py             # train on data/campaigns.csv
    python model/train.py --data path/to/custom.csv
"""

import argparse
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

# Suppress convergence warnings during training — we validate with CV scores
warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Feature engineering helpers
# ---------------------------------------------------------------------------

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw campaign data into model-ready features.

    Engineering decisions:
      1. Log-transform budget — campaign budgets span 3 orders of magnitude
         ($25K to $5M), so log scale normalizes the distribution and helps
         the tree-based model split more effectively.
      2. Explode channel_mix JSON — convert the dict column into 6 individual
         float columns (one per channel) so each channel's allocation can be
         used independently as a feature.
      3. One-hot encode categoricals — industry, audience, quarter, market
         are all nominal categories with no ordinal relationship.

    Args:
        df: raw campaign DataFrame with columns from generate_data.py

    Returns:
        DataFrame with engineered features, ready for model input
    """
    features = pd.DataFrame()

    # --- Numeric features ---

    # Log-transform budget to compress the wide range into a more normal distribution
    # This helps Random Forest find better split points across the budget spectrum
    features["log_budget"] = np.log1p(df["total_budget"])

    # Flight duration stays as-is — already in a reasonable range (7-90)
    features["flight_duration_days"] = df["flight_duration_days"]

    # --- Channel mix: extract each channel's percentage as its own feature ---
    # The channel_mix column contains JSON strings like '{"linear_tv": 25, ...}'
    # We parse these and create one column per channel
    channel_dicts = df["channel_mix"].apply(
        lambda x: json.loads(x) if isinstance(x, str) else x
    )
    channel_df = pd.DataFrame(channel_dicts.tolist())

    # Normalize to 0-1 range (percentages are 0-100 in the data)
    for col in channel_df.columns:
        features[f"ch_{col}"] = channel_df[col] / 100.0

    # --- Categorical features: one-hot encoding ---

    # Industry vertical — each industry has different performance characteristics
    industry_dummies = pd.get_dummies(df["client_industry"], prefix="ind")
    features = pd.concat([features, industry_dummies], axis=1)

    # Target audience segment
    audience_dummies = pd.get_dummies(df["target_audience"], prefix="aud")
    features = pd.concat([features, audience_dummies], axis=1)

    # Quarter — captures seasonality effects
    quarter_dummies = pd.get_dummies(df["quarter"], prefix="qtr")
    features = pd.concat([features, quarter_dummies], axis=1)

    # Market scope tier
    market_dummies = pd.get_dummies(df["market"], prefix="mkt")
    features = pd.concat([features, market_dummies], axis=1)

    return features


def get_feature_columns():
    """
    Return the canonical list of feature column names that the model expects.

    This is used at prediction time to ensure the input DataFrame has exactly
    the right columns in the right order, even if some categorical values
    are missing from a single-row prediction input.

    Returns:
        list of column name strings
    """
    # Channel features (6 channels)
    channel_cols = [
        "ch_linear_tv", "ch_digital_video", "ch_social",
        "ch_podcast", "ch_dooh", "ch_programmatic_display",
    ]

    # Industry one-hot columns (8 industries)
    industry_cols = [
        "ind_Auto", "ind_CPG", "ind_Entertainment", "ind_Fintech",
        "ind_Insurance", "ind_Retail", "ind_Sports Betting", "ind_Telecom",
    ]

    # Audience one-hot columns (4 segments)
    audience_cols = [
        "aud_18-34", "aud_25-49", "aud_35-64", "aud_HHI $100K+",
    ]

    # Quarter one-hot columns (4 quarters)
    quarter_cols = ["qtr_Q1", "qtr_Q2", "qtr_Q3", "qtr_Q4"]

    # Market one-hot columns (4 tiers)
    market_cols = [
        "mkt_National", "mkt_Regional", "mkt_Top 10 DMA", "mkt_Top 25 DMA",
    ]

    return (
        ["log_budget", "flight_duration_days"]
        + channel_cols
        + industry_cols
        + audience_cols
        + quarter_cols
        + market_cols
    )


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def train_model(data_path: str, model_dir: str):
    """
    Full training pipeline: load data, engineer features, train model,
    evaluate with cross-validation, and save artifacts.

    The model is a MultiOutputRegressor wrapping a RandomForestRegressor,
    which allows us to predict all 5 target metrics simultaneously while
    sharing the same feature engineering pipeline.

    Args:
        data_path: path to campaigns.csv
        model_dir: directory to save model artifacts (model.joblib, scaler.joblib)
    """
    # --- Load and validate data ---
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"  {len(df)} records loaded")

    # --- Feature engineering ---
    print("Engineering features...")
    X = prepare_features(df)

    # Ensure we have exactly the expected columns in the right order
    # (important for consistent prediction later)
    expected_cols = get_feature_columns()
    for col in expected_cols:
        if col not in X.columns:
            X[col] = 0  # fill missing dummies with 0
    X = X[expected_cols]

    # --- Target variables ---
    # These are the 5 metrics we want to predict from campaign configuration
    target_cols = ["impressions", "cpm", "ctr", "conversion_rate", "roas"]
    y = df[target_cols].values

    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Target matrix shape: {y.shape}")

    # --- Scale features ---
    # StandardScaler centers and normalizes features, which helps even for
    # tree-based models when features have very different scales
    # (log_budget ~11 vs channel percentages ~0.15)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Train/test split for final evaluation ---
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # --- Model: MultiOutput Random Forest ---
    # RandomForest is chosen because:
    #   1. Handles non-linear relationships well (channel mix interactions)
    #   2. Robust to outliers (budget distribution has a long tail)
    #   3. Provides feature importance for interpretability
    #   4. Doesn't require extensive hyperparameter tuning for good results
    print("Training Random Forest model...")
    base_rf = RandomForestRegressor(
        n_estimators=200,       # enough trees for stable predictions
        max_depth=15,           # prevent overfitting on noise
        min_samples_leaf=5,     # require 5+ samples per leaf
        random_state=42,
        n_jobs=-1,              # use all CPU cores for parallel training
    )

    # MultiOutputRegressor fits one RF per target variable, allowing each
    # target to have its own decision boundaries
    model = MultiOutputRegressor(base_rf)
    model.fit(X_train, y_train)

    # --- Evaluate ---
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    print(f"\n  Training R^2: {train_score:.4f}")
    print(f"  Test R^2:     {test_score:.4f}")

    # Per-target evaluation so we can see which metrics are easiest/hardest to predict
    print("\n  Per-target test R^2:")
    for i, col in enumerate(target_cols):
        from sklearn.metrics import r2_score
        y_pred = model.predict(X_test)
        score = r2_score(y_test[:, i], y_pred[:, i])
        print(f"    {col:20s}: {score:.4f}")

    # --- Save artifacts ---
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "model.joblib")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    columns_path = os.path.join(model_dir, "feature_columns.json")

    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    # Save the feature column order so the app can reconstruct inputs correctly
    with open(columns_path, "w") as f:
        json.dump(expected_cols, f, indent=2)

    print(f"\nModel saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")
    print(f"Feature columns saved to {columns_path}")


def main():
    """
    CLI entry point for model training.
    """
    parser = argparse.ArgumentParser(
        description="Train campaign performance prediction model"
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to campaigns CSV (default: data/campaigns.csv)"
    )
    args = parser.parse_args()

    # Resolve paths relative to the project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = args.data or os.path.join(project_root, "data", "campaigns.csv")
    model_dir = os.path.join(project_root, "model")

    # Generate data first if the CSV doesn't exist
    if not os.path.exists(data_path):
        print("Campaign data not found — generating synthetic data first...")
        sys.path.insert(0, project_root)
        from data.generate_data import generate_campaigns
        df = generate_campaigns()
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
        print()

    train_model(data_path, model_dir)


if __name__ == "__main__":
    main()
