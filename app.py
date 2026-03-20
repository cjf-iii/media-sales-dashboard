"""
AI-Powered Media Sales Dashboard
==================================
A Streamlit application that uses ML to predict campaign performance across
media channels and recommend optimal media mix allocation.

Three main tabs:
  1. Campaign Planner — configure a campaign and get performance predictions
  2. Portfolio Analyzer — upload/analyze past campaign data with visualizations
  3. Media Mix Optimizer — find the optimal channel allocation for a given budget

Built by CJ Fleming as a portfolio demonstration of applied AI in media sales.

Usage:
    streamlit run app.py
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Path setup — ensure imports work regardless of how the app is launched
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.generate_data import (
    CHANNELS, INDUSTRIES, MARKETS, QUARTER_EFFECTS, TARGET_AUDIENCES,
)
from model.train import get_feature_columns, prepare_features


# ---------------------------------------------------------------------------
# Page configuration — must be the first Streamlit command
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Media Sales Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Custom CSS for a polished, professional dashboard appearance
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Tighten up the top padding so the header is prominent */
    .block-container { padding-top: 1.5rem; }

    /* Metric card styling — clean borders with subtle shadows */
    div[data-testid="metric-container"] {
        background-color: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 12px 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }

    /* Tab styling — larger text for the main navigation */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.05rem;
        font-weight: 500;
        padding: 10px 24px;
    }

    /* Slider label readability */
    .stSlider label { font-weight: 500; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model loading — cached so it only runs once per session
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """
    Load the trained model, scaler, and feature column list from disk.

    Uses Streamlit's cache_resource decorator to ensure the model is only
    loaded once and shared across all users/sessions, avoiding repeated
    disk I/O and memory duplication.

    Returns:
        tuple of (model, scaler, feature_columns) or (None, None, None) if
        artifacts are missing
    """
    model_dir = os.path.join(PROJECT_ROOT, "model")
    model_path = os.path.join(model_dir, "model.joblib")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    columns_path = os.path.join(model_dir, "feature_columns.json")

    # Check that all three artifacts exist before attempting to load
    if not all(os.path.exists(p) for p in [model_path, scaler_path, columns_path]):
        return None, None, None

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(columns_path, "r") as f:
        feature_columns = json.load(f)

    return model, scaler, feature_columns


@st.cache_data
def load_sample_data():
    """
    Load the synthetic campaign dataset for the Portfolio Analyzer tab.

    Cached with cache_data since the CSV doesn't change during a session.

    Returns:
        pandas DataFrame or None if the CSV doesn't exist
    """
    csv_path = os.path.join(PROJECT_ROOT, "data", "campaigns.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None


# ---------------------------------------------------------------------------
# Prediction helper — converts user inputs into model-ready features
# ---------------------------------------------------------------------------

def predict_campaign(model, scaler, feature_columns,
                     industry, budget, duration, audience, quarter, market,
                     channel_mix):
    """
    Generate performance predictions for a single campaign configuration.

    This function bridges the gap between the UI inputs (human-readable
    selections) and the model's expected input format (engineered features).

    Steps:
      1. Construct a single-row DataFrame mimicking the training data format
      2. Apply the same feature engineering pipeline used during training
      3. Align columns to match the model's expected feature order
      4. Scale features with the fitted scaler
      5. Run prediction and return named results

    Args:
        model: trained MultiOutputRegressor
        scaler: fitted StandardScaler
        feature_columns: list of expected column names in order
        industry: client industry string
        budget: total campaign budget in dollars
        duration: flight duration in days
        audience: target audience segment string
        quarter: quarter string (Q1-Q4)
        market: market tier string
        channel_mix: dict mapping channel name to percentage (0-100)

    Returns:
        dict with keys: impressions, cpm, ctr, conversion_rate, roas
    """
    # Build a single-row DataFrame that matches the raw training data format
    row = {
        "client_industry": industry,
        "total_budget": budget,
        "channel_mix": json.dumps(channel_mix),
        "flight_duration_days": duration,
        "target_audience": audience,
        "quarter": quarter,
        "market": market,
    }
    df = pd.DataFrame([row])

    # Apply the same feature engineering used during training
    X = prepare_features(df)

    # Ensure all expected columns are present (fill missing dummies with 0)
    # and reorder to match the model's training column order
    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_columns]

    # Scale features using the same scaler fitted during training
    X_scaled = scaler.transform(X)

    # Run prediction — returns array of shape (1, 5) for the 5 target metrics
    pred = model.predict(X_scaled)[0]

    # Map predictions to named results
    target_names = ["impressions", "cpm", "ctr", "conversion_rate", "roas"]
    results = dict(zip(target_names, pred))

    # Clamp predictions to realistic ranges (model can occasionally extrapolate)
    results["impressions"] = max(results["impressions"], 0)
    results["cpm"] = max(results["cpm"], 0.5)
    results["ctr"] = np.clip(results["ctr"], 0.001, 0.10)
    results["conversion_rate"] = np.clip(results["conversion_rate"], 0.0005, 0.08)
    results["roas"] = max(results["roas"], 0.1)

    return results


# ---------------------------------------------------------------------------
# Recommendation engine — analyzes channel mix and suggests improvements
# ---------------------------------------------------------------------------

def generate_recommendations(model, scaler, feature_columns,
                             industry, budget, duration, audience,
                             quarter, market, current_mix):
    """
    Generate actionable channel reallocation recommendations.

    Strategy: for each channel, test shifting 15% of budget to/from it
    and measure the ROAS impact. Recommend the shift that produces the
    largest ROAS improvement.

    This simulates the kind of strategic advice a media planner would give,
    backed by the model's learned relationships between channel mix and
    performance.

    Args:
        (same as predict_campaign)
        current_mix: current channel allocation dict

    Returns:
        list of recommendation dicts with keys:
          - action: human-readable recommendation string
          - roas_change_pct: percentage change in ROAS
          - from_channel: channel to reduce
          - to_channel: channel to increase
    """
    # Get baseline ROAS with current mix
    baseline = predict_campaign(
        model, scaler, feature_columns,
        industry, budget, duration, audience, quarter, market, current_mix
    )
    baseline_roas = baseline["roas"]

    recommendations = []
    channel_names = list(CHANNELS.keys())

    # Test every pair of channels: shift 15% from channel A to channel B
    for from_ch in channel_names:
        for to_ch in channel_names:
            if from_ch == to_ch:
                continue

            # Only test if the source channel has enough allocation to shift
            if current_mix.get(from_ch, 0) < 15:
                continue

            # Create the modified mix
            test_mix = current_mix.copy()
            test_mix[from_ch] -= 15
            test_mix[to_ch] += 15

            # Predict with the modified mix
            test_result = predict_campaign(
                model, scaler, feature_columns,
                industry, budget, duration, audience, quarter, market, test_mix
            )

            # Calculate the ROAS improvement
            roas_change = ((test_result["roas"] - baseline_roas) / baseline_roas) * 100

            # Only keep recommendations that improve ROAS by at least 3%
            if roas_change > 3.0:
                # Format channel names for display (replace underscores, title case)
                from_display = from_ch.replace("_", " ").title()
                to_display = to_ch.replace("_", " ").title()

                recommendations.append({
                    "action": (
                        f"Shift 15% from {from_display} to {to_display} "
                        f"to improve ROAS by ~{roas_change:.0f}%"
                    ),
                    "roas_change_pct": roas_change,
                    "from_channel": from_ch,
                    "to_channel": to_ch,
                })

    # Sort by ROAS improvement (best first) and return top 5
    recommendations.sort(key=lambda x: x["roas_change_pct"], reverse=True)
    return recommendations[:5]


# ---------------------------------------------------------------------------
# Media Mix Optimizer — uses scipy.optimize to find optimal allocation
# ---------------------------------------------------------------------------

def optimize_media_mix(model, scaler, feature_columns,
                       industry, budget, duration, audience, quarter, market,
                       constraints=None):
    """
    Find the channel allocation that maximizes predicted ROAS for a given
    campaign configuration using constrained numerical optimization.

    Uses scipy.optimize.minimize with SLSQP (Sequential Least Squares
    Programming) — a gradient-based optimizer that handles equality and
    inequality constraints efficiently.

    Constraints:
      - All allocations must sum to 100% (equality constraint)
      - Each channel must be between 0% and 100% (bounds)
      - User-specified minimums per channel (inequality constraints)

    Args:
        model, scaler, feature_columns: trained model artifacts
        industry, budget, duration, audience, quarter, market: campaign config
        constraints: dict mapping channel name -> minimum percentage (optional)

    Returns:
        dict mapping channel name -> optimal percentage allocation
    """
    channel_names = list(CHANNELS.keys())
    n_channels = len(channel_names)

    # Default constraints: no minimums
    if constraints is None:
        constraints = {}

    def objective(x):
        """
        Objective function to MINIMIZE (so we negate ROAS to maximize it).

        Args:
            x: array of channel percentages (6 values)

        Returns:
            negative ROAS (because scipy minimizes)
        """
        # Convert optimizer's array into a channel mix dict
        mix = {ch: float(x[i]) for i, ch in enumerate(channel_names)}

        # Get model prediction for this mix
        result = predict_campaign(
            model, scaler, feature_columns,
            industry, budget, duration, audience, quarter, market, mix
        )

        # Return negative ROAS because scipy minimizes (we want to maximize)
        return -result["roas"]

    # --- Stage 1: Random sampling to find a good starting region ---
    # Random Forest decision surfaces are non-smooth (piecewise constant),
    # so gradient-based optimizers like SLSQP can get stuck at the initial
    # point. We first sample many random allocations that satisfy constraints,
    # then use the best sample as the starting point for SLSQP refinement.

    rng = np.random.default_rng(42)
    n_samples = 200  # number of random allocations to evaluate
    best_obj = float("inf")
    best_x = np.array([100.0 / n_channels] * n_channels)

    # Build minimum allocation floor per channel from constraints
    mins = np.array([constraints.get(ch, 0.0) for ch in channel_names])
    remaining = 100.0 - mins.sum()

    for _ in range(n_samples):
        # Generate a random allocation on top of the constraint minimums
        # using a Dirichlet draw to distribute the remaining budget
        raw = rng.dirichlet(np.ones(n_channels) * 1.5) * remaining
        x_sample = mins + raw

        # Evaluate this allocation
        obj_val = objective(x_sample)
        if obj_val < best_obj:
            best_obj = obj_val
            best_x = x_sample.copy()

    # --- Stage 2: SLSQP refinement from the best sample ---
    # Now that we have a good starting point in a high-ROAS region,
    # SLSQP can fine-tune the allocation locally.

    # Equality constraint: all allocations must sum to exactly 100
    eq_constraint = {"type": "eq", "fun": lambda x: np.sum(x) - 100.0}

    # Inequality constraints: each channel >= user-specified minimum
    ineq_constraints = []
    for i, ch in enumerate(channel_names):
        if ch in constraints:
            min_val = constraints[ch]
            # scipy inequality constraints require fun(x) >= 0
            ineq_constraints.append({
                "type": "ineq",
                "fun": lambda x, idx=i, mv=min_val: x[idx] - mv
            })

    all_constraints = [eq_constraint] + ineq_constraints

    # Bounds: each channel between 0% and 100%
    bounds = [(0, 100) for _ in range(n_channels)]

    # Run SLSQP from the best sampled starting point
    result = minimize(
        objective,
        best_x,
        method="SLSQP",
        bounds=bounds,
        constraints=all_constraints,
        options={"maxiter": 500, "ftol": 1e-8},
    )

    # Convert the optimized array back to a channel mix dict
    optimal_mix = {}
    for i, ch in enumerate(channel_names):
        # Round to 1 decimal and clamp to bounds
        optimal_mix[ch] = round(max(0, result.x[i]), 1)

    # Fix rounding so percentages sum to exactly 100
    total = sum(optimal_mix.values())
    if total != 100.0:
        # Adjust the largest allocation to compensate for rounding
        largest_ch = max(optimal_mix, key=optimal_mix.get)
        optimal_mix[largest_ch] += round(100.0 - total, 1)

    return optimal_mix


# ---------------------------------------------------------------------------
# Display helpers — format numbers and build visual components
# ---------------------------------------------------------------------------

def format_number(value, format_type="number"):
    """
    Format a numeric value for dashboard display.

    Args:
        value: the number to format
        format_type: one of 'number', 'currency', 'percent', 'decimal'

    Returns:
        formatted string
    """
    if format_type == "number":
        if value >= 1_000_000:
            return f"{value/1_000_000:.1f}M"
        elif value >= 1_000:
            return f"{value/1_000:.1f}K"
        return f"{value:.0f}"
    elif format_type == "currency":
        if value >= 1_000_000:
            return f"${value/1_000_000:.2f}M"
        elif value >= 1_000:
            return f"${value/1_000:.1f}K"
        return f"${value:.2f}"
    elif format_type == "percent":
        return f"{value*100:.2f}%"
    elif format_type == "decimal":
        return f"{value:.2f}"
    return str(value)


def display_channel_mix_chart(channel_mix, title="Channel Allocation"):
    """
    Render a horizontal bar chart showing the channel mix allocation.

    Uses Plotly for interactivity (hover for exact values).

    Args:
        channel_mix: dict mapping channel name -> percentage
        title: chart title string
    """
    # Format channel names for display (replace underscores, title case)
    labels = [ch.replace("_", " ").title() for ch in channel_mix.keys()]
    values = list(channel_mix.values())

    # Color palette — professional blues and teals that work well together
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#e377c2"]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker_color=colors[:len(labels)],
        text=[f"{v:.1f}%" for v in values],
        textposition="auto",
    ))

    fig.update_layout(
        title=title,
        xaxis_title="Allocation (%)",
        yaxis_title="",
        height=300,
        margin=dict(l=0, r=20, t=40, b=20),
        xaxis=dict(range=[0, 105]),  # slight padding beyond 100%
    )

    st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# MAIN APP LAYOUT
# ===========================================================================

def main():
    """
    Main application entry point — builds the Streamlit UI with three tabs.

    The app is structured as:
      1. Header with title and description
      2. Model loading with user feedback
      3. Three tabs: Campaign Planner, Portfolio Analyzer, Media Mix Optimizer
    """

    # --- Header ---
    st.title("AI-Powered Media Sales Dashboard")
    st.markdown(
        "**Predict campaign performance, analyze portfolios, and optimize "
        "media mix allocation using machine learning.**"
    )
    st.markdown("---")

    # --- Load model artifacts ---
    model, scaler, feature_columns = load_model()

    # If model isn't trained yet, show setup instructions
    if model is None:
        st.error(
            "Model artifacts not found. Please run the setup script first:\n\n"
            "```bash\n"
            "cd portfolio/media-sales-dashboard\n"
            "python data/generate_data.py\n"
            "python model/train.py\n"
            "```"
        )
        st.stop()

    # --- Three-tab layout ---
    tab1, tab2, tab3 = st.tabs([
        "Campaign Planner",
        "Portfolio Analyzer",
        "Media Mix Optimizer",
    ])

    # ===================================================================
    # TAB 1: CAMPAIGN PLANNER
    # ===================================================================
    with tab1:
        render_campaign_planner(model, scaler, feature_columns)

    # ===================================================================
    # TAB 2: PORTFOLIO ANALYZER
    # ===================================================================
    with tab2:
        render_portfolio_analyzer()

    # ===================================================================
    # TAB 3: MEDIA MIX OPTIMIZER
    # ===================================================================
    with tab3:
        render_media_mix_optimizer(model, scaler, feature_columns)

    # --- Footer ---
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #888; font-size: 0.85rem;'>"
        "Built by CJ Fleming | Columbia AI Certification | "
        "15+ Years Media Sales Leadership"
        "</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Tab 1: Campaign Planner
# ---------------------------------------------------------------------------

def render_campaign_planner(model, scaler, feature_columns):
    """
    Render the Campaign Planner tab — lets users configure a campaign
    and get ML-powered performance predictions.

    Layout:
      - Left column: campaign configuration inputs
      - Right column: channel mix sliders
      - Below: prediction results and recommendations
    """
    st.header("Campaign Planner")
    st.markdown(
        "Configure your campaign parameters below, set your channel allocation, "
        "and hit **Predict Performance** to see AI-powered forecasts."
    )

    # --- Input section: two columns for campaign config and channel mix ---
    col_config, col_channels = st.columns([1, 1], gap="large")

    with col_config:
        st.subheader("Campaign Configuration")

        # Industry selector — determines conversion rates and AOV in the model
        industry = st.selectbox(
            "Client Industry",
            INDUSTRIES,
            help="The client's industry vertical affects conversion rates and ROAS benchmarks"
        )

        # Budget input — slider with wide range, log-ish increments
        budget = st.slider(
            "Total Budget ($)",
            min_value=25_000,
            max_value=5_000_000,
            value=500_000,
            step=25_000,
            format="$%d",
            help="Total campaign spend across all channels"
        )

        # Flight duration — how long the campaign runs
        duration = st.slider(
            "Flight Duration (days)",
            min_value=7,
            max_value=90,
            value=30,
            help="Campaign runtime in days (7 = one week, 90 = ~3 months)"
        )

        # Target audience segment
        audience = st.selectbox(
            "Target Audience",
            TARGET_AUDIENCES,
            help="Primary audience segment for targeting and creative"
        )

        # Quarter and market in a sub-row
        col_q, col_m = st.columns(2)
        with col_q:
            quarter = st.selectbox(
                "Quarter",
                list(QUARTER_EFFECTS.keys()),
                help="Campaign flight quarter — Q4 typically has highest demand and costs"
            )
        with col_m:
            market = st.selectbox(
                "Market",
                MARKETS,
                help="Geographic scope — National campaigns cost more per impression"
            )

    with col_channels:
        st.subheader("Channel Mix Allocation")
        st.markdown("*Adjust sliders to allocate budget across channels (must sum to 100%)*")

        # Channel mix sliders — each channel gets a 0-100% slider
        # We display the running total so users can see when they hit 100%
        channel_mix = {}
        channel_display_names = {
            "linear_tv": "Linear TV",
            "digital_video": "Digital Video",
            "social": "Social Media",
            "podcast": "Podcast",
            "dooh": "DOOH (Digital Out-of-Home)",
            "programmatic_display": "Programmatic Display",
        }

        # Default starting allocation — weighted toward traditional + digital mix
        defaults = {
            "linear_tv": 25, "digital_video": 20, "social": 20,
            "podcast": 10, "dooh": 10, "programmatic_display": 15,
        }

        for ch_key, ch_name in channel_display_names.items():
            channel_mix[ch_key] = st.slider(
                ch_name,
                min_value=0,
                max_value=100,
                value=defaults[ch_key],
                step=5,
                key=f"planner_{ch_key}",
            )

        # Show the total allocation with color-coded feedback
        total_alloc = sum(channel_mix.values())
        if total_alloc == 100:
            st.success(f"Total allocation: {total_alloc}% (valid)")
        elif total_alloc < 100:
            st.warning(f"Total allocation: {total_alloc}% ({100 - total_alloc}% unallocated)")
        else:
            st.error(f"Total allocation: {total_alloc}% (over by {total_alloc - 100}%)")

    # --- Predict button and results ---
    st.markdown("---")

    if st.button("Predict Performance", type="primary", use_container_width=True):
        # Validate that the channel mix sums to 100%
        if total_alloc != 100:
            st.error(
                f"Channel allocation must sum to 100% (currently {total_alloc}%). "
                "Please adjust the sliders above."
            )
        else:
            # Run the prediction
            with st.spinner("Running ML prediction model..."):
                results = predict_campaign(
                    model, scaler, feature_columns,
                    industry, budget, duration, audience, quarter, market,
                    channel_mix
                )

            # --- Display prediction results as metric cards ---
            st.subheader("Predicted Performance")

            # Five metric cards in a row — the key KPIs for any media campaign
            m1, m2, m3, m4, m5 = st.columns(5)

            with m1:
                st.metric(
                    "Impressions",
                    format_number(results["impressions"]),
                    help="Total predicted impressions delivered across all channels"
                )
            with m2:
                st.metric(
                    "Effective CPM",
                    f"${results['cpm']:.2f}",
                    help="Cost per thousand impressions (lower is more efficient)"
                )
            with m3:
                st.metric(
                    "CTR",
                    f"{results['ctr']*100:.2f}%",
                    help="Click-through rate — percentage of impressions that generate clicks"
                )
            with m4:
                st.metric(
                    "Conversion Rate",
                    f"{results['conversion_rate']*100:.3f}%",
                    help="Percentage of clicks that convert to desired action"
                )
            with m5:
                st.metric(
                    "ROAS",
                    f"{results['roas']:.2f}x",
                    help="Return on ad spend — revenue generated per dollar spent"
                )

            # --- Channel allocation visualization ---
            display_channel_mix_chart(channel_mix, "Your Channel Allocation")

            # --- AI Recommendations ---
            st.subheader("AI Recommendations")
            with st.spinner("Analyzing optimization opportunities..."):
                recs = generate_recommendations(
                    model, scaler, feature_columns,
                    industry, budget, duration, audience, quarter, market,
                    channel_mix
                )

            if recs:
                for i, rec in enumerate(recs):
                    # Color-code by impact: green for high, blue for moderate
                    icon = "🟢" if rec["roas_change_pct"] > 15 else "🔵"
                    st.markdown(f"{icon} **{rec['action']}**")
            else:
                st.info(
                    "Your current channel mix is already well-optimized for this "
                    "campaign configuration. No significant improvements found."
                )


# ---------------------------------------------------------------------------
# Tab 2: Portfolio Analyzer
# ---------------------------------------------------------------------------

def render_portfolio_analyzer():
    """
    Render the Portfolio Analyzer tab — lets users upload or browse
    campaign data with interactive visualizations.

    Features:
      - Upload a CSV of past campaigns or use the built-in sample data
      - Scatter plots: budget vs ROAS, channel mix efficiency
      - Top/bottom performing campaigns with explanations
      - Industry and audience breakdowns
    """
    st.header("Portfolio Analyzer")
    st.markdown(
        "Upload your campaign data or explore the sample dataset to identify "
        "performance patterns and optimization opportunities."
    )

    # --- Data source: upload or sample ---
    col_upload, col_sample = st.columns([1, 1])

    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload Campaign CSV",
            type=["csv"],
            help="Upload a CSV with columns: client_industry, total_budget, "
                 "channel_mix, impressions, cpm, ctr, conversion_rate, roas"
        )

    with col_sample:
        use_sample = st.button("Use Sample Data", type="secondary")

    # Determine which data to use
    df = None
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df)} campaigns from upload")
    elif use_sample or "analyzer_df" in st.session_state:
        df = load_sample_data()
        if df is not None:
            st.session_state["analyzer_df"] = True
            st.success(f"Loaded {len(df)} sample campaigns")
        else:
            st.warning("Sample data not found. Run `python data/generate_data.py` first.")
            return

    if df is None:
        st.info("Upload a CSV file or click 'Use Sample Data' to get started.")
        return

    # --- Parse channel_mix JSON column if present ---
    if "channel_mix" in df.columns:
        try:
            channel_dicts = df["channel_mix"].apply(
                lambda x: json.loads(x) if isinstance(x, str) else x
            )
            channel_df = pd.DataFrame(channel_dicts.tolist())
            for col in channel_df.columns:
                df[f"ch_{col}"] = channel_df[col]
        except (json.JSONDecodeError, TypeError):
            pass  # channel_mix column exists but isn't valid JSON — skip

    # --- KPI Summary Cards ---
    st.subheader("Portfolio Summary")
    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.metric("Total Campaigns", f"{len(df):,}")
    with k2:
        st.metric("Total Spend", format_number(df["total_budget"].sum(), "currency"))
    with k3:
        st.metric("Avg ROAS", f"{df['roas'].mean():.2f}x")
    with k4:
        st.metric("Avg CTR", f"{df['ctr'].mean()*100:.2f}%")
    with k5:
        st.metric("Avg CPM", f"${df['cpm'].mean():.2f}")

    st.markdown("---")

    # --- Visualization Section ---
    viz_col1, viz_col2 = st.columns(2)

    # Scatter plot: Budget vs ROAS — shows the relationship between spend and return
    with viz_col1:
        st.subheader("Budget vs. ROAS")

        fig_scatter = px.scatter(
            df,
            x="total_budget",
            y="roas",
            color="client_industry" if "client_industry" in df.columns else None,
            size="impressions" if "impressions" in df.columns else None,
            size_max=15,
            opacity=0.6,
            hover_data=["campaign_id"] if "campaign_id" in df.columns else None,
            labels={
                "total_budget": "Total Budget ($)",
                "roas": "ROAS (x)",
                "client_industry": "Industry",
            },
        )
        fig_scatter.update_layout(
            height=450,
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(
                orientation="h", yanchor="bottom", y=-0.3,
                xanchor="center", x=0.5, font=dict(size=10),
            ),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Box plot: ROAS by Industry — shows distribution and outliers per vertical
    with viz_col2:
        st.subheader("ROAS by Industry")

        if "client_industry" in df.columns:
            fig_box = px.box(
                df,
                x="client_industry",
                y="roas",
                color="client_industry",
                labels={
                    "client_industry": "Industry",
                    "roas": "ROAS (x)",
                },
            )
            fig_box.update_layout(
                height=450,
                margin=dict(l=0, r=0, t=10, b=0),
                showlegend=False,
                xaxis_tickangle=-45,
            )
            st.plotly_chart(fig_box, use_container_width=True)

    # --- Channel Mix Efficiency Analysis ---
    st.subheader("Channel Mix Efficiency")

    # Check if channel columns exist before plotting
    channel_cols = [c for c in df.columns if c.startswith("ch_")]

    if channel_cols:
        # Calculate correlation between each channel's allocation and ROAS
        # This reveals which channels are most/least associated with high ROAS
        correlations = {}
        for col in channel_cols:
            corr = df[col].corr(df["roas"])
            display_name = col.replace("ch_", "").replace("_", " ").title()
            correlations[display_name] = corr

        corr_df = pd.DataFrame({
            "Channel": list(correlations.keys()),
            "ROAS Correlation": list(correlations.values()),
        }).sort_values("ROAS Correlation", ascending=True)

        # Horizontal bar chart — positive correlation = channel helps ROAS
        fig_corr = px.bar(
            corr_df,
            x="ROAS Correlation",
            y="Channel",
            orientation="h",
            color="ROAS Correlation",
            color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
            labels={"ROAS Correlation": "Correlation with ROAS"},
        )
        fig_corr.update_layout(
            height=300,
            margin=dict(l=0, r=20, t=10, b=0),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    # --- Top / Bottom Performing Campaigns ---
    st.subheader("Top & Bottom Performing Campaigns")

    top_col, bottom_col = st.columns(2)

    with top_col:
        st.markdown("**Top 10 by ROAS**")
        top_10 = df.nlargest(10, "roas")[
            ["campaign_id", "client_industry", "total_budget", "roas", "ctr"]
        ].reset_index(drop=True)
        top_10["total_budget"] = top_10["total_budget"].apply(
            lambda x: format_number(x, "currency")
        )
        top_10["ctr"] = top_10["ctr"].apply(lambda x: f"{x*100:.2f}%")
        top_10["roas"] = top_10["roas"].apply(lambda x: f"{x:.2f}x")
        st.dataframe(top_10, use_container_width=True, hide_index=True)

    with bottom_col:
        st.markdown("**Bottom 10 by ROAS**")
        bottom_10 = df.nsmallest(10, "roas")[
            ["campaign_id", "client_industry", "total_budget", "roas", "ctr"]
        ].reset_index(drop=True)
        bottom_10["total_budget"] = bottom_10["total_budget"].apply(
            lambda x: format_number(x, "currency")
        )
        bottom_10["ctr"] = bottom_10["ctr"].apply(lambda x: f"{x*100:.2f}%")
        bottom_10["roas"] = bottom_10["roas"].apply(lambda x: f"{x:.2f}x")
        st.dataframe(bottom_10, use_container_width=True, hide_index=True)

    # --- Performance by Audience Segment ---
    if "target_audience" in df.columns:
        st.subheader("Performance by Audience Segment")

        audience_stats = df.groupby("target_audience").agg({
            "roas": "mean",
            "ctr": "mean",
            "cpm": "mean",
            "total_budget": "sum",
        }).reset_index()

        fig_audience = px.bar(
            audience_stats,
            x="target_audience",
            y="roas",
            color="ctr",
            color_continuous_scale="Blues",
            labels={
                "target_audience": "Audience Segment",
                "roas": "Avg ROAS (x)",
                "ctr": "Avg CTR",
            },
            text="roas",
        )
        fig_audience.update_traces(texttemplate="%{text:.2f}x", textposition="outside")
        fig_audience.update_layout(
            height=350,
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_audience, use_container_width=True)


# ---------------------------------------------------------------------------
# Tab 3: Media Mix Optimizer
# ---------------------------------------------------------------------------

def render_media_mix_optimizer(model, scaler, feature_columns):
    """
    Render the Media Mix Optimizer tab — uses scipy.optimize to find the
    channel allocation that maximizes ROAS for a given campaign setup.

    Features:
      - Same campaign config inputs as the Campaign Planner
      - Optional per-channel minimum constraints
      - Before/after comparison of current vs. optimal allocation
      - Visual diff showing where budget should shift
    """
    st.header("Media Mix Optimizer")
    st.markdown(
        "Set your campaign parameters and constraints below. The optimizer "
        "will find the channel allocation that **maximizes ROAS** using "
        "constrained numerical optimization (SLSQP)."
    )

    # --- Campaign configuration (reused inputs) ---
    col_config, col_constraints = st.columns([1, 1], gap="large")

    with col_config:
        st.subheader("Campaign Setup")

        opt_industry = st.selectbox(
            "Client Industry",
            INDUSTRIES,
            key="opt_industry",
        )

        opt_budget = st.slider(
            "Total Budget ($)",
            min_value=25_000,
            max_value=5_000_000,
            value=500_000,
            step=25_000,
            format="$%d",
            key="opt_budget",
        )

        opt_duration = st.slider(
            "Flight Duration (days)",
            min_value=7,
            max_value=90,
            value=30,
            key="opt_duration",
        )

        opt_audience = st.selectbox(
            "Target Audience",
            TARGET_AUDIENCES,
            key="opt_audience",
        )

        col_oq, col_om = st.columns(2)
        with col_oq:
            opt_quarter = st.selectbox(
                "Quarter",
                list(QUARTER_EFFECTS.keys()),
                key="opt_quarter",
            )
        with col_om:
            opt_market = st.selectbox(
                "Market",
                MARKETS,
                key="opt_market",
            )

    with col_constraints:
        st.subheader("Channel Constraints")
        st.markdown(
            "*Set minimum allocation requirements per channel. "
            "Some clients require a minimum linear TV presence, for example.*"
        )

        # Channel constraint sliders — minimum percentage per channel
        channel_display_names = {
            "linear_tv": "Linear TV (min %)",
            "digital_video": "Digital Video (min %)",
            "social": "Social Media (min %)",
            "podcast": "Podcast (min %)",
            "dooh": "DOOH (min %)",
            "programmatic_display": "Programmatic Display (min %)",
        }

        constraints = {}
        for ch_key, ch_label in channel_display_names.items():
            min_val = st.slider(
                ch_label,
                min_value=0,
                max_value=50,
                value=0,
                step=5,
                key=f"constraint_{ch_key}",
            )
            if min_val > 0:
                constraints[ch_key] = min_val

        # Validate that constraints don't exceed 100%
        total_constraints = sum(constraints.values())
        if total_constraints > 100:
            st.error(
                f"Total minimum constraints ({total_constraints}%) exceed 100%. "
                "Please reduce some constraints."
            )
        elif total_constraints > 0:
            st.info(f"Total locked allocation: {total_constraints}% "
                    f"({100 - total_constraints}% available to optimize)")

    # --- Run Optimization ---
    st.markdown("---")

    if st.button("Optimize Media Mix", type="primary", use_container_width=True):
        if total_constraints > 100:
            st.error("Cannot optimize — constraints exceed 100%. Adjust above.")
        else:
            with st.spinner("Running constrained optimization (SLSQP)..."):
                # Get the optimal mix from the optimizer
                optimal_mix = optimize_media_mix(
                    model, scaler, feature_columns,
                    opt_industry, opt_budget, opt_duration,
                    opt_audience, opt_quarter, opt_market,
                    constraints if constraints else None,
                )

                # Create a "before" mix — equal allocation as the baseline
                equal_mix = {ch: round(100.0 / len(CHANNELS), 1)
                             for ch in CHANNELS.keys()}
                # Fix rounding for equal mix
                diff = round(100.0 - sum(equal_mix.values()), 1)
                first_key = list(equal_mix.keys())[0]
                equal_mix[first_key] += diff

                # Predict performance for both mixes
                baseline_results = predict_campaign(
                    model, scaler, feature_columns,
                    opt_industry, opt_budget, opt_duration,
                    opt_audience, opt_quarter, opt_market,
                    equal_mix,
                )
                optimal_results = predict_campaign(
                    model, scaler, feature_columns,
                    opt_industry, opt_budget, opt_duration,
                    opt_audience, opt_quarter, opt_market,
                    optimal_mix,
                )

            # --- Results: Before vs After comparison ---
            st.subheader("Optimization Results")

            # Performance comparison metrics
            st.markdown("**Performance Comparison: Equal Split vs. Optimized**")
            m1, m2, m3, m4, m5 = st.columns(5)

            # Helper to calculate delta strings for metrics
            def delta_str(before, after, fmt=":.2f", suffix=""):
                change = after - before
                pct = (change / before * 100) if before != 0 else 0
                return f"{pct:+.1f}%"

            with m1:
                st.metric(
                    "ROAS",
                    f"{optimal_results['roas']:.2f}x",
                    delta=delta_str(baseline_results["roas"], optimal_results["roas"]),
                )
            with m2:
                st.metric(
                    "Impressions",
                    format_number(optimal_results["impressions"]),
                    delta=delta_str(
                        baseline_results["impressions"],
                        optimal_results["impressions"]
                    ),
                )
            with m3:
                st.metric(
                    "CPM",
                    f"${optimal_results['cpm']:.2f}",
                    delta=delta_str(
                        baseline_results["cpm"], optimal_results["cpm"]
                    ),
                    delta_color="inverse",  # lower CPM is better
                )
            with m4:
                st.metric(
                    "CTR",
                    f"{optimal_results['ctr']*100:.2f}%",
                    delta=delta_str(baseline_results["ctr"], optimal_results["ctr"]),
                )
            with m5:
                st.metric(
                    "Conversion Rate",
                    f"{optimal_results['conversion_rate']*100:.3f}%",
                    delta=delta_str(
                        baseline_results["conversion_rate"],
                        optimal_results["conversion_rate"]
                    ),
                )

            # --- Before/After Channel Allocation Charts ---
            st.markdown("---")
            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                display_channel_mix_chart(equal_mix, "Before: Equal Split")

            with chart_col2:
                display_channel_mix_chart(optimal_mix, "After: Optimized Allocation")

            # --- Detailed allocation change table ---
            st.subheader("Allocation Changes")

            change_data = []
            for ch in CHANNELS.keys():
                before_val = equal_mix[ch]
                after_val = optimal_mix[ch]
                change = after_val - before_val
                direction = "+" if change > 0 else ("-" if change < 0 else "=")
                change_data.append({
                    "Channel": ch.replace("_", " ").title(),
                    "Before (%)": f"{before_val:.1f}%",
                    "After (%)": f"{after_val:.1f}%",
                    "Change": f"{direction}{abs(change):.1f}%",
                })

            change_df = pd.DataFrame(change_data)
            st.dataframe(change_df, use_container_width=True, hide_index=True)

            # --- Show applied constraints ---
            if constraints:
                st.info(
                    "**Applied constraints:** "
                    + ", ".join(
                        f"{ch.replace('_', ' ').title()} >= {v}%"
                        for ch, v in constraints.items()
                    )
                )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    main()
