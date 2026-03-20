"""
Synthetic Campaign Data Generator
==================================
Generates ~3,000 realistic media campaign records for training and demo purposes.

Each record represents a single advertising campaign with its configuration
(budget, channels, targeting) and observed performance metrics (impressions,
CPM, CTR, conversion rate, ROAS).

The relationships between features and targets are modeled to reflect
real-world media dynamics:
  - Digital channels tend to deliver lower CPMs but higher CTRs
  - Larger budgets achieve scale but face diminishing returns
  - Seasonality (Q4 holiday) lifts performance across the board
  - Audience segments respond differently to channel mixes

Usage:
    python data/generate_data.py          # writes data/campaigns.csv
    python data/generate_data.py --rows 5000  # custom row count
"""

import argparse
import os
import sys
import json
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Constants — categorical feature values used across the entire project
# ---------------------------------------------------------------------------

# Industries that commonly run multi-channel media campaigns
INDUSTRIES = [
    "Auto", "CPG", "Fintech", "Insurance",
    "Telecom", "Entertainment", "Sports Betting", "Retail",
]

# Media channels and their baseline characteristics
# Each channel has a "base_cpm" (typical CPM floor) and "ctr_weight"
# (relative click propensity vs. display baseline of 1.0)
CHANNELS = {
    "linear_tv":            {"base_cpm": 18.0, "ctr_weight": 0.3},
    "digital_video":        {"base_cpm": 12.0, "ctr_weight": 1.4},
    "social":               {"base_cpm":  6.0, "ctr_weight": 1.8},
    "podcast":              {"base_cpm":  9.0, "ctr_weight": 1.1},
    "dooh":                 {"base_cpm": 14.0, "ctr_weight": 0.5},
    "programmatic_display": {"base_cpm":  4.0, "ctr_weight": 1.0},
}

# Audience segments — used for targeting and performance modifiers
TARGET_AUDIENCES = ["18-34", "25-49", "35-64", "HHI $100K+"]

# Quarter labels and their seasonal multipliers on overall performance
# Q4 gets a holiday bump; Q1 is softest
QUARTER_EFFECTS = {"Q1": 0.90, "Q2": 1.00, "Q3": 1.05, "Q4": 1.15}

# Market scope tiers — broader reach = higher cost but more volume
MARKETS = ["National", "Top 10 DMA", "Top 25 DMA", "Regional"]


def _random_channel_mix(rng: np.random.Generator) -> dict:
    """
    Generate a realistic channel allocation that sums to 100%.

    Strategy: draw from a Dirichlet distribution (alpha=2) to get
    allocations that are spread out but not uniform, then round to
    whole percentages and fix any rounding error on the largest share.

    Returns:
        dict mapping channel name -> integer percentage (0-100)
    """
    # Alpha > 1 produces mixes that aren't too extreme (avoids 95/5 splits)
    raw = rng.dirichlet(np.ones(len(CHANNELS)) * 2)

    # Convert to integer percentages
    pcts = np.round(raw * 100).astype(int)

    # Fix rounding so they sum to exactly 100
    diff = 100 - pcts.sum()
    pcts[np.argmax(pcts)] += diff

    return dict(zip(CHANNELS.keys(), pcts.tolist()))


def _compute_impressions(budget: float, channel_mix: dict, market: str,
                         quarter: str, rng: np.random.Generator) -> float:
    """
    Estimate total impressions based on budget, channel CPMs, and market reach.

    The model blends each channel's base CPM with market-tier and seasonal
    adjustments to derive a blended CPM, then divides the budget by that
    CPM to get impressions (with some noise for realism).

    Args:
        budget: total campaign spend in dollars
        channel_mix: dict of channel -> pct allocation
        market: market tier string
        quarter: quarter string (Q1-Q4)
        rng: numpy random generator for reproducibility

    Returns:
        Estimated total impressions (float)
    """
    # Market reach multiplier: national campaigns pay a premium per impression
    market_cost_mult = {
        "National": 1.3, "Top 10 DMA": 1.15,
        "Top 25 DMA": 1.0, "Regional": 0.85,
    }

    # Calculate the blended CPM across all channels
    blended_cpm = sum(
        (pct / 100.0) * CHANNELS[ch]["base_cpm"]
        for ch, pct in channel_mix.items()
    )

    # Apply market and seasonal adjustments to the CPM
    adjusted_cpm = blended_cpm * market_cost_mult[market]

    # Impressions = budget / (CPM / 1000), with seasonal lift and noise
    seasonal = QUARTER_EFFECTS[quarter]
    noise = rng.normal(1.0, 0.08)  # +/- 8% random variation
    impressions = (budget / (adjusted_cpm / 1000.0)) * seasonal * noise

    return max(impressions, 1000)  # floor at 1K impressions


def _compute_ctr(channel_mix: dict, audience: str,
                 rng: np.random.Generator) -> float:
    """
    Compute click-through rate based on channel mix and audience segment.

    Digital-heavy mixes produce higher CTRs. Younger audiences click more.

    Returns:
        CTR as a decimal (e.g., 0.025 = 2.5%)
    """
    # Audience click propensity — younger demos are more click-prone
    audience_mult = {
        "18-34": 1.25, "25-49": 1.10, "35-64": 0.90, "HHI $100K+": 0.95,
    }

    # Blend CTR weights from channel mix
    blended_ctr_weight = sum(
        (pct / 100.0) * CHANNELS[ch]["ctr_weight"]
        for ch, pct in channel_mix.items()
    )

    # Base CTR of 1.5% scaled by channel weight and audience
    base_ctr = 0.015 * blended_ctr_weight * audience_mult[audience]

    # Add realistic noise (std dev ~10% of the base)
    noisy_ctr = base_ctr * rng.normal(1.0, 0.10)

    return np.clip(noisy_ctr, 0.002, 0.08)  # clamp to realistic range


def _compute_conversion_rate(ctr: float, industry: str,
                              rng: np.random.Generator) -> float:
    """
    Derive conversion rate from CTR and industry vertical.

    Industries with shorter purchase cycles (e.g., Sports Betting, Retail)
    convert at higher rates relative to their CTR. Complex sales (Auto,
    Insurance) have lower conversion ratios.

    Returns:
        Conversion rate as a decimal (e.g., 0.03 = 3%)
    """
    # Industry conversion propensity relative to a baseline funnel
    industry_conv = {
        "Auto": 0.5, "CPG": 0.9, "Fintech": 0.7, "Insurance": 0.6,
        "Telecom": 0.8, "Entertainment": 1.1, "Sports Betting": 1.3,
        "Retail": 1.2,
    }

    # Conversion rate is modeled as a fraction of CTR, modified by industry
    base_conv = ctr * 0.25 * industry_conv[industry]
    noisy_conv = base_conv * rng.normal(1.0, 0.12)

    return np.clip(noisy_conv, 0.001, 0.05)


def _compute_roas(conversion_rate: float, budget: float, impressions: float,
                  industry: str, rng: np.random.Generator) -> float:
    """
    Calculate return on ad spend (ROAS).

    ROAS depends on conversion volume (impressions * conversion_rate),
    the average order value for the industry, and the original budget.
    Higher conversion rates and higher-AOV industries produce better ROAS.

    Returns:
        ROAS as a multiplier (e.g., 3.5 = $3.50 revenue per $1 spent)
    """
    # Average order/customer value by industry — drives revenue per conversion
    # These values represent the average revenue attributed to a single
    # converted user (purchase, signup, deposit, etc.)
    industry_aov = {
        "Auto": 350.0, "CPG": 28.0, "Fintech": 95.0, "Insurance": 160.0,
        "Telecom": 65.0, "Entertainment": 22.0, "Sports Betting": 45.0,
        "Retail": 48.0,
    }

    # The conversion_rate represents the fraction of CLICKS that convert,
    # not the fraction of impressions. So the funnel is:
    #   impressions -> clicks (via CTR) -> conversions (via conversion_rate)
    # But since we compute conversion_rate from CTR already (in
    # _compute_conversion_rate), we use it here as an effective per-impression
    # rate to avoid double-counting. We scale down by a funnel factor to
    # keep ROAS in a realistic 1x-8x range for most campaigns.
    funnel_factor = 0.15  # calibration scalar to produce realistic ROAS values
    conversions = impressions * conversion_rate * funnel_factor
    revenue = conversions * industry_aov[industry]
    roas = revenue / budget

    # Add noise and clamp to a realistic range (0.5x to 12x)
    noisy_roas = roas * rng.normal(1.0, 0.10)
    return np.clip(noisy_roas, 0.5, 12.0)


def generate_campaigns(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """
    Main generator function — produces a DataFrame of synthetic campaign data.

    Each row is an independent campaign with:
      - Configuration features (budget, channels, targeting, timing)
      - Performance targets derived from realistic relationships

    Args:
        n_rows: number of campaign records to generate
        seed: random seed for reproducibility

    Returns:
        pandas DataFrame with all features and target columns
    """
    rng = np.random.default_rng(seed)
    records = []

    for i in range(n_rows):
        # --- Campaign configuration (input features) ---

        # Industry vertical — uniform distribution across categories
        industry = rng.choice(INDUSTRIES)

        # Budget follows a log-normal distribution: most campaigns $50K-$500K,
        # with a fat tail up to $5M for big national buys
        budget = float(np.clip(
            rng.lognormal(mean=11.5, sigma=1.0),  # median ~$100K
            25_000, 5_000_000
        ))

        # Channel allocation — randomized but realistic
        channel_mix = _random_channel_mix(rng)

        # Flight duration: 1-13 weeks, skewed toward 4-6 week campaigns
        duration = int(np.clip(rng.normal(30, 15), 7, 90))

        # Audience, quarter, and market — uniform draws
        audience = rng.choice(TARGET_AUDIENCES)
        quarter = rng.choice(list(QUARTER_EFFECTS.keys()))
        market = rng.choice(MARKETS)

        # --- Performance targets (derived from features) ---

        impressions = _compute_impressions(budget, channel_mix, market, quarter, rng)
        ctr = _compute_ctr(channel_mix, audience, rng)
        conversion_rate = _compute_conversion_rate(ctr, industry, rng)
        roas = _compute_roas(conversion_rate, budget, impressions, industry, rng)

        # Effective CPM = (budget / impressions) * 1000
        cpm = (budget / impressions) * 1000.0

        # --- Assemble the record ---
        record = {
            "campaign_id": f"CMP-{i+1:04d}",
            "client_industry": industry,
            "total_budget": round(budget, 2),
            "channel_mix": json.dumps(channel_mix),
            "flight_duration_days": duration,
            "target_audience": audience,
            "quarter": quarter,
            "market": market,
            # Targets
            "impressions": round(impressions),
            "cpm": round(cpm, 2),
            "ctr": round(ctr, 5),
            "conversion_rate": round(conversion_rate, 5),
            "roas": round(roas, 2),
        }
        records.append(record)

    df = pd.DataFrame(records)

    # Log summary statistics so we can sanity-check the distribution
    print(f"Generated {len(df)} campaign records")
    print(f"  Budget range: ${df['total_budget'].min():,.0f} — ${df['total_budget'].max():,.0f}")
    print(f"  Median ROAS: {df['roas'].median():.2f}x")
    print(f"  CTR range: {df['ctr'].min():.4f} — {df['ctr'].max():.4f}")
    print(f"  Industries: {df['client_industry'].nunique()} unique")

    return df


def main():
    """
    CLI entry point — generates data and writes to CSV.
    Accepts --rows flag for custom record count.
    """
    parser = argparse.ArgumentParser(
        description="Generate synthetic media campaign data for ML training"
    )
    parser.add_argument(
        "--rows", type=int, default=3000,
        help="Number of campaign records to generate (default: 3000)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    args = parser.parse_args()

    # Generate the dataset
    df = generate_campaigns(n_rows=args.rows, seed=args.seed)

    # Write to the data/ directory relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "campaigns.csv")
    df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
