#!/usr/bin/env bash
# ===========================================================================
# run.sh — One-command setup and launch for the Media Sales Dashboard
#
# What it does:
#   1. Creates a Python virtual environment (if one doesn't exist)
#   2. Installs all dependencies from requirements.txt
#   3. Generates synthetic campaign data (if not already present)
#   4. Trains the ML model (if not already trained)
#   5. Launches the Streamlit app in the default browser
#
# Usage:
#   chmod +x run.sh && ./run.sh
# ===========================================================================

set -euo pipefail

# Resolve the directory this script lives in (handles symlinks correctly)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo "  AI-Powered Media Sales Dashboard"
echo "  Setup & Launch"
echo "============================================"
echo ""

# --- Step 1: Virtual environment ---
if [ ! -d "venv" ]; then
    echo "[1/4] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[1/4] Virtual environment already exists."
fi

# Activate the virtual environment
source venv/bin/activate

# --- Step 2: Install dependencies ---
echo "[2/4] Installing dependencies..."
pip install -q -r requirements.txt

# --- Step 3: Generate synthetic data ---
if [ ! -f "data/campaigns.csv" ]; then
    echo "[3/4] Generating synthetic campaign data..."
    python data/generate_data.py
else
    echo "[3/4] Campaign data already exists (data/campaigns.csv)."
fi

# --- Step 4: Train the model ---
if [ ! -f "model/model.joblib" ]; then
    echo "[4/4] Training ML model..."
    python model/train.py
else
    echo "[4/4] Model already trained (model/model.joblib)."
fi

echo ""
echo "============================================"
echo "  Launching Streamlit app..."
echo "  Press Ctrl+C to stop the server."
echo "============================================"
echo ""

# Launch Streamlit — opens the browser automatically
streamlit run app.py --server.headless=true
