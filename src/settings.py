"""Configuration — the project's control panel.

Anything you'd tweak without touching pipeline logic lives here.
"""

from __future__ import annotations

# ── Data ──────────────────────────────────────────────────────────────────────
# Path to the labeled CSV used for training.
DATA_PATH: str = "data/train.csv"
# Path to the unlabeled CSV used for inference (no target column required).
INFERENCE_DATA_PATH: str = "data/inference.csv"

# ── Features & target ─────────────────────────────────────────────────────────
# Name of the column the model should learn to predict.
TARGET_COLUMN: str = "units_sold"
# Columns to use as model inputs. Leave empty to use every column except TARGET_COLUMN.
FEATURE_COLUMNS: list[str] = [
    "store_id",
    "category",
    "unit_price",
    "discount_pct",
    "is_promo",
    "holiday_flag",
    "day_of_week",
    "month",
    "quarter",
    "is_weekend",
]

# ── Train / validation split ──────────────────────────────────────────────────
TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42

# ── MLflow experiment tracking ────────────────────────────────────────────────
# Set MLFLOW_TRACKING_URI to a remote URI (e.g. "http://mlflow:5000") for a
# shared server. The default writes runs locally to mlruns/.
MLFLOW_EXPERIMENT_NAME: str = "sales-demand-forecasting"
MLFLOW_TRACKING_URI: str = "mlruns"

# ── Storage ───────────────────────────────────────────────────────────────────
SUPABASE_TABLE_NAME: str = "predictions"
LOCAL_FALLBACK_PATH: str = "data/predictions.json"

# ── Dashboard ─────────────────────────────────────────────────────────────────
DASHBOARD_TITLE: str = "Retail Sales & Demand Forecasting"
DASHBOARD_SUBTITLE: str = (
    "Daily store & category demand predictions powered by RandomForestRegressor."
)
