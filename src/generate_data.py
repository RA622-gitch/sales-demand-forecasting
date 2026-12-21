"""Generate a realistic synthetic retail sales dataset for demand forecasting.

Creates:
    data/train.csv      — 12 months of historical daily sales (labeled with units_sold)
    data/inference.csv  — Next 14 days of upcoming store/category schedules (unlabeled)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_sales_datasets(seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    stores = ["Store_Mumbai", "Store_Delhi", "Store_Bengaluru"]
    categories = {
        "Groceries": {"base_demand": 120, "avg_price": 15.0},
        "Apparel": {"base_demand": 45, "avg_price": 45.0},
        "Electronics": {"base_demand": 20, "avg_price": 220.0},
        "Home": {"base_demand": 35, "avg_price": 65.0},
    }
    store_multiplier = {
        "Store_Mumbai": 1.20,
        "Store_Delhi": 1.05,
        "Store_Bengaluru": 1.15,
    }

    # 365 days for training + 14 days for inference
    all_dates = pd.date_range(start="2025-12-01", periods=379, freq="D")

    rows = []
    for dt in all_dates:
        is_weekend = int(dt.dayofweek >= 5)
        month = dt.month
        # Seasonal boost in Oct-Dec (festive season)
        seasonal_factor = 1.30 if month in (10, 11, 12) else (0.95 if month in (6, 7) else 1.0)
        holiday_flag = int(
            (dt.month == 12 and dt.day in (24, 25, 31))
            or (dt.month == 1 and dt.day in (1, 26))
            or (dt.month == 8 and dt.day == 15)
            or (dt.month == 10 and dt.day in (2, 20, 21))
        )

        for store in stores:
            for cat, cfg in categories.items():
                is_promo = int(rng.random() < (0.25 if is_weekend else 0.12))
                discount_pct = float(rng.choice([10, 15, 20, 25])) if is_promo else 0.0
                unit_price = round(
                    cfg["avg_price"] * rng.uniform(0.92, 1.08) * (1 - discount_pct / 100.0),
                    2,
                )

                demand = (
                    cfg["base_demand"]
                    * store_multiplier[store]
                    * seasonal_factor
                    * (1.22 if is_weekend else 1.0)
                    * (1.35 if is_promo else 1.0)
                    * (1.25 if holiday_flag else 1.0)
                )
                # Add realistic noise and round to integer units
                units_sold = max(1, int(round(demand + rng.normal(0, demand * 0.08))))

                rows.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "store_id": store,
                        "category": cat,
                        "unit_price": unit_price,
                        "discount_pct": discount_pct,
                        "is_promo": is_promo,
                        "holiday_flag": holiday_flag,
                        "units_sold": units_sold,
                    }
                )

    full_df = pd.DataFrame(rows)
    cutoff = "2026-12-01"
    train_df = full_df[full_df["date"] < cutoff].reset_index(drop=True)
    inference_df = (
        full_df[full_df["date"] >= cutoff]
        .drop(columns=["units_sold"])
        .reset_index(drop=True)
    )

    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train.csv", index=False)
    inference_df.to_csv(out_dir / "inference.csv", index=False)
    print(f"Generated train.csv ({len(train_df)} rows) and inference.csv ({len(inference_df)} rows)")


if __name__ == "__main__":
    generate_sales_datasets()
