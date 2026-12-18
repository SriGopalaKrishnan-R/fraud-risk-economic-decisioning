"""Data loading, DuckDB SQL profiling, temporal splitting, and causal feature engineering."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd


def run_sql_cohort_profile(csv_path: str) -> pd.DataFrame:
    """Profile fraud prevalence and ticket size across time-of-day and amount tiers via DuckDB SQL."""
    con = duckdb.connect()
    query = """
    WITH tx AS (
        SELECT
            Time,
            CAST(FLOOR((Time / 3600.0) % 24) AS INTEGER) AS hour_of_day,
            Amount,
            Class,
            CASE
                WHEN Amount <= 10 THEN '1_Micro (<=10)'
                WHEN Amount <= 100 THEN '2_Small (10-100)'
                WHEN Amount <= 500 THEN '3_Medium (100-500)'
                ELSE '4_High (>500)'
            END AS amount_tier
        FROM read_csv_auto(?)
    )
    SELECT
        amount_tier,
        COUNT(*) AS tx_count,
        SUM(Class) AS fraud_count,
        ROUND(100.0 * AVG(Class), 4) AS fraud_rate_pct,
        ROUND(SUM(CASE WHEN Class = 1 THEN Amount ELSE 0 END), 2) AS fraud_exposure_eur,
        ROUND(AVG(Amount), 2) AS avg_amount_eur
    FROM tx
    GROUP BY amount_tier
    ORDER BY amount_tier
    """
    return con.execute(query, [csv_path]).df()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe temporal, behavioral, and latent manifold features.

    All rolling statistics are strictly causal (backward-looking on sorted Time).
    """
    out = df.sort_values("Time").reset_index(drop=True).copy()

    # Cyclical time-of-day encoding (Time is seconds elapsed since first transaction)
    hour = (out["Time"] / 3600.0) % 24.0
    out["hour_of_day"] = hour
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["is_night_window"] = ((hour >= 0.0) & (hour <= 6.0)).astype(np.int8)

    # Amount & card-testing micro-transaction features
    out["log_amount"] = np.log1p(out["Amount"])
    out["is_micro_tx"] = (out["Amount"] <= 10.0).astype(np.int8)
    out["is_high_ticket"] = (out["Amount"] >= 200.0).astype(np.int8)

    # Strictly causal trailing window features (past 100 transactions)
    roll_mean = out["Amount"].rolling(window=100, min_periods=1).mean()
    roll_std = out["Amount"].rolling(window=100, min_periods=1).std().fillna(1.0).clip(lower=1.0)
    out["amt_zscore_100"] = (out["Amount"] - roll_mean) / roll_std

    # Inter-transaction time gap (velocity proxy)
    out["tx_time_delta"] = out["Time"].diff().fillna(0.0).clip(lower=0.0)
    out["log_tx_time_delta"] = np.log1p(out["tx_time_delta"])

    # Latent PCA manifold summary features
    v_cols = [f"V{i}" for i in range(1, 29)]
    v_mat = out[v_cols].to_numpy(dtype=np.float64)
    out["v_l2_norm"] = np.linalg.norm(v_mat, axis=1)
    out["v_abs_max"] = np.max(np.abs(v_mat), axis=1)
    out["v_fraud_composite"] = (
        np.abs(out["V14"]) + np.abs(out["V12"]) + np.abs(out["V17"]) + np.abs(out["V10"])
    )
    return out


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically by Time to avoid future leakage."""
    n = len(df)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))
    return (
        df.iloc[:i_train].copy(),
        df.iloc[i_train:i_val].copy(),
        df.iloc[i_val:].copy(),
    )


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return modeling feature names (excluding raw chronological Time and target Class)."""
    exclude = {"Time", "Class"}
    return [c for c in df.columns if c not in exclude]
