"""
feature_engineering.py
-----------------------
Feature engineering pipeline for the
Smart City Traffic Intelligence & Air Quality Monitoring System.

Transforms cleaned data into ML-ready feature matrices for both
traffic density prediction and AQI forecasting tasks.

Key transformations
-------------------
• Lag features (1h, 3h, 6h, 24h)
• Rolling statistics (mean, std, min, max)
• Cyclic encoding of time features (sin/cos)
• Pollution composite index
• Interaction features
• Label encoding + one-hot encoding
• Feature scaling
• Train / validation / test split
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import get_data_path, setup_logger, save_metadata, timestamp

logger = setup_logger("feature_engineering")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  CYCLIC ENCODING
# ══════════════════════════════════════════════════════════════════════════════

def cyclic_encode(df: pd.DataFrame, col: str, max_val: int) -> pd.DataFrame:
    """
    Replace a periodic integer column with sine/cosine pair to preserve
    cyclicity (e.g. hour 23 → hour 0 should be close in feature space).
    """
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  TRAFFIC FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_traffic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature matrix for the traffic density prediction model.

    Input
    -----
    df : Cleaned traffic DataFrame (output of clean_traffic()).

    Returns
    -------
    df : DataFrame with all engineered features appended.
    """
    logger.info("Engineering traffic features from %d rows…", len(df))

    df = df.copy()
    df.sort_values(["junction", "date_time"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Cyclic time encoding ─────────────────────────────────────────────────
    df = cyclic_encode(df, "hour",        max_val=24)
    df = cyclic_encode(df, "day_of_week", max_val=7)
    df = cyclic_encode(df, "month",       max_val=12) if "month" in df.columns else df

    # ── Lag features (grouped by junction) ──────────────────────────────────
    for lag_h in [1, 3, 6, 24]:
        df[f"vehicles_lag_{lag_h}h"] = (
            df.groupby("junction")["vehicles"]
            .shift(lag_h)
        )

    # ── Rolling statistics (last 3 h and 24 h) ───────────────────────────────
    for window, label in [(3, "3h"), (24, "24h")]:
        grp = df.groupby("junction")["vehicles"]
        df[f"vehicles_roll_mean_{label}"] = grp.transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )
        df[f"vehicles_roll_std_{label}"] = grp.transform(
            lambda s: s.rolling(window, min_periods=1).std().fillna(0)
        )
        df[f"vehicles_roll_max_{label}"] = grp.transform(
            lambda s: s.rolling(window, min_periods=1).max()
        )

    # ── Junction label encoding ───────────────────────────────────────────────
    le = LabelEncoder()
    df["junction_enc"] = le.fit_transform(df["junction"].astype(str))

    # ── Peak-hour flag ────────────────────────────────────────────────────────
    df["is_peak_morning"] = df["hour"].between(8,  10).astype(int)
    df["is_peak_evening"] = df["hour"].between(17, 20).astype(int)
    df["is_peak"]         = (df["is_peak_morning"] | df["is_peak_evening"]).astype(int)

    # ── Interaction: weekend × peak ──────────────────────────────────────────
    df["weekend_peak_interaction"] = df["is_weekend"] * df["is_peak"]

    # ── Drop rows that still have NaN (from lag/rolling) ────────────────────
    original_len = len(df)
    feature_cols = [c for c in df.columns if c.startswith("vehicles_lag") or
                    c.startswith("vehicles_roll")]
    df.dropna(subset=feature_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)
    logger.info(
        "  Dropped %d rows with NaN lag/rolling values.",
        original_len - len(df),
    )

    logger.info("Traffic feature engineering complete. Shape: %s", df.shape)
    return df


def get_traffic_feature_columns() -> list[str]:
    """Return the ordered list of feature columns used for traffic modelling."""
    base = [
        "hour_sin", "hour_cos",
        "day_of_week_sin", "day_of_week_cos",
        "is_weekend",
        "is_peak", "is_peak_morning", "is_peak_evening",
        "weekend_peak_interaction",
        "junction_enc",
        "vehicles_lag_1h",
        "vehicles_lag_3h",
        "vehicles_lag_6h",
        "vehicles_lag_24h",
        "vehicles_roll_mean_3h",
        "vehicles_roll_std_3h",
        "vehicles_roll_max_3h",
        "vehicles_roll_mean_24h",
        "vehicles_roll_std_24h",
        "vehicles_roll_max_24h",
    ]
    optional = ["month_sin", "month_cos"]
    return base + optional


# ══════════════════════════════════════════════════════════════════════════════
# 3.  AIR QUALITY FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_aqi_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the full feature matrix for AQI forecasting.

    Input
    -----
    df : Cleaned air quality DataFrame (output of clean_air_quality()).

    Returns
    -------
    df : DataFrame with all engineered features appended.
    """
    logger.info("Engineering AQI features from %d rows…", len(df))

    df = df.copy()
    df.sort_values(["city", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Cyclic time encoding ─────────────────────────────────────────────────
    for col, max_val in [("hour", 24), ("month", 12), ("day_of_week", 7)]:
        if col in df.columns:
            df = cyclic_encode(df, col, max_val)

    # ── Pollution composite index ────────────────────────────────────────────
    pollutants = ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
    available  = [p for p in pollutants if p in df.columns]
    if available:
        df["pollution_composite"] = df[available].mean(axis=1)
        df["pm_ratio"]            = df.get("pm2_5", 0) / (df.get("pm10", 1) + 1e-6)

    # ── Lag features (per city) ──────────────────────────────────────────────
    for lag in [1, 7, 30]:   # 1 day, 1 week, 1 month
        df[f"aqi_lag_{lag}d"] = df.groupby("city")["aqi"].shift(lag)

    # ── Rolling AQI stats ────────────────────────────────────────────────────
    for window, label in [(7, "7d"), (30, "30d")]:
        grp = df.groupby("city")["aqi"]
        df[f"aqi_roll_mean_{label}"] = grp.transform(
            lambda s: s.rolling(window, min_periods=1).mean()
        )
        df[f"aqi_roll_max_{label}"]  = grp.transform(
            lambda s: s.rolling(window, min_periods=1).max()
        )

    # ── City label encoding ──────────────────────────────────────────────────
    le = LabelEncoder()
    df["city_enc"] = le.fit_transform(df["city"].astype(str))

    # ── Season ───────────────────────────────────────────────────────────────
    def _season(m):
        if m in (12, 1, 2):   return 0  # Winter
        if m in (3, 4, 5):    return 1  # Spring
        if m in (6, 7, 8, 9): return 2  # Monsoon
        return 3                         # Autumn

    if "month" in df.columns:
        df["season"] = df["month"].apply(_season)

    # ── Drop NaN lags ────────────────────────────────────────────────────────
    lag_cols = [c for c in df.columns if "aqi_lag" in c or "aqi_roll" in c]
    df.dropna(subset=lag_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info("AQI feature engineering complete. Shape: %s", df.shape)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4.  TRAIN / VALIDATION / TEST SPLIT + SCALING
# ══════════════════════════════════════════════════════════════════════════════

def prepare_traffic_ml_dataset(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size:  float = 0.15,
    scaler_type: str = "robust",
) -> dict:
    """
    Prepare the traffic dataset for model training.

    Parameters
    ----------
    df           : Feature-engineered traffic DataFrame.
    test_size    : Fraction of data for the held-out test set.
    val_size     : Fraction of remaining data for validation set.
    scaler_type  : One of 'standard', 'minmax', 'robust'.

    Returns
    -------
    A dict with keys:
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        scaler, feature_cols
    """
    feature_cols = [
        c for c in get_traffic_feature_columns() if c in df.columns
    ]
    target_col = "vehicles"

    df = df.dropna(subset=feature_cols + [target_col])

    X = df[feature_cols].values
    y = df[target_col].values

    # Chronological split (no shuffle to respect time order)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )
    val_frac = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac, shuffle=False
    )

    # Scaling
    scaler_map = {
        "standard": StandardScaler,
        "minmax":   MinMaxScaler,
        "robust":   RobustScaler,
    }
    ScalerClass = scaler_map.get(scaler_type, RobustScaler)
    scaler = ScalerClass()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    logger.info(
        "Dataset split — train: %d | val: %d | test: %d | features: %d",
        len(X_train), len(X_val), len(X_test), len(feature_cols),
    )

    return {
        "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val, "y_test": y_test,
        "scaler":  scaler,
        "feature_cols": feature_cols,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5.  ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════════

def run_feature_engineering() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    End-to-end feature engineering pipeline.

    1. Load cleaned datasets
    2. Apply feature engineering
    3. Save processed datasets
    4. Build ML-ready split for traffic model

    Returns
    -------
    traf_fe : Traffic feature-engineered DataFrame
    air_fe  : AQI feature-engineered DataFrame
    ml_data : Dict from prepare_traffic_ml_dataset()
    """
    cleaned_path   = get_data_path("cleaned")
    processed_path = get_data_path("processed")

    # Load cleaned
    air_path  = cleaned_path / "air_quality_cleaned.csv"
    traf_path = cleaned_path / "traffic_cleaned.csv"

    if not air_path.exists() or not traf_path.exists():
        logger.error(
            "Cleaned data not found. Run data_cleaning.py first."
        )
        raise FileNotFoundError("Missing cleaned CSV files.")

    air_df  = pd.read_csv(air_path,  parse_dates=["date"])
    traf_df = pd.read_csv(traf_path, parse_dates=["date_time"])

    # Feature engineering
    traf_fe = engineer_traffic_features(traf_df)
    air_fe  = engineer_aqi_features(air_df)

    # Save processed datasets
    traf_fe.to_csv(processed_path / "traffic_features.csv", index=False)
    air_fe.to_csv( processed_path / "aqi_features.csv",     index=False)
    logger.info("Processed datasets saved to %s", processed_path)

    # ML dataset
    ml_data = prepare_traffic_ml_dataset(traf_fe)

    # Metadata
    meta = {
        "generated_at": timestamp(),
        "traffic_features": {
            "shape":    list(traf_fe.shape),
            "features": ml_data["feature_cols"],
            "target":   "vehicles",
        },
        "aqi_features": {
            "shape":   list(air_fe.shape),
        },
    }
    save_metadata(meta, processed_path / "feature_metadata.json")

    logger.info("✓ Feature engineering pipeline complete.")
    return traf_fe, air_fe, ml_data


if __name__ == "__main__":
    traf_fe, air_fe, ml_data = run_feature_engineering()
    print(f"\nTraffic features shape : {traf_fe.shape}")
    print(f"AQI features shape     : {air_fe.shape}")
    print(f"X_train shape          : {ml_data['X_train'].shape}")
    print(f"Feature columns        : {ml_data['feature_cols']}")
