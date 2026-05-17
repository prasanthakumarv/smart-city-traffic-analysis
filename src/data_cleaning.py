"""
data_cleaning.py
----------------
Data ingestion, validation, and cleaning pipeline for the
Smart City Traffic Intelligence & Air Quality Monitoring System.

Handles:
  • Synthetic dataset generation (mirrors real Kaggle schema)
  • Null-value imputation strategies
  • Duplicate removal
  • Datetime standardisation
  • Outlier capping (Winsorisation)
  • Schema validation
  • Export to cleaned/ directory
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow imports from sibling package when run as a script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    get_data_path,
    extract_time_features,
    remove_outliers,
    reduce_memory,
    setup_logger,
    save_metadata,
    timestamp,
)

logger = setup_logger("data_cleaning")

# ── Constants ─────────────────────────────────────────────────────────────────

RANDOM_SEED = 42
N_AIR_ROWS  = 15_000   # Synthetic AQI records
N_TRAF_ROWS = 12_000   # Synthetic traffic records

CITIES = [
    "Delhi", "Mumbai", "Bengaluru", "Chennai",
    "Hyderabad", "Kolkata", "Pune", "Ahmedabad",
]

JUNCTIONS = [f"Junction_{i}" for i in range(1, 17)]


# ══════════════════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC DATA GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_air_quality_data(n: int = N_AIR_ROWS) -> pd.DataFrame:
    """
    Generate a synthetic air-quality dataset that mirrors the schema of the
    Kaggle 'Air Quality Data in India' dataset.

    Columns
    -------
    city, date, pm2_5, pm10, no, no2, nox, nh3, co, so2, o3,
    benzene, toluene, xylene, aqi, aqi_bucket
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n_cities = len(CITIES)

    dates = pd.date_range("2015-01-01", "2023-12-31", freq="6h")
    sampled_dates = rng.choice(dates, size=n, replace=True)

    city_idx = rng.integers(0, n_cities, size=n)
    # City-level pollution offsets (Delhi/Kolkata higher baseline)
    offsets = {
        "Delhi": 1.8, "Kolkata": 1.5, "Mumbai": 1.2,
        "Ahmedabad": 1.1, "Hyderabad": 1.0, "Chennai": 0.9,
        "Pune": 0.85, "Bengaluru": 0.8,
    }
    city_names = [CITIES[i] for i in city_idx]
    city_factor = np.array([offsets[c] for c in city_names])

    # Seasonality: winter months boost PM
    months = pd.DatetimeIndex(sampled_dates).month
    season_factor = np.where((months >= 11) | (months <= 2), 1.4, 1.0)

    pm2_5   = np.clip(rng.lognormal(3.5, 0.8, n) * city_factor * season_factor, 5, 500)
    pm10    = pm2_5 * rng.uniform(1.5, 2.5, n)
    no      = np.clip(rng.exponential(8,  n) * city_factor, 0.1, 150)
    no2     = np.clip(rng.exponential(25, n) * city_factor, 0.5, 200)
    nox     = no + no2 + rng.exponential(5, n)
    nh3     = np.clip(rng.exponential(12, n) * city_factor, 0.1, 80)
    co      = np.clip(rng.lognormal(0.5, 0.7, n) * city_factor, 0.05, 50)
    so2     = np.clip(rng.exponential(14, n) * city_factor, 0.1, 120)
    o3      = np.clip(rng.normal(45, 20, n), 1, 200)
    benzene = np.clip(rng.exponential(2, n), 0.01, 30)
    toluene = np.clip(rng.exponential(6, n), 0.01, 80)
    xylene  = np.clip(rng.exponential(3, n), 0.01, 50)

    # AQI derived from PM2.5 (simplified linear mapping)
    aqi_raw = pm2_5 * 1.8 + rng.normal(0, 15, n)
    aqi     = np.clip(aqi_raw, 0, 500).round(1)

    def _bucket(v):
        if v <= 50:   return "Good"
        if v <= 100:  return "Satisfactory"
        if v <= 200:  return "Moderate"
        if v <= 300:  return "Poor"
        if v <= 400:  return "Very Poor"
        return "Severe"

    aqi_bucket = [_bucket(v) for v in aqi]

    # Inject ~5 % missing values for realism
    for arr in [pm2_5, pm10, no2, co, so2, o3]:
        miss_idx = rng.choice(n, size=int(n * 0.05), replace=False)
        arr[miss_idx] = np.nan

    df = pd.DataFrame({
        "city":     city_names,
        "date":     sampled_dates,
        "pm2_5":    pm2_5.round(2),
        "pm10":     pm10.round(2),
        "no":       no.round(2),
        "no2":      no2.round(2),
        "nox":      nox.round(2),
        "nh3":      nh3.round(2),
        "co":       co.round(3),
        "so2":      so2.round(2),
        "o3":       o3.round(2),
        "benzene":  benzene.round(3),
        "toluene":  toluene.round(3),
        "xylene":   xylene.round(3),
        "aqi":      aqi,
        "aqi_bucket": aqi_bucket,
    })

    # Duplicate ~2 % rows
    dup_idx = rng.choice(len(df), size=int(n * 0.02), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    logger.info("Generated synthetic air quality data: %d rows.", len(df))
    return df


def generate_traffic_data(n: int = N_TRAF_ROWS) -> pd.DataFrame:
    """
    Generate a synthetic traffic dataset that mirrors the schema of the
    Kaggle 'Traffic Prediction Dataset'.

    Columns
    -------
    junction, date_time, vehicles, day_of_week, hour,
    is_weekend, traffic_category
    """
    rng = np.random.default_rng(RANDOM_SEED + 1)

    dates = pd.date_range("2018-01-01", "2023-12-31", freq="h")
    sampled_dates = rng.choice(dates, size=n, replace=True)
    junction_idx = rng.integers(0, len(JUNCTIONS), size=n)

    hours = pd.DatetimeIndex(sampled_dates).hour
    # Peak hours: 8-10am and 5-8pm
    peak_morning = ((hours >= 8)  & (hours <= 10)).astype(float)
    peak_evening = ((hours >= 17) & (hours <= 20)).astype(float)
    peak_factor  = 1 + 1.5 * peak_morning + 1.3 * peak_evening

    junction_factors = rng.uniform(0.6, 2.0, len(JUNCTIONS))
    junc_factor = junction_factors[junction_idx]

    days_of_week = pd.DatetimeIndex(sampled_dates).dayofweek
    weekend_factor = np.where(days_of_week >= 5, 0.7, 1.0)

    vehicles = np.clip(
        rng.lognormal(5.5, 0.6, n) * peak_factor * junc_factor * weekend_factor,
        10, 9000,
    ).round().astype(int)

    # 3 % missing
    miss_idx = rng.choice(n, size=int(n * 0.03), replace=False)
    vehicles_f = vehicles.astype(float)
    vehicles_f[miss_idx] = np.nan

    def _cat(v):
        if v <= 500:  return "Free Flow"
        if v <= 1500: return "Moderate"
        if v <= 3000: return "Dense"
        if v <= 5000: return "Congested"
        return "Gridlock"

    traffic_cat = [_cat(v) if not np.isnan(v) else "Unknown" for v in vehicles_f]

    df = pd.DataFrame({
        "junction":         [JUNCTIONS[i] for i in junction_idx],
        "date_time":        sampled_dates,
        "vehicles":         vehicles_f,
        "day_of_week":      days_of_week,
        "hour":             hours,
        "is_weekend":       (days_of_week >= 5).astype(int),
        "traffic_category": traffic_cat,
    })

    logger.info("Generated synthetic traffic data: %d rows.", len(df))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2.  CLEANING PIPELINES
# ══════════════════════════════════════════════════════════════════════════════

def clean_air_quality(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for air quality data.

    Steps
    -----
    1. Standardise column names
    2. Parse / standardise date column
    3. Remove exact duplicates
    4. Impute missing numeric values (median per city)
    5. Cap extreme outliers via Winsorisation (1st–99th percentile)
    6. Re-derive AQI bucket after imputation
    7. Add temporal features
    8. Reset index
    """
    logger.info("— Cleaning air quality data (%d rows) —", len(df))

    # 1. Normalise column names
    df.columns = (
        df.columns.str.lower().str.strip()
        .str.replace(r"[\s\.\-]+", "_", regex=True)
    )

    # 2. Parse date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        n_bad_dates = df["date"].isna().sum()
        if n_bad_dates:
            logger.warning("  %d unparseable date values set to NaT.", n_bad_dates)
        df.dropna(subset=["date"], inplace=True)

    # 3. Remove duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    logger.info("  Duplicates removed: %d", before - len(df))

    # 4. Impute numeric columns (median per city)
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    for col in numeric_cols:
        n_miss = df[col].isna().sum()
        if n_miss > 0:
            df[col] = df.groupby("city")[col].transform(
                lambda s: s.fillna(s.median())
            )
            # Fall back to global median if city group still has NaN
            df[col].fillna(df[col].median(), inplace=True)
            logger.info("  Imputed %d NaNs in '%s'.", n_miss, col)

    # 5. Winsorise PM2.5, PM10, AQI at 1–99 pct
    for col in ["pm2_5", "pm10", "aqi"]:
        if col in df.columns:
            lo = df[col].quantile(0.01)
            hi = df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    # 6. Re-derive AQI bucket
    if "aqi" in df.columns:
        from utils import categorize_aqi
        df["aqi_bucket"] = df["aqi"].apply(categorize_aqi)

    # 7. Temporal features
    df = extract_time_features(df, "date")

    # 8. Sort and reset index
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info("  Cleaned air quality data: %d rows remain.", len(df))
    return df


def clean_traffic(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for traffic data.

    Steps
    -----
    1. Standardise column names
    2. Parse datetime column
    3. Remove duplicates
    4. Impute missing vehicle counts (median per junction × hour)
    5. Clip negative vehicle counts
    6. Re-derive traffic category
    7. Add temporal features (if not already present)
    8. Reset index
    """
    logger.info("— Cleaning traffic data (%d rows) —", len(df))

    # 1. Normalise column names
    df.columns = (
        df.columns.str.lower().str.strip()
        .str.replace(r"[\s\.\-]+", "_", regex=True)
    )

    # 2. Parse datetime
    dt_col = next(
        (c for c in df.columns if "date" in c or "time" in c),
        None,
    )
    if dt_col:
        df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
        df.dropna(subset=[dt_col], inplace=True)
        df.rename(columns={dt_col: "date_time"}, inplace=True)

    # 3. Remove duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    logger.info("  Duplicates removed: %d", before - len(df))

    # 4. Impute vehicles (median per junction × hour)
    if "vehicles" in df.columns:
        n_miss = df["vehicles"].isna().sum()
        if n_miss:
            df["vehicles"] = df.groupby(["junction", "hour"])["vehicles"].transform(
                lambda s: s.fillna(s.median())
            )
            df["vehicles"].fillna(df["vehicles"].median(), inplace=True)
            logger.info("  Imputed %d NaNs in 'vehicles'.", n_miss)

        # 5. Clip negatives
        df["vehicles"] = df["vehicles"].clip(lower=0)

    # 6. Re-derive traffic category
    if "vehicles" in df.columns:
        from utils import categorize_traffic
        df["traffic_category"] = df["vehicles"].apply(categorize_traffic)

    # 7. Temporal features (only if missing)
    if "hour" not in df.columns and "date_time" in df.columns:
        df = extract_time_features(df, "date_time")

    # 8. Sort and reset index
    if "date_time" in df.columns:
        df.sort_values("date_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info("  Cleaned traffic data: %d rows remain.", len(df))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 3.  ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════════

def run_cleaning_pipeline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    End-to-end data cleaning pipeline.

    1. Generate (or load) raw data
    2. Save raw CSVs
    3. Clean both datasets
    4. Save cleaned CSVs
    5. Persist metadata JSON

    Returns
    -------
    air_df  : cleaned air quality DataFrame
    traf_df : cleaned traffic DataFrame
    """
    raw_path     = get_data_path("raw")
    cleaned_path = get_data_path("cleaned")

    # ── Generate / load raw data ─────────────────────────────────────────────
    air_raw_path  = raw_path / "air_quality_raw.csv"
    traf_raw_path = raw_path / "traffic_raw.csv"

    if air_raw_path.exists():
        logger.info("Loading existing raw air quality data…")
        air_raw = pd.read_csv(air_raw_path)
    else:
        logger.info("Generating synthetic raw air quality data…")
        air_raw = generate_air_quality_data()
        air_raw.to_csv(air_raw_path, index=False)

    if traf_raw_path.exists():
        logger.info("Loading existing raw traffic data…")
        traf_raw = pd.read_csv(traf_raw_path)
    else:
        logger.info("Generating synthetic raw traffic data…")
        traf_raw = generate_traffic_data()
        traf_raw.to_csv(traf_raw_path, index=False)

    # ── Clean ────────────────────────────────────────────────────────────────
    air_clean  = clean_air_quality(air_raw.copy())
    traf_clean = clean_traffic(traf_raw.copy())

    # ── Memory optimisation ──────────────────────────────────────────────────
    air_clean  = reduce_memory(air_clean)
    traf_clean = reduce_memory(traf_clean)

    # ── Save cleaned CSVs ────────────────────────────────────────────────────
    air_clean.to_csv( cleaned_path / "air_quality_cleaned.csv",  index=False)
    traf_clean.to_csv(cleaned_path / "traffic_cleaned.csv",      index=False)
    logger.info("Cleaned datasets saved to %s", cleaned_path)

    # ── Metadata ─────────────────────────────────────────────────────────────
    metadata = {
        "generated_at":    timestamp(),
        "air_quality": {
            "raw_rows":     len(air_raw),
            "cleaned_rows": len(air_clean),
            "columns":      list(air_clean.columns),
            "cities":       air_clean["city"].unique().tolist() if "city" in air_clean.columns else [],
            "date_range":   [
                str(air_clean["date"].min()) if "date" in air_clean.columns else "N/A",
                str(air_clean["date"].max()) if "date" in air_clean.columns else "N/A",
            ],
        },
        "traffic": {
            "raw_rows":     len(traf_raw),
            "cleaned_rows": len(traf_clean),
            "columns":      list(traf_clean.columns),
            "junctions":    traf_clean["junction"].unique().tolist() if "junction" in traf_clean.columns else [],
        },
    }
    save_metadata(metadata, get_data_path("cleaned") / "cleaning_metadata.json")

    logger.info("✓ Data cleaning pipeline complete.")
    return air_clean, traf_clean


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    air_df, traf_df = run_cleaning_pipeline()
    print(f"\nAir Quality — shape: {air_df.shape}")
    print(air_df.head(3).to_string())
    print(f"\nTraffic — shape: {traf_df.shape}")
    print(traf_df.head(3).to_string())
