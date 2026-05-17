"""
utils.py
--------
Utility functions for the Smart City Traffic Intelligence &
Air Quality Monitoring System.

Provides logging, path management, AQI categorization,
and common helper routines used across all modules.
"""

import os
import json
import logging
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd

# ── Path Management ───────────────────────────────────────────────────────────

def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent



# ── Logging Setup ─────────────────────────────────────────────────────────────

def setup_logger(name: str, log_level: int = logging.INFO) -> logging.Logger:
    """Configure and return a named logger with console + file handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(log_level)

    if not logger.handlers:
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        log_dir = get_project_root() / "logs"
        log_dir.mkdir(exist_ok=True)
        fh = logging.FileHandler(log_dir / f"{name}.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


logger = setup_logger("utils")


def get_data_path(subfolder: str = "raw") -> Path:
    """Return the path to a data subfolder (raw / cleaned / processed)."""
    valid = {"raw", "cleaned", "processed"}
    if subfolder not in valid:
        raise ValueError(f"subfolder must be one of {valid}, got '{subfolder}'")
    path = get_project_root() / "data" / subfolder
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_visuals_path(subfolder: str = "charts") -> Path:
    """Return the path to a visuals subfolder (charts / heatmaps / maps)."""
    path = get_project_root() / "visuals" / subfolder
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_path() -> Path:
    """Return the path to the models directory."""
    path = get_project_root() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ── AQI Utilities ─────────────────────────────────────────────────────────────

AQI_BREAKPOINTS: Dict[str, Tuple[float, float]] = {
    "Good":            (0,   50),
    "Satisfactory":    (51,  100),
    "Moderate":        (101, 200),
    "Poor":            (201, 300),
    "Very Poor":       (301, 400),
    "Severe":          (401, 500),
}

AQI_COLORS: Dict[str, str] = {
    "Good":         "#00e400",
    "Satisfactory": "#92d050",
    "Moderate":     "#ffff00",
    "Poor":         "#ff7e00",
    "Very Poor":    "#ff0000",
    "Severe":       "#8f3f97",
}


def categorize_aqi(aqi_value: float) -> str:
    """Return an AQI category string for a given numeric AQI value."""
    if pd.isna(aqi_value):
        return "Unknown"
    for category, (lo, hi) in AQI_BREAKPOINTS.items():
        if lo <= aqi_value <= hi:
            return category
    return "Severe" if aqi_value > 500 else "Unknown"


def aqi_color(aqi_value: float) -> str:
    """Return a hex color string for a given AQI value."""
    return AQI_COLORS.get(categorize_aqi(aqi_value), "#999999")


def compute_aqi_from_pm25(pm25: float) -> float:
    """
    Approximate AQI from PM2.5 concentration (µg/m³).
    Uses US EPA linear interpolation formula.
    """
    # (C_low, C_high, I_low, I_high)
    breakpoints = [
        (0.0,   12.0,   0,   50),
        (12.1,  35.4,  51,  100),
        (35.5,  55.4, 101,  150),
        (55.5, 150.4, 151,  200),
        (150.5, 250.4, 201,  300),
        (250.5, 350.4, 301,  400),
        (350.5, 500.4, 401,  500),
    ]
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= pm25 <= c_hi:
            aqi = ((i_hi - i_lo) / (c_hi - c_lo)) * (pm25 - c_lo) + i_lo
            return round(aqi, 1)
    return 500.0  # Beyond scale


# ── Traffic Utilities ─────────────────────────────────────────────────────────

TRAFFIC_LABELS: Dict[str, Tuple[int, int]] = {
    "Free Flow":   (0,    500),
    "Moderate":    (501,  1500),
    "Dense":       (1501, 3000),
    "Congested":   (3001, 5000),
    "Gridlock":    (5001, 9999),
}

TRAFFIC_COLORS: Dict[str, str] = {
    "Free Flow":  "#2ecc71",
    "Moderate":   "#f1c40f",
    "Dense":      "#e67e22",
    "Congested":  "#e74c3c",
    "Gridlock":   "#8e44ad",
}


def categorize_traffic(vehicles_per_hour: float) -> str:
    """Return a traffic density category for the given vehicle count."""
    if pd.isna(vehicles_per_hour):
        return "Unknown"
    for label, (lo, hi) in TRAFFIC_LABELS.items():
        if lo <= vehicles_per_hour <= hi:
            return label
    return "Gridlock"


def traffic_color(vehicles_per_hour: float) -> str:
    """Return a hex color for a traffic density value."""
    return TRAFFIC_COLORS.get(categorize_traffic(vehicles_per_hour), "#999999")


# ── DataFrame Utilities ───────────────────────────────────────────────────────

def memory_usage_mb(df: pd.DataFrame) -> float:
    """Return the memory footprint of a DataFrame in megabytes."""
    return df.memory_usage(deep=True).sum() / 1_048_576


def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downcast numeric columns to reduce DataFrame memory usage.
    Typically achieves 50–70 % reduction on mixed-type datasets.
    """
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")
    return df


def detect_outliers_iqr(
    series: pd.Series, factor: float = 1.5
) -> pd.Series:
    """
    Return a boolean mask where True marks outliers using the IQR method.

    Parameters
    ----------
    series : pd.Series   Numeric column to analyse.
    factor : float       IQR multiplier (default 1.5 = standard Tukey fence).
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - factor * iqr
    upper = q3 + factor * iqr
    return (series < lower) | (series > upper)


def remove_outliers(
    df: pd.DataFrame, columns: list, factor: float = 1.5
) -> pd.DataFrame:
    """
    Remove rows where any of the given columns contains an IQR outlier.
    Returns the cleaned DataFrame and prints a summary.
    """
    original_len = len(df)
    mask = pd.Series(False, index=df.index)
    for col in columns:
        if col in df.columns:
            mask |= detect_outliers_iqr(df[col], factor)
    df_clean = df[~mask].copy()
    removed = original_len - len(df_clean)
    logger.info(
        "Outlier removal: %d rows removed (%.1f %%) from %d columns.",
        removed, 100 * removed / max(original_len, 1), len(columns),
    )
    return df_clean


# ── Time Utilities ────────────────────────────────────────────────────────────

def extract_time_features(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    """
    Add temporal feature columns derived from a datetime column.
    Adds: year, month, day, hour, day_of_week, week_of_year,
          is_weekend, quarter, time_of_day (Morning/Afternoon/Evening/Night).
    """
    dt = pd.to_datetime(df[datetime_col], errors="coerce")
    df["year"]         = dt.dt.year
    df["month"]        = dt.dt.month
    df["day"]          = dt.dt.day
    df["hour"]         = dt.dt.hour
    df["day_of_week"]  = dt.dt.dayofweek          # 0 = Monday
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (dt.dt.dayofweek >= 5).astype(int)
    df["quarter"]      = dt.dt.quarter

    def _time_of_day(h: int) -> str:
        if 5 <= h < 12:
            return "Morning"
        if 12 <= h < 17:
            return "Afternoon"
        if 17 <= h < 21:
            return "Evening"
        return "Night"

    df["time_of_day"] = df["hour"].apply(_time_of_day)
    logger.info("Time features extracted from '%s'.", datetime_col)
    return df


# ── Metrics Utilities ─────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute regression evaluation metrics.

    Returns a dict with:
        mae  — Mean Absolute Error
        rmse — Root Mean Squared Error
        mse  — Mean Squared Error
        r2   — R² coefficient of determination
        mape — Mean Absolute Percentage Error (%)
    """
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    mae  = mean_absolute_error(y_true, y_pred)
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    # MAPE (guard against zero division)
    nonzero = y_true != 0
    mape = (
        np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
        if nonzero.any()
        else float("nan")
    )

    metrics = {"mae": mae, "rmse": rmse, "mse": mse, "r2": r2, "mape": mape}
    logger.info(
        "Model metrics — MAE: %.3f | RMSE: %.3f | R²: %.4f | MAPE: %.2f%%",
        mae, rmse, r2, mape,
    )
    return metrics


# ── Misc ──────────────────────────────────────────────────────────────────────

def save_metadata(metadata: Dict[str, Any], filepath: Path) -> None:
    """Persist a metadata dictionary as a JSON file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    logger.info("Metadata saved to %s", filepath)


def load_metadata(filepath: Path) -> Dict[str, Any]:
    """Load a JSON metadata file and return the parsed dict."""
    with open(filepath) as f:
        return json.load(f)


def file_checksum(filepath: Path) -> str:
    """Return the MD5 hex digest of a file (useful for cache validation)."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def timestamp() -> str:
    """Return a filesystem-safe ISO-8601 timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
