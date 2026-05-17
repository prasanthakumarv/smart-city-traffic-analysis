"""
prediction.py
-------------
Inference module for the Smart City Traffic Intelligence &
Air Quality Monitoring System.

Provides:
  • load_model()        — Load saved model + scaler
  • predict_traffic()   — Single-point prediction
  • batch_predict()     — DataFrame-level batch inference
  • generate_forecast() — Multi-step ahead forecast
  • generate_smart_recommendations() — AI insight generator
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    categorize_traffic,
    categorize_aqi,
    get_models_path,
    setup_logger,
)

logger = setup_logger("prediction")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════

_model_cache:  dict = {}
_scaler_cache: dict = {}


def load_model(model_path: Path | None = None, scaler_path: Path | None = None):
    """
    Load and cache the trained model and scaler.

    Parameters
    ----------
    model_path  : Path to .pkl file (defaults to models/traffic_model.pkl)
    scaler_path : Path to .pkl file (defaults to models/scaler.pkl)

    Returns
    -------
    (model, scaler) tuple
    """
    models_dir = get_models_path()
    mp = Path(model_path)  if model_path  else models_dir / "traffic_model.pkl"
    sp = Path(scaler_path) if scaler_path else models_dir / "scaler.pkl"

    key = str(mp)
    if key not in _model_cache:
        if not mp.exists():
            raise FileNotFoundError(
                f"Model not found at {mp}. Run src/train_model.py first."
            )
        _model_cache[key]  = joblib.load(mp)
        _scaler_cache[key] = joblib.load(sp) if sp.exists() else None
        logger.info("Model loaded from %s", mp)

    return _model_cache[key], _scaler_cache[key]


# ══════════════════════════════════════════════════════════════════════════════
# 2.  SINGLE-POINT PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def predict_traffic(
    hour:              int,
    day_of_week:       int,
    month:             int,
    is_weekend:        int,
    junction_enc:      int,
    vehicles_lag_1h:   float = 1200.0,
    vehicles_lag_3h:   float = 1100.0,
    vehicles_lag_6h:   float = 1000.0,
    vehicles_lag_24h:  float = 1050.0,
    roll_mean_3h:      float = 1150.0,
    roll_std_3h:       float = 200.0,
    roll_max_3h:       float = 1400.0,
    roll_mean_24h:     float = 1100.0,
    roll_std_24h:      float = 250.0,
    roll_max_24h:      float = 1600.0,
) -> dict:
    """
    Predict traffic density for a single observation.

    Returns
    -------
    dict with keys: prediction (float), category (str), confidence (str)
    """
    model, scaler = load_model()

    # Build feature vector (must match training feature order)
    hour_sin   = np.sin(2 * np.pi * hour        / 24)
    hour_cos   = np.cos(2 * np.pi * hour        / 24)
    dow_sin    = np.sin(2 * np.pi * day_of_week / 7)
    dow_cos    = np.cos(2 * np.pi * day_of_week / 7)
    month_sin  = np.sin(2 * np.pi * month       / 12)
    month_cos  = np.cos(2 * np.pi * month       / 12)
    is_peak_m  = int(8 <= hour <= 10)
    is_peak_e  = int(17 <= hour <= 20)
    is_peak    = int(is_peak_m or is_peak_e)
    wknd_peak  = is_weekend * is_peak

    features = np.array([[
        hour_sin, hour_cos,
        dow_sin,  dow_cos,
        is_weekend,
        is_peak, is_peak_m, is_peak_e,
        wknd_peak,
        junction_enc,
        vehicles_lag_1h,
        vehicles_lag_3h,
        vehicles_lag_6h,
        vehicles_lag_24h,
        roll_mean_3h,
        roll_std_3h,
        roll_max_3h,
        roll_mean_24h,
        roll_std_24h,
        roll_max_24h,
        month_sin, month_cos,
    ]])

    if scaler is not None:
        features = scaler.transform(features)

    pred = float(model.predict(features)[0])
    pred = max(0.0, pred)

    category = categorize_traffic(pred)
    confidence = _confidence_label(pred)

    logger.info(
        "Prediction — %.0f vehicles/h | %s | %s", pred, category, confidence
    )

    return {
        "prediction": round(pred, 1),
        "category":   category,
        "confidence": confidence,
        "inputs": {
            "hour": hour, "day_of_week": day_of_week, "month": month,
            "is_weekend": is_weekend, "junction_enc": junction_enc,
        },
    }


def _confidence_label(vehicles_per_hour: float) -> str:
    """Heuristic confidence label based on how 'typical' the value is."""
    if 200 <= vehicles_per_hour <= 4000:
        return "High"
    if 50  <= vehicles_per_hour <= 6000:
        return "Medium"
    return "Low"


# ══════════════════════════════════════════════════════════════════════════════
# 3.  BATCH PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def batch_predict(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """
    Run batch predictions on a feature-engineered DataFrame.

    Parameters
    ----------
    df           : DataFrame with all required feature columns.
    feature_cols : Ordered list of feature column names.

    Returns
    -------
    df with new columns: 'predicted_vehicles', 'predicted_category'
    """
    model, scaler = load_model()

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    X = df[feature_cols].values
    if scaler is not None:
        X = scaler.transform(X)

    preds = model.predict(X)
    preds = np.clip(preds, 0, None)

    df = df.copy()
    df["predicted_vehicles"] = preds.round(1)
    df["predicted_category"] = [categorize_traffic(p) for p in preds]

    logger.info("Batch prediction complete: %d rows.", len(df))
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MULTI-STEP FORECAST
# ══════════════════════════════════════════════════════════════════════════════

def generate_forecast(
    start_datetime: datetime,
    junction_enc:   int,
    hours_ahead:    int = 24,
    base_vehicles:  float = 1200.0,
) -> pd.DataFrame:
    """
    Generate an hour-by-hour traffic forecast for the next `hours_ahead` hours.

    Uses a simple autoregressive loop: each step's prediction becomes the
    next step's lag-1 feature.

    Returns
    -------
    DataFrame with columns: datetime, predicted_vehicles, category
    """
    model, scaler = load_model()

    records = []
    prev_vehicles = [base_vehicles] * 24   # circular buffer (last 24h)

    for h in range(hours_ahead):
        dt         = start_datetime + timedelta(hours=h)
        hour       = dt.hour
        dow        = dt.weekday()
        month      = dt.month
        is_weekend = int(dow >= 5)

        lag_1h  = prev_vehicles[-1]
        lag_3h  = np.mean(prev_vehicles[-3:])
        lag_6h  = np.mean(prev_vehicles[-6:])
        lag_24h = np.mean(prev_vehicles[-24:])

        roll3  = np.array(prev_vehicles[-3:])
        roll24 = np.array(prev_vehicles[-24:])

        result = predict_traffic(
            hour=hour, day_of_week=dow, month=month,
            is_weekend=is_weekend, junction_enc=junction_enc,
            vehicles_lag_1h=lag_1h, vehicles_lag_3h=lag_3h,
            vehicles_lag_6h=lag_6h, vehicles_lag_24h=lag_24h,
            roll_mean_3h=float(roll3.mean()), roll_std_3h=float(roll3.std()),
            roll_max_3h=float(roll3.max()),
            roll_mean_24h=float(roll24.mean()), roll_std_24h=float(roll24.std()),
            roll_max_24h=float(roll24.max()),
        )

        pred = result["prediction"]
        prev_vehicles.append(pred)
        if len(prev_vehicles) > 24:
            prev_vehicles.pop(0)

        records.append({
            "datetime":           dt,
            "hour":               hour,
            "predicted_vehicles": pred,
            "category":           result["category"],
        })

    forecast_df = pd.DataFrame(records)
    logger.info("Forecast generated: %d hours from %s", hours_ahead, start_datetime)
    return forecast_df


# ══════════════════════════════════════════════════════════════════════════════
# 5.  SMART CITY RECOMMENDATIONS
# ══════════════════════════════════════════════════════════════════════════════

def generate_smart_recommendations(
    avg_aqi:          float,
    avg_vehicles:     float,
    peak_hour:        int,
    top_polluted_city: str,
    congestion_level: str,
) -> list[dict]:
    """
    Generate AI-powered smart city recommendations based on current metrics.

    Returns
    -------
    List of recommendation dicts: {category, priority, recommendation, icon}
    """
    recs = []

    # AQI-based
    if avg_aqi > 300:
        recs.append({
            "category":      "Air Quality Emergency",
            "priority":      "Critical",
            "recommendation": (
                f"{top_polluted_city} is experiencing Severe AQI ({avg_aqi:.0f}). "
                "Activate emergency protocols: restrict heavy vehicles, "
                "issue public health alerts, and enable industrial emission caps."
            ),
            "icon": "🔴",
        })
    elif avg_aqi > 200:
        recs.append({
            "category":      "Air Quality Alert",
            "priority":      "High",
            "recommendation": (
                f"AQI at {avg_aqi:.0f} (Poor). Deploy water sprinklers on "
                "major roads, enforce odd-even vehicle scheme, and advise "
                "citizens to wear N95 masks outdoors."
            ),
            "icon": "🟠",
        })
    elif avg_aqi > 100:
        recs.append({
            "category":      "Moderate Pollution",
            "priority":      "Medium",
            "recommendation": (
                "Encourage public transport use and promote EV adoption. "
                "Plant trees in high-pollution corridors."
            ),
            "icon": "🟡",
        })
    else:
        recs.append({
            "category":      "Good Air Quality",
            "priority":      "Low",
            "recommendation": (
                "Air quality is within safe limits. Continue monitoring and "
                "maintain green infrastructure."
            ),
            "icon": "🟢",
        })

    # Traffic-based
    if congestion_level in ("Congested", "Gridlock"):
        recs.append({
            "category":      "Traffic Congestion",
            "priority":      "High",
            "recommendation": (
                f"Severe congestion detected ({avg_vehicles:.0f} vehicles/h). "
                f"Peak hour: {peak_hour:02d}:00. Recommend dynamic signal timing, "
                "rerouting alerts via app, and staggered office hours policy."
            ),
            "icon": "🚦",
        })
    elif congestion_level == "Dense":
        recs.append({
            "category":      "Traffic Management",
            "priority":      "Medium",
            "recommendation": (
                "Traffic density is high. Consider green wave signal synchronisation "
                "and promote carpooling initiatives."
            ),
            "icon": "🚗",
        })

    # Time-specific
    if 7 <= peak_hour <= 10:
        recs.append({
            "category":      "Peak Hours",
            "priority":      "Medium",
            "recommendation": (
                "Morning rush hour pattern detected. Activate park-and-ride schemes, "
                "increase bus frequency on key routes, and alert commuters via SMS."
            ),
            "icon": "🌅",
        })
    elif 16 <= peak_hour <= 20:
        recs.append({
            "category":      "Evening Rush",
            "priority":      "Medium",
            "recommendation": (
                "Evening peak anticipated. Coordinate with metro authorities for "
                "additional services and open HOV lanes."
            ),
            "icon": "🌆",
        })

    # Smart city investment
    recs.append({
        "category":      "Smart Infrastructure",
        "priority":      "Low",
        "recommendation": (
            "Deploy IoT sensors at high-congestion junctions for real-time data. "
            "Integrate ML forecasting with adaptive traffic signal controllers."
        ),
        "icon": "🏙️",
    })

    return recs


# ── CLI Entry Point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Single-point Traffic Prediction ===")
    result = predict_traffic(
        hour=8, day_of_week=1, month=3,
        is_weekend=0, junction_enc=3,
    )
    print(f"Prediction : {result['prediction']} vehicles/h")
    print(f"Category   : {result['category']}")
    print(f"Confidence : {result['confidence']}")

    print("\n=== 12-Hour Forecast ===")
    fc = generate_forecast(
        start_datetime=datetime(2024, 3, 18, 6),
        junction_enc=3,
        hours_ahead=12,
    )
    print(fc[["datetime", "predicted_vehicles", "category"]].to_string())

    print("\n=== Smart Recommendations ===")
    for r in generate_smart_recommendations(
        avg_aqi=220, avg_vehicles=2500, peak_hour=9,
        top_polluted_city="Delhi", congestion_level="Dense"
    ):
        print(f"{r['icon']} [{r['priority']}] {r['category']}: {r['recommendation'][:80]}…")
