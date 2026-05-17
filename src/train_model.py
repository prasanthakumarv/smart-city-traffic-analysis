"""
train_model.py
--------------
Machine Learning training pipeline for the
Smart City Traffic Intelligence & Air Quality Monitoring System.

Models trained
--------------
  1. RandomForestRegressor  — primary traffic density predictor
  2. XGBoostRegressor       — challenger model
  3. LinearRegression       — baseline

Evaluation
----------
  MAE, RMSE, R², MAPE on held-out test set.
  Feature importance bar chart saved to visuals/charts/.

Outputs
-------
  models/traffic_model.pkl  — best model (RandomForest)
  models/scaler.pkl         — fitted feature scaler
  models/model_metadata.json
"""

from __future__ import annotations

import sys
import time
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    get_data_path,
    get_models_path,
    get_visuals_path,
    compute_metrics,
    setup_logger,
    save_metadata,
    timestamp,
)

logger = setup_logger("train_model")


# ══════════════════════════════════════════════════════════════════════════════
# 1.  MODEL DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

def build_models() -> dict:
    """Return a dict of {model_name: unfitted model instance}."""
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        ),
        "Ridge_Baseline": Ridge(alpha=1.0),
    }


# ══════════════════════════════════════════════════════════════════════════════
# 2.  TRAINING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def train_single_model(
    model,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   np.ndarray,
    y_val:   np.ndarray,
) -> dict:
    """Fit one model and return evaluation metrics on val set."""
    logger.info("Training %s…", model_name)
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred_val = model.predict(X_val)
    metrics    = compute_metrics(y_val, y_pred_val)

    logger.info(
        "  %s — MAE: %.2f | RMSE: %.2f | R²: %.4f | time: %.1fs",
        model_name, metrics["mae"], metrics["rmse"], metrics["r2"], elapsed,
    )
    return {**metrics, "train_time_s": elapsed, "model": model}


def select_best_model(results: dict, metric: str = "rmse") -> str:
    """Return the name of the model with the best (lowest) RMSE or (highest) R²."""
    if metric in ("rmse", "mae", "mse", "mape"):
        return min(results, key=lambda k: results[k][metric])
    return max(results, key=lambda k: results[k][metric])


# ══════════════════════════════════════════════════════════════════════════════
# 3.  VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

def plot_feature_importance(
    model,
    feature_cols: list[str],
    top_n: int = 20,
) -> Path:
    """Save a horizontal bar chart of the top-N feature importances."""
    charts_path = get_visuals_path("charts")

    importances = pd.Series(
        model.feature_importances_,
        index=feature_cols,
    ).nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importances)))
    importances.plot(kind="barh", ax=ax, color=colors)

    ax.set_title("Feature Importance — Traffic Density Model", fontsize=15, fontweight="bold")
    ax.set_xlabel("Importance Score")
    ax.set_ylabel("Feature")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    out = charts_path / "feature_importance.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Feature importance chart saved to %s", out)
    return out


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "RandomForest",
) -> Path:
    """Save a scatter of actual vs predicted values on the test set."""
    charts_path = get_visuals_path("charts")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_true, y_pred, alpha=0.4, s=12, color="#2196F3", label="Predictions")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=2, label="Perfect fit")
    ax.set_xlabel("Actual Vehicles / Hour")
    ax.set_ylabel("Predicted Vehicles / Hour")
    ax.set_title(f"{model_name} — Actual vs Predicted", fontsize=13, fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    out = charts_path / "actual_vs_predicted.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Actual vs Predicted chart saved to %s", out)
    return out


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray) -> Path:
    """Save a residuals distribution plot."""
    charts_path = get_visuals_path("charts")

    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=10, color="#FF5722")
    axes[0].axhline(0, color="black", lw=1.5, linestyle="--")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Residuals vs Predicted")

    # Histogram
    axes[1].hist(residuals, bins=50, color="#4CAF50", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="red", lw=2, linestyle="--")
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Residual Distribution")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Residual Analysis", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    out = charts_path / "residuals.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Residuals chart saved to %s", out)
    return out


def plot_model_comparison(results: dict) -> Path:
    """Save a grouped bar chart comparing model metrics."""
    charts_path = get_visuals_path("charts")

    metrics = ["mae", "rmse", "r2"]
    model_names = list(results.keys())
    x = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5))
    palette = ["#3498db", "#e74c3c", "#2ecc71"]

    for i, met in enumerate(metrics):
        vals = [results[m][met] for m in model_names]
        bars = ax.bar(x + i * width, vals, width, label=met.upper(), color=palette[i], alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=8,
            )

    ax.set_xticks(x + width)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_title("Model Comparison — Validation Metrics", fontsize=13, fontweight="bold")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    out = charts_path / "model_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Model comparison chart saved to %s", out)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 4.  ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════════

def run_training_pipeline() -> dict:
    """
    End-to-end model training pipeline.

    1. Load processed ML dataset (or run feature engineering if needed)
    2. Train all models
    3. Select best model
    4. Evaluate on test set
    5. Save model artefacts
    6. Generate diagnostic plots
    7. Save metadata

    Returns
    -------
    A dict with keys: best_model_name, test_metrics, feature_cols, scaler.
    """
    processed_path = get_data_path("processed")
    models_path    = get_models_path()

    # ── Load feature dataset ─────────────────────────────────────────────────
    feat_csv = processed_path / "traffic_features.csv"
    if not feat_csv.exists():
        logger.warning("Processed features not found. Running feature engineering…")
        from feature_engineering import run_feature_engineering
        _, _, ml_data = run_feature_engineering()
    else:
        from feature_engineering import (
            engineer_traffic_features,
            prepare_traffic_ml_dataset,
        )
        traf_df = pd.read_csv(feat_csv, parse_dates=["date_time"])
        ml_data = prepare_traffic_ml_dataset(traf_df)

    X_train      = ml_data["X_train"]
    X_val        = ml_data["X_val"]
    X_test       = ml_data["X_test"]
    y_train      = ml_data["y_train"]
    y_val        = ml_data["y_val"]
    y_test       = ml_data["y_test"]
    scaler       = ml_data["scaler"]
    feature_cols = ml_data["feature_cols"]

    # ── Train all models ─────────────────────────────────────────────────────
    models  = build_models()
    results = {}

    for name, mdl in models.items():
        res = train_single_model(mdl, name, X_train, y_train, X_val, y_val)
        results[name] = res

    # ── Select best model ────────────────────────────────────────────────────
    best_name  = select_best_model(results, metric="rmse")
    best_model = results[best_name]["model"]
    logger.info("Best model on validation set: %s", best_name)

    # ── Final test-set evaluation ────────────────────────────────────────────
    y_pred_test  = best_model.predict(X_test)
    test_metrics = compute_metrics(y_test, y_pred_test)
    logger.info(
        "Test set — MAE: %.2f | RMSE: %.2f | R²: %.4f | MAPE: %.2f%%",
        test_metrics["mae"], test_metrics["rmse"],
        test_metrics["r2"], test_metrics["mape"],
    )

    # ── Save artefacts ────────────────────────────────────────────────────────
    model_path  = models_path / "traffic_model.pkl"
    scaler_path = models_path / "scaler.pkl"
    joblib.dump(best_model, model_path)
    joblib.dump(scaler, scaler_path)
    logger.info("Model saved  → %s", model_path)
    logger.info("Scaler saved → %s", scaler_path)

    # ── Diagnostic plots ──────────────────────────────────────────────────────
    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model, feature_cols)
    plot_actual_vs_predicted(y_test, y_pred_test, best_name)
    plot_residuals(y_test, y_pred_test)

    # Comparison chart needs per-metric values (excluding model objects)
    comparison_results = {
        name: {k: v for k, v in res.items() if k != "model"}
        for name, res in results.items()
    }
    plot_model_comparison(comparison_results)

    # ── Metadata ─────────────────────────────────────────────────────────────
    meta = {
        "trained_at":      timestamp(),
        "best_model":      best_name,
        "feature_cols":    feature_cols,
        "n_features":      len(feature_cols),
        "train_samples":   int(len(X_train)),
        "val_samples":     int(len(X_val)),
        "test_samples":    int(len(X_test)),
        "test_metrics":    {k: round(float(v), 4) for k, v in test_metrics.items()},
        "all_val_metrics": {
            name: {k: round(float(v), 4) for k, v in res.items() if k not in ("model",)}
            for name, res in results.items()
        },
    }
    save_metadata(meta, models_path / "model_metadata.json")

    logger.info("✓ Training pipeline complete.")
    return {
        "best_model_name": best_name,
        "test_metrics":    test_metrics,
        "feature_cols":    feature_cols,
        "scaler":          scaler,
        "model":           best_model,
    }


if __name__ == "__main__":
    result = run_training_pipeline()
    print("\n=== Training Complete ===")
    print(f"Best model : {result['best_model_name']}")
    print(f"Test MAE   : {result['test_metrics']['mae']:.2f}")
    print(f"Test RMSE  : {result['test_metrics']['rmse']:.2f}")
    print(f"Test R²    : {result['test_metrics']['r2']:.4f}")
    print(f"Test MAPE  : {result['test_metrics']['mape']:.2f}%")
