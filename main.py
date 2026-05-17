"""
main.py
-------
Master orchestration script for the
Smart City Traffic Intelligence & Air Quality Monitoring System.

Running this file will:
  1. Clean and prepare data
  2. Engineer features
  3. Train the ML model
  4. Generate all static visualisations
  5. Print a project summary

Usage
-----
    python main.py [--skip-train] [--skip-visuals]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure src/ is on the path when running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def banner():
    print("""
╔══════════════════════════════════════════════════════════════════╗
║  Smart City Traffic Intelligence & Air Quality Monitoring System ║
║  ── Full Pipeline Orchestrator ──                                 ║
╚══════════════════════════════════════════════════════════════════╝
""")


def step(n: int, title: str):
    print(f"\n{'─'*60}")
    print(f"  STEP {n}: {title}")
    print(f"{'─'*60}")


def run_pipeline(skip_train: bool = False, skip_visuals: bool = False):
    banner()
    t_start = time.time()

    # ── Step 1: Data Cleaning ─────────────────────────────────────────────────
    step(1, "Data Ingestion & Cleaning")
    from data_cleaning import run_cleaning_pipeline
    air_df, traf_df = run_cleaning_pipeline()
    print(f"  ✓ Air quality rows : {len(air_df):,}")
    print(f"  ✓ Traffic rows     : {len(traf_df):,}")

    # ── Step 2: Feature Engineering ───────────────────────────────────────────
    step(2, "Feature Engineering")
    from feature_engineering import run_feature_engineering
    traf_fe, air_fe, ml_data = run_feature_engineering()
    print(f"  ✓ Traffic features shape : {traf_fe.shape}")
    print(f"  ✓ AQI features shape     : {air_fe.shape}")
    print(f"  ✓ X_train shape          : {ml_data['X_train'].shape}")

    # ── Step 3: Model Training ────────────────────────────────────────────────
    if not skip_train:
        step(3, "Model Training & Evaluation")
        from train_model import run_training_pipeline
        training_result = run_training_pipeline()
        m = training_result["test_metrics"]
        print(f"  ✓ Best model : {training_result['best_model_name']}")
        print(f"  ✓ Test MAE   : {m['mae']:.2f}")
        print(f"  ✓ Test RMSE  : {m['rmse']:.2f}")
        print(f"  ✓ Test R²    : {m['r2']:.4f}")
        print(f"  ✓ Test MAPE  : {m['mape']:.2f}%")
    else:
        print("\n  [Skipped] Model training")

    # ── Step 4: Static Visualisations ─────────────────────────────────────────
    if not skip_visuals:
        step(4, "Generating Static Visualisations")
        _generate_visualisations(air_df, traf_df)
    else:
        print("\n  [Skipped] Visualisation generation")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║  Pipeline Complete  ✓                                            ║
║  Total time : {elapsed:>6.1f}s                                         ║
║                                                                  ║
║  Next step → launch the Streamlit dashboard:                     ║
║    streamlit run dashboard/streamlit_app.py                      ║
╚══════════════════════════════════════════════════════════════════╝
""")


def _generate_visualisations(air_df, traf_df):
    """Generate and save a set of key static charts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from utils import get_visuals_path

    charts  = get_visuals_path("charts")
    heatmaps = get_visuals_path("heatmaps")

    sns.set_theme(style="whitegrid", palette="muted")

    # 1. AQI Distribution by City
    if "city" in air_df.columns and "aqi" in air_df.columns:
        fig, ax = plt.subplots(figsize=(12, 5))
        order = (
            air_df.groupby("city")["aqi"].median()
            .sort_values(ascending=False).index
        )
        sns.boxplot(data=air_df, x="city", y="aqi", order=order,
                    palette="RdYlGn_r", ax=ax)
        ax.set_title("AQI Distribution by City", fontsize=14, fontweight="bold")
        ax.set_xlabel("City")
        ax.set_ylabel("AQI")
        plt.xticks(rotation=30)
        plt.tight_layout()
        fig.savefig(charts / "aqi_by_city.png", dpi=150)
        plt.close(fig)
        print("  ✓ aqi_by_city.png")

    # 2. Monthly AQI trend
    if "month" in air_df.columns and "aqi" in air_df.columns:
        monthly = air_df.groupby("month")["aqi"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(monthly["month"], monthly["aqi"], marker="o",
                color="#e74c3c", lw=2.5)
        ax.fill_between(monthly["month"], monthly["aqi"],
                        alpha=0.15, color="#e74c3c")
        ax.set_title("Average Monthly AQI Trend", fontsize=13, fontweight="bold")
        ax.set_xlabel("Month")
        ax.set_ylabel("Average AQI")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(
            ["Jan","Feb","Mar","Apr","May","Jun",
             "Jul","Aug","Sep","Oct","Nov","Dec"]
        )
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        fig.savefig(charts / "monthly_aqi_trend.png", dpi=150)
        plt.close(fig)
        print("  ✓ monthly_aqi_trend.png")

    # 3. Traffic density by hour
    if "hour" in traf_df.columns and "vehicles" in traf_df.columns:
        hourly = traf_df.groupby("hour")["vehicles"].mean().reset_index()
        fig, ax = plt.subplots(figsize=(11, 4))
        colors = ["#e74c3c" if (8 <= h <= 10 or 17 <= h <= 20) else "#3498db"
                  for h in hourly["hour"]]
        ax.bar(hourly["hour"], hourly["vehicles"], color=colors, alpha=0.85)
        ax.set_title("Average Traffic Density by Hour", fontsize=13, fontweight="bold")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Avg Vehicles / Hour")
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        fig.savefig(charts / "traffic_by_hour.png", dpi=150)
        plt.close(fig)
        print("  ✓ traffic_by_hour.png")

    # 4. Correlation heatmap — air quality
    pollutants = ["pm2_5", "pm10", "no2", "so2", "co", "o3", "aqi"]
    avail = [c for c in pollutants if c in air_df.columns]
    if len(avail) >= 4:
        corr = air_df[avail].corr()
        fig, ax = plt.subplots(figsize=(9, 7))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, ax=ax,
            linewidths=0.5, square=True,
        )
        ax.set_title("Pollutant Correlation Heatmap", fontsize=13, fontweight="bold")
        plt.tight_layout()
        fig.savefig(heatmaps / "pollutant_correlation.png", dpi=150)
        plt.close(fig)
        print("  ✓ pollutant_correlation.png")

    # 5. Traffic weekday vs weekend
    if "is_weekend" in traf_df.columns and "vehicles" in traf_df.columns:
        fig, ax = plt.subplots(figsize=(7, 4))
        traf_df.groupby("is_weekend")["vehicles"].mean().plot(
            kind="bar", color=["#3498db", "#e67e22"], ax=ax, alpha=0.85
        )
        ax.set_xticklabels(["Weekday", "Weekend"], rotation=0)
        ax.set_title("Average Traffic: Weekday vs Weekend", fontsize=12, fontweight="bold")
        ax.set_ylabel("Avg Vehicles / Hour")
        ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        fig.savefig(charts / "weekday_vs_weekend.png", dpi=150)
        plt.close(fig)
        print("  ✓ weekday_vs_weekend.png")

    print(f"  ✓ All charts saved to visuals/")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Smart City Traffic & AQI — Full Pipeline"
    )
    parser.add_argument("--skip-train",   action="store_true",
                        help="Skip model training step")
    parser.add_argument("--skip-visuals", action="store_true",
                        help="Skip static visualisation generation")
    args = parser.parse_args()

    run_pipeline(
        skip_train=args.skip_train,
        skip_visuals=args.skip_visuals,
    )
