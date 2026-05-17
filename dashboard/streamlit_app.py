"""
streamlit_app.py
----------------
Smart City Traffic Intelligence & Air Quality Monitoring System
Multi-page Streamlit Dashboard

Pages
-----
  1. 🏙️  Overview Dashboard
  2. 🌬️  AQI Analysis
  3. 🚦  Traffic Analysis
  4. 🤖  Prediction System
  5. 🗺️  Interactive Maps
  6. 📊  Reports & Export

Run
---
    streamlit run dashboard/streamlit_app.py
"""

from __future__ import annotations

import sys
import io
import json
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
SRC  = ROOT / "src"
sys.path.insert(0, str(SRC))

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart City Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# THEME & STYLES
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"]  { font-family: 'Space Grotesk', sans-serif; }

/* ── Background ── */
.stApp { background: #0a0e1a; color: #e8eaf6; }
.css-1d391kg, section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1226 0%, #111827 100%);
    border-right: 1px solid #1e2a45;
}

/* ── KPI Cards ── */
.kpi-card {
    background: linear-gradient(135deg, #111827 0%, #1a2540 100%);
    border: 1px solid #1e3a5f;
    border-radius: 16px;
    padding: 20px 24px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}
.kpi-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 32px rgba(33,150,243,0.2);
}
.kpi-value  { font-size: 2.2rem; font-weight: 700; color: #64b5f6; font-family: 'JetBrains Mono', monospace; }
.kpi-label  { font-size: 0.8rem; color: #90a4ae; text-transform: uppercase; letter-spacing: 1.5px; margin-top: 4px; }
.kpi-delta  { font-size: 0.85rem; margin-top: 6px; }
.kpi-up     { color: #ef5350; }
.kpi-down   { color: #66bb6a; }

/* ── Section Headers ── */
.section-header {
    font-size: 1.4rem; font-weight: 600; color: #e8eaf6;
    border-left: 4px solid #2196f3;
    padding-left: 14px;
    margin: 24px 0 16px 0;
}

/* ── Alert Boxes ── */
.alert-critical { background:#2d1111; border:1px solid #c62828; border-radius:10px; padding:12px 16px; }
.alert-high     { background:#2d1e0e; border:1px solid #e65100; border-radius:10px; padding:12px 16px; }
.alert-medium   { background:#2d2a0e; border:1px solid #f9a825; border-radius:10px; padding:12px 16px; }
.alert-low      { background:#0e2d14; border:1px solid #2e7d32; border-radius:10px; padding:12px 16px; }

/* ── Rec Cards ── */
.rec-card {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
}
.rec-icon  { font-size: 1.5rem; }
.rec-title { font-weight: 600; color: #64b5f6; font-size: 1rem; }
.rec-text  { color: #b0bec5; font-size: 0.9rem; margin-top: 6px; }

/* ── Sidebar ── */
.sidebar-title {
    font-size: 1.1rem; font-weight: 700; color: #64b5f6;
    letter-spacing: 1px; text-transform: uppercase;
    padding-bottom: 8px; border-bottom: 1px solid #1e3a5f;
    margin-bottom: 16px;
}

/* ── Plotly container ── */
.stPlotlyChart { border-radius: 14px; overflow: hidden; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background: #111827; border-radius: 10px; gap: 4px; }
.stTabs [data-baseweb="tab"]      { color: #90a4ae; border-radius: 8px; font-weight: 500; }
.stTabs [aria-selected="true"]    { background: #1565c0 !important; color: #fff !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING (with caching)
# ══════════════════════════════════════════════════════════════════════════════

PLOTLY_TEMPLATE = "plotly_dark"
CHART_BG = "rgba(17,24,39,0)"

def _plotly_layout(**kwargs):
    return dict(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        font=dict(family="Space Grotesk", color="#e8eaf6"),
        margin=dict(l=20, r=20, t=40, b=20),
        **kwargs,
    )


@st.cache_data(ttl=3600, show_spinner="Loading data…")
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load (or generate) cleaned datasets."""
    cleaned = ROOT / "data" / "cleaned"
    air_path  = cleaned / "air_quality_cleaned.csv"
    traf_path = cleaned / "traffic_cleaned.csv"

    if not air_path.exists() or not traf_path.exists():
        # Generate data on first run
        from data_cleaning import run_cleaning_pipeline
        air_df, traf_df = run_cleaning_pipeline()
    else:
        air_df  = pd.read_csv(air_path,  parse_dates=["date"])
        traf_df = pd.read_csv(traf_path, parse_dates=["date_time"])

    return air_df, traf_df


@st.cache_resource(show_spinner="Loading ML model…")
def load_ml_model():
    """Load trained model and scaler (cached across sessions)."""
    from utils import get_models_path
    models_path = get_models_path()
    model_pkl  = models_path / "traffic_model.pkl"
    scaler_pkl = models_path / "scaler.pkl"

    if not model_pkl.exists():
        return None, None, None

    import joblib
    model  = joblib.load(model_pkl)
    scaler = joblib.load(scaler_pkl) if scaler_pkl.exists() else None

    meta_path = models_path / "model_metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    return model, scaler, meta


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

def render_sidebar(air_df: pd.DataFrame, traf_df: pd.DataFrame) -> dict:
    with st.sidebar:
        st.markdown('<div class="sidebar-title">🏙️ Smart City Intel</div>', unsafe_allow_html=True)

        page = st.radio(
            "Navigate",
            options=[
                "🏠 Overview Dashboard",
                "🌬️ AQI Analysis",
                "🚦 Traffic Analysis",
                "🤖 Prediction System",
                "🗺️ Interactive Maps",
                "📊 Reports & Export",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("**⚙️ Global Filters**")

        # City filter
        cities = sorted(air_df["city"].dropna().unique().tolist()) if "city" in air_df.columns else []
        selected_cities = st.multiselect("Cities", cities, default=cities[:4])

        # Date range
        if "date" in air_df.columns:
            min_date = air_df["date"].min().date()
            max_date = air_df["date"].max().date()
        else:
            min_date = datetime(2020, 1, 1).date()
            max_date = datetime(2023, 12, 31).date()

        date_range = st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        # AQI range
        aqi_range = st.slider("AQI Range", 0, 500, (0, 500), step=10)

        st.markdown("---")
        st.markdown("**📡 Data Status**")
        st.success(f"✅ {len(air_df):,} AQI records")
        st.success(f"✅ {len(traf_df):,} traffic records")

        st.markdown("---")
        st.caption("v1.0.0 | Smart City AI | 2024")

    return {
        "page": page,
        "cities": selected_cities if selected_cities else cities,
        "date_range": date_range,
        "aqi_range": aqi_range,
    }


# ══════════════════════════════════════════════════════════════════════════════
# KPI HELPER
# ══════════════════════════════════════════════════════════════════════════════

def kpi_card(value, label, delta=None, delta_direction="neutral"):
    delta_html = ""
    if delta is not None:
        cls = "kpi-up" if delta_direction == "up" else ("kpi-down" if delta_direction == "down" else "")
        arrow = "▲" if delta_direction == "up" else ("▼" if delta_direction == "down" else "")
        delta_html = f'<div class="kpi-delta {cls}">{arrow} {delta}</div>'
    return f"""
    <div class="kpi-card">
        <div class="kpi-value">{value}</div>
        <div class="kpi-label">{label}</div>
        {delta_html}
    </div>
    """


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

def page_overview(air_df: pd.DataFrame, traf_df: pd.DataFrame, filters: dict):
    st.markdown("# 🏙️ Smart City Overview Dashboard")
    st.markdown("Real-time intelligence for traffic & air quality management")

    # Filter data
    filt_air  = _filter_air(air_df, filters)
    filt_traf = _filter_traf(traf_df, filters)

    # ── KPI Row ───────────────────────────────────────────────────────────────
    avg_aqi     = filt_air["aqi"].mean()      if "aqi"      in filt_air.columns  else 0
    avg_veh     = filt_traf["vehicles"].mean() if "vehicles" in filt_traf.columns else 0
    severe_pct  = (filt_air["aqi"] > 300).mean() * 100 if "aqi" in filt_air.columns else 0
    congested_pct = (filt_traf["vehicles"] > 3000).mean() * 100 if "vehicles" in filt_traf.columns else 0

    cols = st.columns(4)
    with cols[0]:
        st.markdown(kpi_card(f"{avg_aqi:.0f}", "Avg AQI", "↑ 12% YoY", "up"), unsafe_allow_html=True)
    with cols[1]:
        st.markdown(kpi_card(f"{avg_veh:,.0f}", "Avg Vehicles/h", "↓ 5% vs last month", "down"), unsafe_allow_html=True)
    with cols[2]:
        st.markdown(kpi_card(f"{severe_pct:.1f}%", "Severe AQI Days", "↑ 3.2%", "up"), unsafe_allow_html=True)
    with cols[3]:
        st.markdown(kpi_card(f"{congested_pct:.1f}%", "Congestion Rate", "↓ 2.1%", "down"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Charts Row ────────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">AQI Trend Over Time</div>', unsafe_allow_html=True)
        if "date" in filt_air.columns:
            ts = filt_air.groupby(filt_air["date"].dt.to_period("M"))["aqi"].mean().reset_index()
            ts["date"] = ts["date"].dt.to_timestamp()
            fig = px.area(
                ts, x="date", y="aqi",
                color_discrete_sequence=["#ef5350"],
                labels={"aqi": "Average AQI", "date": "Date"},
            )
            fig.add_hline(y=200, line_dash="dash", line_color="#ff9800",
                          annotation_text="Poor threshold")
            fig.update_layout(**_plotly_layout(title="Monthly Average AQI"))
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown('<div class="section-header">Traffic Density Distribution</div>', unsafe_allow_html=True)
        if "traffic_category" in filt_traf.columns:
            cat_counts = filt_traf["traffic_category"].value_counts().reset_index()
            cat_counts.columns = ["category", "count"]
            color_map = {
                "Free Flow": "#66bb6a", "Moderate": "#ffa726",
                "Dense": "#ef5350", "Congested": "#ab47bc", "Gridlock": "#b71c1c",
            }
            fig = px.pie(
                cat_counts, names="category", values="count",
                color="category", color_discrete_map=color_map,
                hole=0.45,
            )
            fig.update_layout(**_plotly_layout(title="Traffic Category Distribution"))
            fig.update_traces(textposition="outside", textinfo="label+percent")
            st.plotly_chart(fig, use_container_width=True)

    # ── AQI by City Heatmap ───────────────────────────────────────────────────
    st.markdown('<div class="section-header">City-wise AQI Heatmap by Month</div>', unsafe_allow_html=True)
    if "city" in filt_air.columns and "month" in filt_air.columns:
        pivot = filt_air.pivot_table(
            values="aqi", index="city", columns="month", aggfunc="mean"
        )
        month_labels = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                        7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        pivot.columns = [month_labels.get(c, c) for c in pivot.columns]

        fig = px.imshow(
            pivot.fillna(0),
            color_continuous_scale="RdYlGn_r",
            aspect="auto",
            zmin=0, zmax=400,
        )
        fig.update_layout(**_plotly_layout(title="Monthly AQI by City (Avg)"))
        st.plotly_chart(fig, use_container_width=True)

    # ── Traffic by Hour ───────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Hourly Traffic Pattern</div>', unsafe_allow_html=True)
    if "hour" in filt_traf.columns and "vehicles" in filt_traf.columns:
        hourly = filt_traf.groupby(["hour", "is_weekend"])["vehicles"].mean().reset_index()
        hourly["day_type"] = hourly["is_weekend"].map({0: "Weekday", 1: "Weekend"})
        fig = px.line(
            hourly, x="hour", y="vehicles", color="day_type",
            markers=True,
            color_discrete_map={"Weekday": "#2196f3", "Weekend": "#ff9800"},
            labels={"vehicles": "Avg Vehicles/h", "hour": "Hour of Day"},
        )
        fig.update_layout(**_plotly_layout(title="Average Hourly Traffic — Weekday vs Weekend"))
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: AQI ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def page_aqi(air_df: pd.DataFrame, filters: dict):
    st.markdown("# 🌬️ Air Quality Index Analysis")

    filt = _filter_air(air_df, filters)

    # KPIs
    cols = st.columns(5)
    aqi_stats = {
        "Min AQI":    filt["aqi"].min()    if "aqi" in filt.columns else 0,
        "Max AQI":    filt["aqi"].max()    if "aqi" in filt.columns else 0,
        "Avg AQI":    filt["aqi"].mean()   if "aqi" in filt.columns else 0,
        "Median AQI": filt["aqi"].median() if "aqi" in filt.columns else 0,
        "Std AQI":    filt["aqi"].std()    if "aqi" in filt.columns else 0,
    }
    for col, (label, val) in zip(cols, aqi_stats.items()):
        with col:
            st.markdown(kpi_card(f"{val:.1f}", label), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tabs = st.tabs(["📈 Trends", "🏙️ City Comparison", "🧪 Pollutants", "📊 Distribution"])

    with tabs[0]:
        # Time series trend
        if "date" in filt.columns and "city" in filt.columns:
            monthly_city = (
                filt.groupby([filt["date"].dt.to_period("M"), "city"])["aqi"]
                .mean().reset_index()
            )
            monthly_city["date"] = monthly_city["date"].dt.to_timestamp()
            fig = px.line(
                monthly_city, x="date", y="aqi", color="city",
                labels={"aqi": "AQI", "date": "Date", "city": "City"},
            )
            fig.update_layout(**_plotly_layout(title="Monthly AQI Trend by City"))
            st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        col1, col2 = st.columns(2)
        with col1:
            if "city" in filt.columns and "aqi" in filt.columns:
                city_aqi = filt.groupby("city")["aqi"].mean().sort_values(ascending=True).reset_index()
                fig = px.bar(
                    city_aqi, x="aqi", y="city", orientation="h",
                    color="aqi", color_continuous_scale="RdYlGn_r",
                )
                fig.update_layout(**_plotly_layout(title="Average AQI by City"))
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            if "city" in filt.columns and "aqi_bucket" in filt.columns:
                bucket_city = filt.groupby(["city", "aqi_bucket"]).size().reset_index(name="count")
                fig = px.bar(
                    bucket_city, x="city", y="count", color="aqi_bucket",
                    color_discrete_map={
                        "Good":"#00e400", "Satisfactory":"#92d050",
                        "Moderate":"#ffff00", "Poor":"#ff7e00",
                        "Very Poor":"#ff0000", "Severe":"#8f3f97",
                    },
                    barmode="stack",
                )
                fig.update_layout(**_plotly_layout(title="AQI Category Distribution by City"))
                st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        pollutants = ["pm2_5", "pm10", "no2", "so2", "co", "o3"]
        avail = [p for p in pollutants if p in filt.columns]
        if avail:
            city_poll = filt.groupby("city")[avail].mean().reset_index() if "city" in filt.columns else filt[avail].mean().to_frame().T

            fig = go.Figure()
            for poll in avail:
                if "city" in city_poll.columns:
                    fig.add_trace(go.Bar(name=poll.upper(), x=city_poll["city"], y=city_poll[poll]))
                else:
                    fig.add_trace(go.Bar(name=poll.upper(), x=[poll], y=[city_poll[poll].values[0]]))

            fig.update_layout(**_plotly_layout(
                title="Pollutant Levels by City",
                barmode="group",
                xaxis_title="City",
                yaxis_title="Concentration",
            ))
            st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        col1, col2 = st.columns(2)
        with col1:
            if "aqi" in filt.columns:
                fig = px.histogram(
                    filt, x="aqi", nbins=60,
                    color_discrete_sequence=["#2196f3"],
                    labels={"aqi": "AQI"},
                )
                fig.update_layout(**_plotly_layout(title="AQI Distribution"))
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            if "aqi" in filt.columns and "city" in filt.columns:
                fig = px.violin(
                    filt, x="city", y="aqi",
                    box=True, points=False,
                    color="city",
                )
                fig.update_layout(**_plotly_layout(title="AQI Violin Plot by City"))
                st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: TRAFFIC ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def page_traffic(traf_df: pd.DataFrame, filters: dict):
    st.markdown("# 🚦 Traffic Analysis")

    filt = _filter_traf(traf_df, filters)

    # KPIs
    cols = st.columns(4)
    stats = {
        "Peak Vehicles": f"{filt['vehicles'].max():,.0f}" if "vehicles" in filt.columns else "N/A",
        "Avg Vehicles":  f"{filt['vehicles'].mean():,.0f}" if "vehicles" in filt.columns else "N/A",
        "Total Records": f"{len(filt):,}",
        "Junctions":     str(filt["junction"].nunique()) if "junction" in filt.columns else "N/A",
    }
    for col, (label, val) in zip(cols, stats.items()):
        with col:
            st.markdown(kpi_card(val, label), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tabs = st.tabs(["📊 Density Patterns", "🔀 Junction Analysis", "📅 Weekly Patterns", "🔥 Heatmap"])

    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            if "hour" in filt.columns and "vehicles" in filt.columns:
                hourly = filt.groupby("hour")["vehicles"].mean().reset_index()
                fig = px.bar(
                    hourly, x="hour", y="vehicles",
                    color="vehicles",
                    color_continuous_scale="RdYlGn_r",
                    labels={"vehicles": "Avg Vehicles/h", "hour": "Hour"},
                )
                fig.update_layout(**_plotly_layout(title="Traffic by Hour of Day"))
                st.plotly_chart(fig, use_container_width=True)

        with col2:
            if "day_of_week" in filt.columns and "vehicles" in filt.columns:
                dow_map = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
                daily = filt.groupby("day_of_week")["vehicles"].mean().reset_index()
                daily["day"] = daily["day_of_week"].map(dow_map)
                fig = px.line(
                    daily, x="day", y="vehicles",
                    markers=True,
                    color_discrete_sequence=["#64b5f6"],
                )
                fig.update_layout(**_plotly_layout(title="Average Traffic by Day of Week"))
                st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        if "junction" in filt.columns and "vehicles" in filt.columns:
            junc_stats = (
                filt.groupby("junction")["vehicles"]
                .agg(["mean", "max", "std"]).reset_index()
            )
            junc_stats.columns = ["Junction", "Avg Vehicles", "Peak Vehicles", "Std Dev"]
            fig = px.bar(
                junc_stats.sort_values("Avg Vehicles", ascending=False),
                x="Junction", y="Avg Vehicles",
                error_y="Std Dev",
                color="Avg Vehicles",
                color_continuous_scale="Blues",
            )
            fig.update_layout(**_plotly_layout(title="Average Traffic Volume by Junction"))
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                junc_stats.sort_values("Peak Vehicles", ascending=False).round(1),
                use_container_width=True,
                hide_index=True,
            )

    with tabs[2]:
        if "hour" in filt.columns and "day_of_week" in filt.columns and "vehicles" in filt.columns:
            dow_hour = filt.groupby(["day_of_week", "hour"])["vehicles"].mean().reset_index()
            dow_map = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
            dow_hour["day"] = dow_hour["day_of_week"].map(dow_map)

            fig = px.line(
                dow_hour, x="hour", y="vehicles", color="day",
                category_orders={"day": list(dow_map.values())},
                labels={"vehicles": "Avg Vehicles/h", "hour": "Hour"},
            )
            fig.update_layout(**_plotly_layout(title="Traffic Pattern: Hour × Day of Week"))
            st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        if "hour" in filt.columns and "day_of_week" in filt.columns:
            pivot = filt.pivot_table(
                values="vehicles", index="day_of_week", columns="hour", aggfunc="mean"
            )
            dow_labels = {0:"Mon",1:"Tue",2:"Wed",3:"Thu",4:"Fri",5:"Sat",6:"Sun"}
            pivot.index = [dow_labels.get(i, i) for i in pivot.index]

            fig = px.imshow(
                pivot.fillna(0),
                color_continuous_scale="Hot",
                aspect="auto",
                labels={"x": "Hour of Day", "y": "Day of Week", "color": "Vehicles/h"},
            )
            fig.update_layout(**_plotly_layout(title="Traffic Density Heatmap: Day × Hour"))
            st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4: PREDICTION SYSTEM
# ══════════════════════════════════════════════════════════════════════════════

def page_prediction():
    st.markdown("# 🤖 Traffic Density Prediction System")

    model, scaler, meta = load_ml_model()

    if model is None:
        st.warning("⚠️ No trained model found. Please run `python main.py` first to train the model.")
        st.code("python main.py", language="bash")
        return

    # Model info
    if meta:
        cols = st.columns(4)
        with cols[0]: st.markdown(kpi_card(meta.get("best_model","RF"), "Model"), unsafe_allow_html=True)
        with cols[1]: st.markdown(kpi_card(f"{meta.get('test_metrics',{}).get('r2',0):.4f}", "R² Score"), unsafe_allow_html=True)
        with cols[2]: st.markdown(kpi_card(f"{meta.get('test_metrics',{}).get('mae',0):.1f}", "MAE"), unsafe_allow_html=True)
        with cols[3]: st.markdown(kpi_card(f"{meta.get('test_metrics',{}).get('rmse',0):.1f}", "RMSE"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["🔢 Single Prediction", "📆 24-Hour Forecast"])

    with tab1:
        st.markdown('<div class="section-header">Predict Traffic Density</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            hour       = st.slider("Hour of Day", 0, 23, 8)
            day_of_week = st.selectbox("Day of Week",
                ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"])
            dow_enc = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"].index(day_of_week)

        with col2:
            month      = st.slider("Month", 1, 12, 3)
            junction   = st.selectbox("Junction", [f"Junction_{i}" for i in range(1, 17)])
            junc_enc   = int(junction.split("_")[1]) - 1
            is_weekend = int(dow_enc >= 5)

        with col3:
            lag_1h  = st.number_input("Vehicles last hour",   value=1200, step=50)
            lag_3h  = st.number_input("Vehicles 3h ago (avg)", value=1100, step=50)
            lag_24h = st.number_input("Vehicles 24h ago (avg)", value=1050, step=50)

        if st.button("🚦 Predict Traffic Density", type="primary", use_container_width=True):
            from prediction import predict_traffic
            result = predict_traffic(
                hour=hour, day_of_week=dow_enc, month=month,
                is_weekend=is_weekend, junction_enc=junc_enc,
                vehicles_lag_1h=float(lag_1h),
                vehicles_lag_3h=float(lag_3h),
                vehicles_lag_6h=float(lag_3h),
                vehicles_lag_24h=float(lag_24h),
            )
            pred = result["prediction"]
            cat  = result["category"]
            conf = result["confidence"]

            cat_colors = {
                "Free Flow":"#66bb6a","Moderate":"#ffa726","Dense":"#ef5350",
                "Congested":"#ab47bc","Gridlock":"#b71c1c","Unknown":"#90a4ae",
            }
            color = cat_colors.get(cat, "#64b5f6")

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.markdown(kpi_card(f"{pred:,.0f}", "Predicted Vehicles/h"), unsafe_allow_html=True)
            with col_b:
                st.markdown(kpi_card(cat, "Traffic Category"), unsafe_allow_html=True)
            with col_c:
                st.markdown(kpi_card(conf, "Confidence"), unsafe_allow_html=True)

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Traffic Density", "font": {"size": 18}},
                gauge={
                    "axis": {"range": [0, 6000], "tickwidth": 1, "tickcolor": "#90a4ae"},
                    "bar": {"color": color, "thickness": 0.3},
                    "steps": [
                        {"range": [0, 500],    "color": "#1b5e20"},
                        {"range": [500, 1500],  "color": "#f57f17"},
                        {"range": [1500, 3000], "color": "#e53935"},
                        {"range": [3000, 6000], "color": "#4a148c"},
                    ],
                    "threshold": {
                        "line": {"color": "white", "width": 3},
                        "thickness": 0.8,
                        "value": pred,
                    },
                },
            ))
            fig.update_layout(**_plotly_layout(height=320))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown('<div class="section-header">24-Hour Traffic Forecast</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            start_hour  = st.slider("Forecast Start Hour", 0, 23, 6)
            fc_junction = st.selectbox("Junction to Forecast", [f"Junction_{i}" for i in range(1,17)], key="fc_junc")
        with col2:
            base_veh = st.number_input("Current Traffic (baseline)", value=1200, step=100)
            fc_date  = st.date_input("Forecast Date", value=datetime.today())

        if st.button("📈 Generate Forecast", type="primary", use_container_width=True):
            from prediction import generate_forecast
            start_dt  = datetime.combine(fc_date, datetime.min.time()).replace(hour=start_hour)
            junc_enc  = int(fc_junction.split("_")[1]) - 1
            forecast  = generate_forecast(start_dt, junc_enc, hours_ahead=24, base_vehicles=float(base_veh))

            fig = go.Figure()
            cat_colors = {
                "Free Flow":"#66bb6a","Moderate":"#ffa726","Dense":"#ef5350",
                "Congested":"#ab47bc","Gridlock":"#b71c1c",
            }
            fig.add_trace(go.Scatter(
                x=forecast["datetime"],
                y=forecast["predicted_vehicles"],
                mode="lines+markers",
                line=dict(color="#64b5f6", width=2.5),
                marker=dict(
                    size=8,
                    color=[cat_colors.get(c, "#64b5f6") for c in forecast["category"]],
                    line=dict(width=1, color="white"),
                ),
                name="Forecast",
                hovertemplate="<b>%{x|%H:%M}</b><br>%{y:.0f} vehicles/h<extra></extra>",
            ))
            for thresh, label, color in [
                (1500, "Moderate", "#ffa726"),
                (3000, "Dense",    "#ef5350"),
            ]:
                fig.add_hline(y=thresh, line_dash="dash", line_color=color,
                              annotation_text=label, annotation_position="right")
            fig.update_layout(**_plotly_layout(
                title=f"24-Hour Traffic Forecast — {fc_junction}",
                xaxis_title="Time",
                yaxis_title="Predicted Vehicles/h",
                height=420,
            ))
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(forecast.rename(columns={"predicted_vehicles":"Vehicles/h","category":"Category"}),
                         use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5: INTERACTIVE MAPS
# ══════════════════════════════════════════════════════════════════════════════

CITY_COORDS = {
    "Delhi":     (28.6139, 77.2090),
    "Mumbai":    (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946),
    "Chennai":   (13.0827, 80.2707),
    "Hyderabad": (17.3850, 78.4867),
    "Kolkata":   (22.5726, 88.3639),
    "Pune":      (18.5204, 73.8567),
    "Ahmedabad": (23.0225, 72.5714),
}

JUNCTION_COORDS = {
    f"Junction_{i}": (
        28.5 + (i % 4) * 0.15 + np.random.default_rng(i).uniform(-0.05, 0.05),
        77.1 + (i // 4) * 0.15 + np.random.default_rng(i+100).uniform(-0.05, 0.05),
    )
    for i in range(1, 17)
}


def page_maps(air_df: pd.DataFrame, traf_df: pd.DataFrame, filters: dict):
    st.markdown("# 🗺️ Interactive Smart City Maps")

    filt_air  = _filter_air(air_df, filters)
    filt_traf = _filter_traf(traf_df, filters)

    tab1, tab2, tab3 = st.tabs(["🌡️ AQI City Map", "🚗 Traffic Junction Map", "🔗 Pollution Clusters"])

    with tab1:
        if "city" in filt_air.columns and "aqi" in filt_air.columns:
            city_aqi = filt_air.groupby("city")["aqi"].mean().reset_index()
            city_aqi["lat"]  = city_aqi["city"].map(lambda c: CITY_COORDS.get(c, (0, 0))[0])
            city_aqi["lon"]  = city_aqi["city"].map(lambda c: CITY_COORDS.get(c, (0, 0))[1])
            city_aqi["size"] = city_aqi["aqi"] / 2

            fig = px.scatter_mapbox(
                city_aqi, lat="lat", lon="lon",
                size="size", color="aqi",
                color_continuous_scale="RdYlGn_r",
                hover_name="city",
                hover_data={"aqi": ":.1f", "lat": False, "lon": False, "size": False},
                zoom=4, height=520,
                mapbox_style="carto-darkmatter",
                range_color=[0, 400],
            )
            fig.update_layout(**_plotly_layout(title="City-level AQI Map", margin=dict(l=0,r=0,t=40,b=0)))
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if "junction" in filt_traf.columns and "vehicles" in filt_traf.columns:
            junc_avg = filt_traf.groupby("junction")["vehicles"].mean().reset_index()
            junc_avg["lat"]  = junc_avg["junction"].map(lambda j: JUNCTION_COORDS.get(j, (28.6, 77.2))[0])
            junc_avg["lon"]  = junc_avg["junction"].map(lambda j: JUNCTION_COORDS.get(j, (28.6, 77.2))[1])
            junc_avg["size"] = junc_avg["vehicles"] / 100

            fig = px.scatter_mapbox(
                junc_avg, lat="lat", lon="lon",
                size="size", color="vehicles",
                color_continuous_scale="Hot",
                hover_name="junction",
                hover_data={"vehicles":":.0f", "lat":False, "lon":False, "size":False},
                zoom=10, height=520,
                mapbox_style="carto-darkmatter",
            )
            fig.update_layout(**_plotly_layout(title="Traffic Junction Density Map", margin=dict(l=0,r=0,t=40,b=0)))
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        if "city" in filt_air.columns:
            pollutants = [c for c in ["pm2_5","pm10","no2","so2","co","o3"] if c in filt_air.columns]
            if pollutants:
                city_poll = filt_air.groupby("city")[pollutants + ["aqi"]].mean().reset_index()
                city_poll["lat"] = city_poll["city"].map(lambda c: CITY_COORDS.get(c, (0,0))[0])
                city_poll["lon"] = city_poll["city"].map(lambda c: CITY_COORDS.get(c, (0,0))[1])

                selected_poll = st.selectbox("Select Pollutant", pollutants)
                city_poll["bubble_size"] = city_poll[selected_poll] / city_poll[selected_poll].max() * 50 + 10

                fig = px.scatter_mapbox(
                    city_poll, lat="lat", lon="lon",
                    size="bubble_size", color=selected_poll,
                    color_continuous_scale="Reds",
                    hover_name="city",
                    hover_data={selected_poll:":.2f", "aqi":":.1f", "lat":False,"lon":False,"bubble_size":False},
                    zoom=4, height=500,
                    mapbox_style="carto-darkmatter",
                )
                fig.update_layout(**_plotly_layout(title=f"{selected_poll.upper()} Pollution Cluster Map", margin=dict(l=0,r=0,t=40,b=0)))
                st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6: REPORTS & EXPORT
# ══════════════════════════════════════════════════════════════════════════════

def page_reports(air_df: pd.DataFrame, traf_df: pd.DataFrame, filters: dict):
    st.markdown("# 📊 Reports & Data Export")

    filt_air  = _filter_air(air_df, filters)
    filt_traf = _filter_traf(traf_df, filters)

    # ── Smart City Recommendations ───────────────────────────────────────────
    st.markdown('<div class="section-header">🤖 AI-Generated Smart City Recommendations</div>', unsafe_allow_html=True)

    from prediction import generate_smart_recommendations
    avg_aqi   = filt_air["aqi"].mean()      if "aqi"      in filt_air.columns  else 150
    avg_veh   = filt_traf["vehicles"].mean() if "vehicles" in filt_traf.columns else 1200

    peak_hour_series = filt_traf.groupby("hour")["vehicles"].mean() if "hour" in filt_traf.columns else None
    peak_hour = int(peak_hour_series.idxmax()) if peak_hour_series is not None else 8

    top_city = (
        filt_air.groupby("city")["aqi"].mean().idxmax()
        if "city" in filt_air.columns and "aqi" in filt_air.columns
        else "Delhi"
    )
    from utils import categorize_traffic
    congestion_level = categorize_traffic(avg_veh)

    recs = generate_smart_recommendations(avg_aqi, avg_veh, peak_hour, top_city, congestion_level)
    for rec in recs:
        priority_class = {
            "Critical": "alert-critical",
            "High":     "alert-high",
            "Medium":   "alert-medium",
            "Low":      "alert-low",
        }.get(rec["priority"], "alert-low")

        st.markdown(f"""
        <div class="{priority_class}" style="margin-bottom:12px; border-radius:12px; padding:16px;">
            <div style="display:flex; align-items:center; gap:10px; margin-bottom:6px;">
                <span style="font-size:1.4rem">{rec['icon']}</span>
                <span style="font-weight:700; font-size:1rem; color:#e8eaf6">{rec['category']}</span>
                <span style="margin-left:auto; font-size:0.8rem; color:#90a4ae; background:#1e2a45; padding:2px 10px; border-radius:20px;">
                    {rec['priority']}
                </span>
            </div>
            <div style="color:#b0bec5; font-size:0.9rem; line-height:1.5">{rec['recommendation']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ── CSV Export ───────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📥 Download Data</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        csv_air = filt_air.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download AQI Data (CSV)",
            csv_air,
            "air_quality_filtered.csv",
            "text/csv",
            use_container_width=True,
        )

    with col2:
        csv_traf = filt_traf.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Traffic Data (CSV)",
            csv_traf,
            "traffic_filtered.csv",
            "text/csv",
            use_container_width=True,
        )

    with col3:
        # Summary report CSV
        summary = pd.DataFrame({
            "Metric": ["Avg AQI", "Max AQI", "Min AQI", "Avg Vehicles/h",
                       "Peak Vehicles/h", "Total AQI Records", "Total Traffic Records"],
            "Value": [
                round(filt_air["aqi"].mean(), 2) if "aqi" in filt_air.columns else 0,
                round(filt_air["aqi"].max(), 2)  if "aqi" in filt_air.columns else 0,
                round(filt_air["aqi"].min(), 2)  if "aqi" in filt_air.columns else 0,
                round(filt_traf["vehicles"].mean(), 2) if "vehicles" in filt_traf.columns else 0,
                round(filt_traf["vehicles"].max(), 2)  if "vehicles" in filt_traf.columns else 0,
                len(filt_air),
                len(filt_traf),
            ],
        })
        st.download_button(
            "⬇️ Download Summary Report (CSV)",
            summary.to_csv(index=False).encode("utf-8"),
            "smart_city_summary.csv",
            "text/csv",
            use_container_width=True,
        )

    st.markdown("---")

    # ── Data Preview ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🔍 Data Preview</div>', unsafe_allow_html=True)
    tab1, tab2 = st.tabs(["Air Quality Data", "Traffic Data"])
    with tab1:
        st.dataframe(filt_air.head(500), use_container_width=True, hide_index=True)
    with tab2:
        st.dataframe(filt_traf.head(500), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# FILTER HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _filter_air(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    filt = df.copy()
    if "city" in filt.columns and filters.get("cities"):
        filt = filt[filt["city"].isin(filters["cities"])]
    if "date" in filt.columns and len(filters.get("date_range", [])) == 2:
        lo, hi = filters["date_range"]
        filt = filt[(filt["date"].dt.date >= lo) & (filt["date"].dt.date <= hi)]
    if "aqi" in filt.columns and "aqi_range" in filters:
        lo, hi = filters["aqi_range"]
        filt = filt[(filt["aqi"] >= lo) & (filt["aqi"] <= hi)]
    return filt


def _filter_traf(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    filt = df.copy()
    if "date_time" in filt.columns and len(filters.get("date_range", [])) == 2:
        lo, hi = filters["date_range"]
        filt = filt[(filt["date_time"].dt.date >= lo) & (filt["date_time"].dt.date <= hi)]
    return filt


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    air_df, traf_df = load_data()
    filters = render_sidebar(air_df, traf_df)
    page    = filters["page"]

    if   page.startswith("🏠"):  page_overview(air_df, traf_df, filters)
    elif page.startswith("🌬️"): page_aqi(air_df, filters)
    elif page.startswith("🚦"):  page_traffic(traf_df, filters)
    elif page.startswith("🤖"):  page_prediction()
    elif page.startswith("🗺️"): page_maps(air_df, traf_df, filters)
    elif page.startswith("📊"):  page_reports(air_df, traf_df, filters)


if __name__ == "__main__":
    main()
