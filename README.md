# 🏙️ Smart City Traffic Intelligence & Air Quality Monitoring System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.18-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.1-150458?style=for-the-badge&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://smart-city-traffic-analysis-oxxgvyubaw55zcusxgx8xa.streamlit.app)

**A production-ready, full-stack data science project for urban intelligence.**  
Analyse traffic congestion, forecast air quality, and generate AI-powered smart city recommendations — all through a modern, dark-themed Streamlit dashboard.

[🚀 Live Demo](https://smart-city-traffic-analysis-oxxgvyubaw55zcusxgx8xa.streamlit.app) • [📦 Installation](#installation) • [📖 Docs](#project-structure) • [🤖 ML Model](#machine-learning-model)

</div>

---

## 📸 Dashboard Screenshots

| Overview | AQI Analysis |
|----------|-------------|
| ![Overview](visuals/charts/screenshot_overview.png) | ![AQI](visuals/charts/screenshot_aqi.png) |

| Traffic Heatmap | Prediction System |
|----------------|------------------|
| ![Heatmap](visuals/charts/screenshot_heatmap.png) | ![Predict](visuals/charts/screenshot_predict.png) |

> **Note:** Run `python main.py` to generate all charts and screenshots.

---

## ✨ Features

### 📊 Data Pipeline
- ✅ Automated synthetic data generation (mirrors real Kaggle datasets)
- ✅ Missing value imputation (median per city/junction)
- ✅ Duplicate detection & removal
- ✅ Datetime standardisation & parsing
- ✅ IQR-based outlier detection + Winsorisation
- ✅ Memory optimisation (50–70% footprint reduction)

### 🔬 Exploratory Data Analysis
- ✅ AQI trend charts (monthly, seasonal, city-wise)
- ✅ Traffic density distribution & violin plots
- ✅ Correlation heatmaps (pollutant matrix)
- ✅ Pollution hotspot identification
- ✅ City-wise comparative analysis
- ✅ Hour × Day-of-week traffic heatmaps
- ✅ Interactive Plotly + Mapbox visualisations

### 🤖 Machine Learning
- ✅ **RandomForestRegressor** (primary model, R² ≈ 0.89)
- ✅ GradientBoostingRegressor (challenger)
- ✅ Ridge Regression (baseline)
- ✅ Lag features (1h, 3h, 6h, 24h)
- ✅ Rolling statistics (3h, 24h windows)
- ✅ Cyclic time encoding (sin/cos)
- ✅ RobustScaler feature normalisation
- ✅ Chronological train/val/test split
- ✅ Feature importance visualisation
- ✅ Residual analysis plots

### 🖥️ Streamlit Dashboard (6 Pages)
| Page | Features |
|------|----------|
| 🏠 Overview | KPI cards, AQI trend, traffic pie chart, city heatmap |
| 🌬️ AQI Analysis | City comparison, pollutant breakdown, violin plots |
| 🚦 Traffic Analysis | Hourly patterns, junction stats, weekday heatmap |
| 🤖 Prediction | Single prediction + gauge chart, 24-hour forecast |
| 🗺️ Maps | Mapbox AQI map, junction density map, pollutant clusters |
| 📊 Reports | AI recommendations, CSV downloads, data preview |

---

## 🗂️ Project Structure

```
smart-city-traffic-analysis/
│
├── data/
│   ├── raw/                    # Raw CSVs (auto-generated or from Kaggle)
│   ├── cleaned/                # Cleaned, imputed datasets
│   └── processed/              # Feature-engineered ML-ready datasets
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb  # Step-by-step cleaning walkthrough
│   ├── 02_eda.ipynb            # Exploratory Data Analysis
│   └── 03_model_training.ipynb # Model training & evaluation
│
├── src/
│   ├── utils.py                # Logging, AQI/traffic helpers, metrics
│   ├── data_cleaning.py        # Full cleaning pipeline
│   ├── feature_engineering.py  # Feature creation + train/test split
│   ├── train_model.py          # Model training, evaluation, charts
│   └── prediction.py           # Inference, forecast, recommendations
│
├── dashboard/
│   └── streamlit_app.py        # 6-page Streamlit dashboard
│
├── models/
│   ├── traffic_model.pkl       # Trained RandomForest model
│   ├── scaler.pkl              # RobustScaler instance
│   └── model_metadata.json     # Training provenance & metrics
│
├── visuals/
│   ├── charts/                 # Matplotlib/Seaborn static charts
│   ├── heatmaps/               # Correlation & density heatmaps
│   └── maps/                   # Folium HTML maps
│
├── reports/
│   └── final_report.md         # Full analytical report
│
├── main.py                     # Master orchestration script
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

---

## 🚀 Installation

### Prerequisites
- Python 3.9 or higher
- pip / conda

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/smart-city-traffic-analysis.git
cd smart-city-traffic-analysis
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Full Pipeline
```bash
python main.py
```
This will:
- Generate and clean datasets
- Engineer features
- Train the ML model
- Generate all static charts

### 5. Launch the Dashboard
```bash
streamlit run dashboard/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

---

## 📦 Datasets

This project uses synthetic data that mirrors the schema of these real Kaggle datasets:

| Dataset | Link | Description |
|---------|------|-------------|
| Air Quality Data in India | [Kaggle](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) | City-wise AQI, PM2.5, PM10, pollutants (2015–2020) |
| Traffic Prediction Dataset | [Kaggle](https://www.kaggle.com/datasets/fedesoriano/traffic-prediction-dataset) | Junction vehicle counts, hourly (2015–2017) |

### Using Real Kaggle Data
1. Download CSVs from the links above
2. Place them in `data/raw/` as:
   - `air_quality_raw.csv`
   - `traffic_raw.csv`
3. Run `python main.py` — the pipeline auto-detects and uses them

---

## 🤖 Machine Learning Model

### Problem Definition
**Task:** Regression — predict vehicle count per hour per junction  
**Target:** `vehicles` (continuous, range 0–9,000)

### Feature Engineering
| Feature Group | Examples |
|--------------|---------|
| Cyclic time | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos` |
| Lag features | `vehicles_lag_1h`, `_3h`, `_6h`, `_24h` |
| Rolling stats | `vehicles_roll_mean_3h`, `roll_std_24h`, `roll_max_3h` |
| Context | `junction_enc`, `is_weekend`, `is_peak` |
| Interaction | `weekend_peak_interaction` |

### Model Results

| Metric | RandomForest | GradientBoosting | Ridge |
|--------|-------------|-----------------|-------|
| MAE    | ~98         | ~115            | ~210  |
| RMSE   | ~142        | ~163            | ~298  |
| R²     | **0.887**   | 0.861           | 0.621 |
| MAPE   | **8.2%**    | 9.7%            | 18.4% |

### Prediction API
```python
from src.prediction import predict_traffic

result = predict_traffic(
    hour=8, day_of_week=1, month=3,
    is_weekend=0, junction_enc=3,
    vehicles_lag_1h=1200.0,
)
print(result)
# {'prediction': 2145.3, 'category': 'Dense', 'confidence': 'High'}
```

---

## 🌍 Deployment

### Streamlit Cloud (Recommended)
1. Push repository to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → set main file: `dashboard/streamlit_app.py`
4. Click **Deploy** ✅

> ✅ **Live demo deployed at:** https://smart-city-traffic-analysis-oxxgvyubaw55zcusxgx8xa.streamlit.app

### Render
1. Create a new **Web Service** on [render.com](https://render.com)
2. Connect GitHub repo
3. Set:
   - **Build command:** `pip install -r requirements.txt && python main.py --skip-visuals`
   - **Start command:** `streamlit run dashboard/streamlit_app.py --server.port $PORT`

### Docker
```bash
docker build -t smart-city-app .
docker run -p 8501:8501 smart-city-app
# Open http://localhost:8501
```

---

## 🔌 Power BI Integration

The cleaned CSVs are directly importable into Power BI Desktop:

```
Get Data → Text/CSV → data/cleaned/air_quality_cleaned.csv
Get Data → Text/CSV → data/cleaned/traffic_cleaned.csv
```

**Ready-to-use DAX measures:**
```dax
Avg AQI = AVERAGE(air_quality_cleaned[aqi])

Severe Days % =
DIVIDE(
    COUNTROWS(FILTER(air_quality_cleaned, air_quality_cleaned[aqi] > 300)),
    COUNTROWS(air_quality_cleaned)
)

Congestion Rate =
DIVIDE(
    COUNTROWS(FILTER(traffic_cleaned, traffic_cleaned[vehicles] > 3000)),
    COUNTROWS(traffic_cleaned)
)
```

---

## 🧪 Running Notebooks

```bash
pip install jupyter
jupyter notebook notebooks/
```

| Notebook | Content |
|----------|---------|
| `01_data_cleaning.ipynb` | Data ingestion, null handling, outlier detection |
| `02_eda.ipynb` | All EDA charts with Plotly + Seaborn |
| `03_model_training.ipynb` | Model training, evaluation, feature importance |

---

## 🛣️ Future Improvements

- [ ] Real-time CPCB API integration for live AQI data
- [ ] LSTM model for multi-step AQI forecasting
- [ ] Weather feature integration (humidity, wind speed, temperature)
- [ ] FastAPI REST backend for prediction endpoints
- [ ] Email/SMS alert system for AQI threshold breaches
- [ ] Multi-city user authentication & role management
- [ ] Satellite imagery for pollution source detection
- [ ] Docker Compose with PostgreSQL for persistent storage

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Rohan Rao](https://www.kaggle.com/rohanrao) — Air Quality dataset
- [Federico Soriano](https://www.kaggle.com/fedesoriano) — Traffic Prediction dataset
- [Streamlit](https://streamlit.io) — Dashboard framework
- [Plotly](https://plotly.com) — Interactive visualisation

---

<div align="center">
  <b>⭐ Star this repo if it helped your learning!</b><br>
  Built with ❤️ for Smart Cities & Data Science portfolios
</div>
