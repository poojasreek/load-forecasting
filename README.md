# Electrical Load Forecasting System Documentation

## 📌 Overview
This project provides an end-to-end solution for forecasting electrical energy consumption using machine learning. It features an interactive Streamlit dashboard that allows users to visualize historical trends, train models, and predict future energy demand.

## 📊 Dataset: PJM East (PJME)
The system uses the PJME hourly energy consumption dataset.
- **Source:** PJM Interconnection LLC (Region: East)
- **Features:** Timestamps and Energy Load in Megawatts (MW).
- **Timeframe:** ~10 years of hourly data.

## 🧠 Machine Learning Architecture
We implement two models for comparison:
1. **Random Forest Regressor (Primary):** An ensemble learning method designed to capture complex non-linear relationships in the data.
2. **Linear Regression (Baseline):** A simple linear approach to establish a performance floor.

### Feature Engineering
The raw timestamp is decomposed into 8 features to capture seasonal and cyclical patterns:
- **Hour of Day:** Captures daily consumption cycles (peaks in evening).
- **Day of Week:** Captures weekday vs. weekend patterns.
- **Month/Quarter:** Captures seasonal variations (heating/cooling seasons).
- **Day of Year/Week of Year:** Captures annual trends.

## 🖥️ Dashboard Features
- **Real-time Metrics:** Displays latest, average, and maximum historical load.
- **Interactive Visuals:** Uses Plotly for deep-dive analysis of energy trends.
- **Model Workbench:** Sidebar control to trigger training and view comparison metrics (RMSE/MAE).
- **Predictor Tool:** Interactive date-time picker to forecast load for any future point.

## 🚀 How to Run
1. Navigate to the project directory.
2. Install dependencies: `pip install -r requirements.txt`
3. Launch the dashboard: `streamlit run app.py`

## 🛠️ Tech Stack
- **Language:** Python 3.x
- **UI:** Streamlit
- **ML:** Scikit-learn, Joblib
- **Data:** Pandas, NumPy
- **Visuals:** Plotly, Seaborn
