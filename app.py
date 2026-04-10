import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from model_utils import load_data, create_features, train_models, save_model, load_model
from datetime import datetime
import os

# Page Config
st.set_page_config(
    page_title="AI Electrical Load Forecaster",
    page_icon="⚡",
    layout="wide",
)

# Custom CSS for Glassmorphism & 3D Premium Look
st.markdown("""
<style>
    /* Darker 3D Background */
    .stApp {
        background: radial-gradient(circle at top right, #050510, #0a0a14, #000000);
    }
    
    /* Fix Base Text Visibility Everywhere */
    p, .stMarkdown p, li, label, .stText, span {
        color: #e2e8f0 !important;
        font-size: 1.05rem;
    }
    
    /* But don't break our gradient Headings */
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        background: -webkit-linear-gradient(45deg, #00d4ff, #ff007c) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        text-shadow: 0px 4px 10px rgba(0, 212, 255, 0.4);
    }

    /* Glassmorphism for Metrics and Containers */
    div[data-testid="metric-container"], .stMetric {
        background: rgba(15, 20, 35, 0.6) !important;
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(0, 212, 255, 0.4);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.8), inset 0 1px 3px rgba(255, 255, 255, 0.15);
        border-radius: 12px;
        padding: 20px;
        transition: transform 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.3s ease;
    }
    
    /* 3D Hover Effect on Metrics */
    div[data-testid="metric-container"]:hover {
        transform: translateY(-8px) scale(1.05);
        box-shadow: 0 15px 45px 0 rgba(0, 212, 255, 0.6), inset 0 1px 2px rgba(255, 255, 255, 0.3);
    }
    
    /* Neon Glowing Metric Numbers */
    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        text-shadow: 0 0 15px #00d4ff, 0 0 30px rgba(0, 212, 255, 0.8);
        font-weight: 800;
        font-size: 2.5rem !important;
    }

    /* Metric Header Text */
    div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] p {
        color: #ff007c !important;
        text-shadow: 0 0 10px rgba(255, 0, 124, 0.6);
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        font-size: 1.2rem !important;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: rgba(8, 12, 20, 0.8);
        backdrop-filter: blur(20px);
        border-right: 1px solid rgba(0, 212, 255, 0.15);
        box-shadow: 5px 0 25px rgba(0, 0, 0, 0.9);
    }

    /* Buttons with 3D Effect */
    .stButton>button {
        background: linear-gradient(135deg, #00d4ff, #005bb5) !important;
        color: white !important;
        border: 1px solid rgba(255,255,255,0.3) !important;
        border-radius: 8px;
        padding: 12px 28px;
        font-weight: 800;
        letter-spacing: 1.2px;
        box-shadow: 0 6px 20px rgba(0, 212, 255, 0.5), inset 0 2px 2px rgba(255, 255, 255, 0.4);
        transition: all 0.3s cubic-bezier(.25,.8,.25,1);
    }
    .stButton>button p {
        color: white !important;
        font-weight: 800 !important;
    }
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(0, 212, 255, 0.7), inset 0 2px 5px rgba(255, 255, 255, 0.5);
    }
    .stButton>button:active {
        transform: translateY(2px);
        box-shadow: 0 2px 5px rgba(0, 212, 255, 0.4);
    }
    
    /* Inputs */
    .stDateInput div, .stTimeInput div {
        background: rgba(15, 20, 30, 0.9) !important;
        border-radius: 8px;
        border: 1px solid rgba(0, 212, 255, 0.5);
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# App Header
st.title("⚡ Electrical Load Forecasting Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.title("Configuration")
dataset_url = "https://raw.githubusercontent.com/archd3sai/Hourly-Energy-Consumption-Prediction/master/PJME_hourly.csv"

# Load Data
@st.cache_data
def get_data():
    df = load_data(dataset_url)
    df = create_features(df)
    return df

with st.spinner("Loading dataset..."):
    df = get_data()

# Main Dashboard
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Latest Load (MW)", f"{df['PJME_MW'].iloc[-1]:,.2f}")
with col2:
    st.metric("Avg Load (MW)", f"{df['PJME_MW'].mean():,.2f}")
with col3:
    st.metric("Max Load (MW)", f"{df['PJME_MW'].max():,.2f}")

st.markdown("### 📈 Historical Energy Consumption")
# Using area-chart for a more 3-dimensional fill volume effect
fig = px.area(df.tail(2000), y="PJME_MW", title="Energy Consumption Trend (Recent 2000 Hours)",
              labels={"index": "Time", "PJME_MW": "Load (MW)"},
              color_discrete_sequence=['#00d4ff'])
fig.update_layout(
    template="plotly_dark", 
    plot_bgcolor='rgba(0,0,0,0)', 
    paper_bgcolor='rgba(0,0,0,0)',
    margin=dict(l=20, r=20, t=50, b=20),
    xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
    yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
)
fig.update_traces(
    fillcolor='rgba(0, 212, 255, 0.15)', 
    line=dict(width=3, color='#00d4ff'),
    hoverlabel=dict(bgcolor="rgba(10, 15, 25, 0.9)", bordercolor="#00d4ff")
)
st.plotly_chart(fig, use_container_width=True)

# Model Training Section
st.sidebar.markdown("---")
if st.sidebar.button("Train ML Models"):
    with st.spinner("Training models... (This may take a few seconds)"):
        rf, lr, metrics, test_df = train_models(df)
        save_model(rf, "rf_model.joblib")
        st.sidebar.success("Models Trained Successfully!")
        
        # Display Metrics
        st.markdown("### 🏆 Model Performance")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("#### Random Forest (Preferred)")
            st.write(f"**RMSE:** {metrics['rf']['rmse']:.2f}")
            st.write(f"**MAE:** {metrics['rf']['mae']:.2f}")
            
        with m_col2:
            st.markdown("#### Linear Regression (Baseline)")
            st.write(f"**RMSE:** {metrics['lr']['rmse']:.2f}")
            st.write(f"**MAE:** {metrics['lr']['mae']:.2f}")

        # Prediction Comparison Plot
        st.markdown("### 🔄 Forecast vs Reality")
        fig_comp = go.Figure()
        
        # 3D-like markers and thicker lines with drop-shadow aesthetics
        fig_comp.add_trace(go.Scatter(x=test_df.index[:100], y=test_df['PJME_MW'][:100], 
                                      name='Actual', 
                                      mode='lines+markers',
                                      line=dict(color='#00d4ff', width=4),
                                      marker=dict(size=8, symbol='circle', line=dict(color='white', width=1), 
                                                 color='rgba(0, 212, 255, 0.8)')))
                                      
        fig_comp.add_trace(go.Scatter(x=test_df.index[:100], y=test_df['rf_prediction'][:100], 
                                      name='RF Predicted', 
                                      mode='lines+markers',
                                      line=dict(color='#ff007c', dash='dash', width=4),
                                      marker=dict(size=8, symbol='diamond', line=dict(color='white', width=1), 
                                                 color='rgba(255, 0, 124, 0.8)')))
                                      
        fig_comp.update_layout(
            template="plotly_dark", 
            title="First 100 Hours Forecast Comparison", 
            plot_bgcolor='rgba(0,0,0,0)', 
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
            legend=dict(bgcolor='rgba(0,0,0,0.5)', bordercolor='rgba(255,255,255,0.1)')
        )
        st.plotly_chart(fig_comp, use_container_width=True)

# Prediction Tool
st.markdown("---")
st.markdown("### 🔮 Future Load Predictor")
p1, p2 = st.columns(2)

with p1:
    input_date = st.date_input("Select Date", datetime.now())
    input_time = st.time_input("Select Time", datetime.now().time())

with p2:
    if st.button("Predict Consumption"):
        if os.path.exists("rf_model.joblib"):
            model = load_model("rf_model.joblib")
            
            # Prepare feature vector
            dt = datetime.combine(input_date, input_time)
            features = pd.DataFrame({
                'hour': [dt.hour],
                'dayofweek': [dt.weekday()],
                'quarter': [(dt.month - 1) // 3 + 1],
                'month': [dt.month],
                'year': [dt.year],
                'dayofyear': [dt.timetuple().tm_yday],
                'dayofmonth': [dt.day],
                'weekofyear': [dt.isocalendar()[1]]
            })
            
            prediction = model.predict(features)[0]
            st.success(f"Predicted Electrical Load: **{prediction:,.2f} MW**")
            
            # Info box
            st.info(f"Target Time: {dt.strftime('%A, %d %B %Y - %H:%M')}")
        else:
            st.warning("Please train the model first using the button in the sidebar!")

# Footer
st.markdown("---")
st.markdown("<div style='text-align: center; color: #666;'>Built with ❤️ for Energy Excellence</div>", unsafe_allow_html=True)
