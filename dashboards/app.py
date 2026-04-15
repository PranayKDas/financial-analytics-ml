"""
Financial Analytics Dashboard - Main Entry Point

Run with: streamlit run app.py
"""

import streamlit as st
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Financial Analytics Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Main page content
st.markdown('<p class="main-header">Financial Analytics & ML System</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">AI-Driven Decision Intelligence Platform</p>', unsafe_allow_html=True)

st.markdown("---")

# Overview section
st.header("System Overview")

col1, col2 = st.columns(2)

with col1:
    st.subheader("What This System Does")
    st.markdown("""
    This platform provides comprehensive financial analytics powered by machine learning:
    
    - **Fraud Detection**: Real-time transaction risk scoring using XGBoost
    - **Customer Segmentation**: RFM-based clustering to identify customer groups
    - **CLV Prediction**: Estimate customer lifetime value for prioritization
    - **Volume Forecasting**: SARIMA-based transaction volume predictions
    """)

with col2:
    st.subheader("Navigate the Dashboard")
    st.markdown("""
    Use the sidebar to access different sections:
    
    1. **Model Evaluation**: Compare all trained models, view metrics and curves
    2. **Business Insights**: Actionable insights from model predictions
    
    Each page provides interactive visualizations and downloadable reports.
    """)

st.markdown("---")

# Quick stats (placeholder - will be populated from actual data)
st.header("Quick Stats")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Transactions Analyzed",
        value="13.3M",
        delta="Complete dataset"
    )

with col2:
    st.metric(
        label="Fraud Detection Accuracy",
        value="~95%",
        delta="ROC-AUC"
    )

with col3:
    st.metric(
        label="Customer Segments",
        value="4-5",
        delta="Optimal clusters"
    )

with col4:
    st.metric(
        label="Forecast Accuracy",
        value="<10%",
        delta="MAPE"
    )

st.markdown("---")

# Technical info
with st.expander("Technical Details"):
    st.markdown("""
    **Data Processing**
    - Polars for large-scale data handling (13M+ transactions)
    - Parquet format for efficient storage
    - Feature engineering: RFM, velocity, behavioral metrics
    
    **Models Used**
    - Classification: Logistic Regression, Random Forest, XGBoost
    - Clustering: K-Means, Hierarchical
    - Regression: Linear, Random Forest, XGBoost
    - Time Series: ARIMA, SARIMA
    
    **Tech Stack**
    - Python, Polars, Pandas, Scikit-learn, XGBoost
    - Statsmodels for time series
    - Streamlit for dashboard
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888;'>"
    "Financial Analytics & ML System | Portfolio Project"
    "</div>",
    unsafe_allow_html=True
)
