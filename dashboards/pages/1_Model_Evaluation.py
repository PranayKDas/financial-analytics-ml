"""
Model Evaluation Dashboard Page

Compare all trained models and view performance metrics.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
from pathlib import Path
import sys

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from utils.config import (
    FRAUD_MODEL_PATH, SEGMENTATION_MODEL_PATH, CLV_MODEL_PATH,
    TIME_SERIES_MODEL_PATH, PROCESSED_DATA_PATH, FIGURES_PATH
)

st.set_page_config(page_title="Model Evaluation", page_icon="📈", layout="wide")

st.title("Model Evaluation Dashboard")
st.markdown("Compare performance metrics across all trained models.")

# Helper function to load metrics safely
def load_json_metrics(path):
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

def load_pkl_metrics(path):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        return None

def load_csv_comparison(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None

# Load all metrics
fraud_info = load_json_metrics(FRAUD_MODEL_PATH / 'model_info.json')
fraud_comparison = load_csv_comparison(PROCESSED_DATA_PATH / 'fraud_model_comparison.csv')
segmentation_info = load_json_metrics(SEGMENTATION_MODEL_PATH / 'segment_info.json')
segmentation_comparison = load_csv_comparison(PROCESSED_DATA_PATH / 'segmentation_comparison.csv')
clv_info = load_json_metrics(CLV_MODEL_PATH / 'model_info.json')
clv_comparison = load_csv_comparison(PROCESSED_DATA_PATH / 'clv_model_comparison.csv')
ts_metrics = load_pkl_metrics(TIME_SERIES_MODEL_PATH / 'metrics.pkl')

# Tabs for different model types
tab1, tab2, tab3, tab4 = st.tabs([
    "Fraud Detection", "Customer Segmentation", "CLV Prediction", "Time Series"
])

# ----- Fraud Detection Tab -----
with tab1:
    st.header("Fraud Detection Models")
    
    if fraud_comparison is not None:
        df = fraud_comparison
        
        # Display best model
        if fraud_info:
            st.success(f"Best Model: **{fraud_info.get('best_model', 'XGBoost')}**")
        
        # Metrics table
        st.subheader("Performance Comparison")
        st.dataframe(df)
        
        # Visualization
        col1, col2 = st.columns(2)
        
        with col1:
            # Bar chart of metrics
            metrics_cols = [c for c in df.columns if c != 'model']
            fig = px.bar(
                df.melt(id_vars='model', value_vars=metrics_cols, var_name='Metric', value_name='Score'),
                x='Metric', y='Score', color='model',
                barmode='group',
                title='Metric Comparison by Model'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Radar chart
            categories = [c for c in df.columns if c != 'model']
            
            fig = go.Figure()
            for _, row in df.iterrows():
                fig.add_trace(go.Scatterpolar(
                    r=[row[c] for c in categories],
                    theta=categories,
                    fill='toself',
                    name=row['model']
                ))
            
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                showlegend=True,
                title='Model Performance Radar'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Cost analysis
        st.subheader("Cost-Sensitive Analysis")
        st.markdown("""
        Fraud detection involves a trade-off between:
        - **False Positives (FP)**: Legitimate transactions flagged as fraud (customer friction)
        - **False Negatives (FN)**: Actual fraud missed (financial loss)
        
        Typical cost assumptions:
        - Cost of FN: $100 (average fraud amount)
        - Cost of FP: $10 (customer service + friction)
        """)
        
        # Threshold slider
        st.slider("Adjust Classification Threshold", 0.0, 1.0, 0.5, 0.05,
                  help="Higher threshold = fewer false positives, more false negatives")
    else:
        st.warning("Fraud detection models not trained. Run notebook 04 first.")

# ----- Segmentation Tab -----
with tab2:
    st.header("Customer Segmentation")
    
    if segmentation_comparison is not None:
        df = segmentation_comparison
        
        if segmentation_info:
            st.success(f"Segments Created: **{segmentation_info.get('n_segments', 4)}**")
        
        # Metrics table
        st.subheader("Clustering Quality Metrics")
        st.dataframe(df)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Silhouette comparison
            if 'Silhouette Score' in df.columns:
                fig = px.bar(df, x='Method', y='Silhouette Score',
                            title='Silhouette Score (Higher is Better)',
                            color='Method')
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Davies-Bouldin comparison
            if 'Davies-Bouldin Index' in df.columns:
                fig = px.bar(df, x='Method', y='Davies-Bouldin Index',
                            title='Davies-Bouldin Index (Lower is Better)',
                            color='Method')
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
        # Cluster profiles
        st.subheader("Cluster Profiles")
        try:
            profiles = pd.read_csv(PROCESSED_DATA_PATH / 'cluster_profiles.csv')
            st.dataframe(profiles)
        except FileNotFoundError:
            st.info("Cluster profiles not available.")
    else:
        st.warning("Segmentation not complete. Run notebook 05 first.")

# ----- CLV Tab -----
with tab3:
    st.header("CLV Prediction Models")
    
    if clv_comparison is not None:
        df = clv_comparison
        
        # Display best model
        if clv_info:
            st.success(f"Best Model: **{clv_info.get('best_model', 'XGBoost')}**")
        
        # Metrics table
        st.subheader("Regression Metrics")
        st.dataframe(df)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # R² comparison
            if 'R2' in df.columns:
                fig = px.bar(df, x='Model', y='R2',
                            title='R² Score (Higher is Better)',
                            color='Model')
                fig.update_layout(showlegend=False, yaxis_range=[0, 1])
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Error comparison
            fig = go.Figure()
            if 'RMSE' in df.columns:
                fig.add_trace(go.Bar(name='RMSE', x=df['Model'], y=df['RMSE']))
            if 'MAE' in df.columns:
                fig.add_trace(go.Bar(name='MAE', x=df['Model'], y=df['MAE']))
            fig.update_layout(barmode='group', title='Error Metrics (Lower is Better)')
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("CLV models not trained. Run notebook 06 first.")

# ----- Time Series Tab -----
with tab4:
    st.header("Time Series Forecasting")
    
    if ts_metrics:
        models = []
        for name in ['arima', 'sarima']:
            if name in ts_metrics:
                metrics = ts_metrics[name]
                models.append({
                    'Model': name.upper(),
                    'Order': str(metrics['order']),
                    'MAE': metrics['mae'],
                    'RMSE': metrics['rmse'],
                    'MAPE (%)': metrics['mape']
                })
        
        df = pd.DataFrame(models)
        
        st.success(f"Best Model: **{ts_metrics['best_model']}**")
        
        # Metrics table
        st.subheader("Forecast Accuracy Metrics")
        st.dataframe(df)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # MAPE comparison
            fig = px.bar(df, x='Model', y='MAPE (%)',
                        title='MAPE (Lower is Better)',
                        color='Model')
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Load and display forecast
            try:
                forecast = pd.read_parquet(PROCESSED_DATA_PATH / 'forecast_results.parquet')
                fig = px.line(forecast, x='Month', y='Forecasted_Transactions',
                             title='6-Month Transaction Forecast',
                             markers=True)
                st.plotly_chart(fig, use_container_width=True)
            except FileNotFoundError:
                st.info("Forecast data not available.")
    else:
        st.warning("Time series models not trained. Run notebook 07 first.")

# ----- Summary Section -----
st.markdown("---")
st.header("Overall Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    if fraud_info:
        best = fraud_info.get('best_model', 'XGBoost')
        st.metric("Fraud Detection", best)
    else:
        st.metric("Fraud Detection", "Not trained", "")

with col2:
    if segmentation_info:
        n_segments = segmentation_info.get('n_segments', 4)
        st.metric("Segmentation", f"{n_segments} segments")
    else:
        st.metric("Segmentation", "Not trained", "")

with col3:
    if clv_info:
        best = clv_info.get('best_model', 'XGBoost')
        st.metric("CLV Prediction", best)
    else:
        st.metric("CLV Prediction", "Not trained", "")

with col4:
    if ts_metrics:
        best = ts_metrics.get('best_model', 'SARIMA')
        mape = ts_metrics.get(best.lower(), {}).get('mape', 0)
        st.metric("Forecasting", best, f"MAPE: {mape:.1f}%")
    else:
        st.metric("Forecasting", "Not trained", "")
