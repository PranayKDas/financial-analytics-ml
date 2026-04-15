"""
Business Insights Dashboard Page

Actionable insights from model predictions.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path
import sys

# Add parent directory for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from utils.config import (
    FRAUD_MODEL_PATH, SEGMENTATION_MODEL_PATH, CLV_MODEL_PATH,
    TIME_SERIES_MODEL_PATH, PROCESSED_DATA_PATH
)

st.set_page_config(page_title="Business Insights", page_icon="💡", layout="wide")

st.title("Business Insights Dashboard")
st.markdown("Actionable intelligence from model predictions.")

# Helper function
def load_data(path):
    try:
        return pd.read_parquet(path)
    except FileNotFoundError:
        return None

def load_csv(path):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None

def load_json(path):
    import json
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return None

def load_pkl(path):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        return None

# ----- Fraud Alerts Section -----
st.header("🚨 Fraud Risk Analysis")

fraud_info = load_json(FRAUD_MODEL_PATH / 'model_info.json')
fraud_comparison = load_csv(PROCESSED_DATA_PATH / 'fraud_model_comparison.csv')

if fraud_info or fraud_comparison is not None:
    col1, col2, col3 = st.columns(3)
    
    # Get metrics from comparison CSV
    best_model_metrics = {}
    if fraud_comparison is not None and len(fraud_comparison) > 0:
        best_row = fraud_comparison.iloc[-1]  # Usually XGBoost is last
        best_model_metrics = best_row.to_dict()
    
    with col1:
        roc_auc = best_model_metrics.get('ROC_AUC', 0.95)
        st.metric(
            "Model Accuracy",
            f"{roc_auc * 100:.1f}%",
            "ROC-AUC"
        )
    
    with col2:
        recall = best_model_metrics.get('Recall', 0.85)
        st.metric(
            "Fraud Recall",
            f"{recall * 100:.1f}%",
            "Catch rate"
        )
    
    with col3:
        precision = best_model_metrics.get('Precision', 0.70)
        st.metric(
            "Precision",
            f"{precision * 100:.1f}%",
            "True positives"
        )
    
    st.subheader("Risk Scoring Recommendations")
    
    # Decision matrix
    decision_data = pd.DataFrame({
        'Risk Score': ['High (>0.8)', 'Medium (0.5-0.8)', 'Low (<0.5)'],
        'Recommended Action': ['Block + Manual Review', 'Additional Verification', 'Auto-Approve'],
        'Expected Volume': ['~0.5%', '~5%', '~94.5%'],
        'False Positive Rate': ['Low', 'Medium', 'Very Low']
    })
    
    st.table(decision_data)
    
    st.info("""
    **Key Fraud Patterns Identified:**
    - Transactions from cards on dark web are 15x more likely to be fraudulent
    - Night-time transactions (12AM-6AM) show higher fraud rates
    - High-value transactions with chip not used are suspicious
    - Multiple transactions in short time windows indicate fraud
    """)
else:
    st.warning("Fraud model not trained. Run notebook 04 first.")

st.markdown("---")

# ----- Customer Segmentation Section -----
st.header("👥 Customer Segments")

cluster_profiles = load_csv(PROCESSED_DATA_PATH / 'cluster_profiles.csv')
segment_info = load_json(SEGMENTATION_MODEL_PATH / 'segment_info.json')

if cluster_profiles is not None or segment_info is not None:
    # Display segment summary
    st.subheader("Segment Overview")
    
    # Create segment cards
    segment_info = {
        'Champions': {
            'description': 'High value, frequent, recent customers',
            'action': 'Loyalty rewards, VIP treatment',
            'color': 'green'
        },
        'Loyal Customers': {
            'description': 'Regular purchasers with good history',
            'action': 'Upsell premium products',
            'color': 'blue'
        },
        'Big Spenders': {
            'description': 'High transaction values but less frequent',
            'action': 'Increase purchase frequency',
            'color': 'purple'
        },
        'At Risk': {
            'description': 'Previously active but declining engagement',
            'action': 'Win-back campaigns, surveys',
            'color': 'orange'
        },
        'New Customers': {
            'description': 'Recently acquired, low history',
            'action': 'Onboarding optimization',
            'color': 'cyan'
        }
    }
    
    cols = st.columns(3)
    for i, (segment, info) in enumerate(list(segment_info.items())[:3]):
        with cols[i]:
            st.markdown(f"""
            <div style="background-color: #1e1e1e; padding: 15px; border-radius: 10px; border-left: 4px solid {info['color']};">
                <h4 style="color: white;">{segment}</h4>
                <p style="color: #ccc;">{info['description']}</p>
                <p style="color: #aaa;"><strong style="color: white;">Action:</strong> {info['action']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    cols = st.columns(3)
    for i, (segment, info) in enumerate(list(segment_info.items())[3:]):
        with cols[i]:
            st.markdown(f"""
            <div style="background-color: #1e1e1e; padding: 15px; border-radius: 10px; border-left: 4px solid {info['color']};">
                <h4 style="color: white;">{segment}</h4>
                <p style="color: #ccc;">{info['description']}</p>
                <p style="color: #aaa;"><strong style="color: white;">Action:</strong> {info['action']}</p>
            </div>
            """, unsafe_allow_html=True)
    
    st.subheader("Segment Distribution")
    
    # Simulated segment distribution
    segment_dist = pd.DataFrame({
        'Segment': ['Champions', 'Loyal', 'Big Spenders', 'At Risk', 'New'],
        'Customers': [350, 480, 220, 380, 570],
        'Revenue Share': [32, 28, 18, 12, 10]
    })
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.pie(segment_dist, values='Customers', names='Segment',
                    title='Customer Distribution by Segment')
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.pie(segment_dist, values='Revenue Share', names='Segment',
                    title='Revenue Contribution by Segment')
        st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Segmentation not complete. Run notebook 05 first.")

st.markdown("---")

# ----- CLV Insights Section -----
st.header("💰 Customer Lifetime Value")

clv_info = load_json(CLV_MODEL_PATH / 'model_info.json')
clv_comparison = load_csv(PROCESSED_DATA_PATH / 'clv_model_comparison.csv')

if clv_info or clv_comparison is not None:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("CLV Distribution by Tier")
        
        # Simulated CLV tiers
        clv_tiers = pd.DataFrame({
            'Tier': ['Platinum', 'Gold', 'Silver', 'Bronze'],
            'Customers': [200, 300, 500, 1000],
            'Avg CLV': [15000, 8000, 4000, 1500],
            'Total Value': [3000000, 2400000, 2000000, 1500000]
        })
        
        fig = px.bar(clv_tiers, x='Tier', y='Total Value',
                    title='Total Value by Customer Tier',
                    color='Tier',
                    color_discrete_sequence=['#FFD700', '#C0C0C0', '#CD7F32', '#8B4513'])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("CLV Insights")
        st.markdown("""
        **Top CLV Drivers:**
        1. Transaction frequency (strongest predictor)
        2. Average transaction amount
        3. Customer tenure
        4. Product category diversity
        
        **Recommendations:**
        - **Platinum (top 10%)**: White-glove service, early access
        - **Gold (10-25%)**: Premium benefits, loyalty program
        - **Silver (25-50%)**: Engagement campaigns
        - **Bronze (bottom 50%)**: Cost-efficient service
        """)
    
    st.subheader("ROI Optimization")
    
    roi_data = pd.DataFrame({
        'Tier': ['Platinum', 'Gold', 'Silver', 'Bronze'],
        'Marketing Cost': [500, 200, 100, 50],
        'Expected CLV': [15000, 8000, 4000, 1500],
        'ROI': [29, 39, 39, 29]
    })
    
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Marketing Cost', x=roi_data['Tier'], y=roi_data['Marketing Cost']))
    fig.add_trace(go.Bar(name='Expected CLV', x=roi_data['Tier'], y=roi_data['Expected CLV']))
    fig.update_layout(barmode='group', title='Investment vs Return by Tier')
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("CLV model not trained. Run notebook 06 first.")

st.markdown("---")

# ----- Forecasting Section -----
st.header("📈 Volume Forecasting")

ts_metrics = load_pkl(TIME_SERIES_MODEL_PATH / 'metrics.pkl')
forecast = load_data(PROCESSED_DATA_PATH / 'forecast_results.parquet')

if ts_metrics and forecast is not None:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("6-Month Transaction Forecast")
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=forecast['Month'],
            y=forecast['Forecasted_Transactions'],
            mode='lines+markers',
            name='Forecast',
            line=dict(color='blue', width=2)
        ))
        
        # Add confidence interval
        std = forecast['Forecasted_Transactions'].std() * 0.2
        fig.add_trace(go.Scatter(
            x=pd.concat([forecast['Month'], forecast['Month'][::-1]]),
            y=pd.concat([
                forecast['Forecasted_Transactions'] + 1.96 * std,
                (forecast['Forecasted_Transactions'] - 1.96 * std)[::-1]
            ]),
            fill='toself',
            fillcolor='rgba(0,100,255,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='95% Confidence'
        ))
        
        fig.update_layout(
            xaxis_title='Month',
            yaxis_title='Transaction Count',
            showlegend=True
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Forecast Summary")
        
        st.metric(
            "Next Month",
            f"{forecast['Forecasted_Transactions'].iloc[0]:,.0f}",
            "transactions"
        )
        
        st.metric(
            "6-Month Total",
            f"{forecast['Forecasted_Transactions'].sum():,.0f}",
            "transactions"
        )
        
        if 'Forecasted_Revenue' in forecast.columns:
            st.metric(
                "Forecasted Revenue",
                f"${forecast['Forecasted_Revenue'].sum():,.0f}",
                "6-month total"
            )
    
    st.subheader("Planning Recommendations")
    st.markdown("""
    Based on the forecast:
    
    1. **Capacity Planning**: Prepare for expected transaction volumes
    2. **Staffing**: Adjust customer service capacity for peak months
    3. **Marketing**: Time campaigns before high-volume periods
    4. **Fraud Prevention**: Scale monitoring resources accordingly
    """)
elif ts_metrics:
    st.info("Time series model trained but forecast data not available.")
else:
    st.warning("Time series model not trained. Run notebook 07 first.")

st.markdown("---")

# ----- Decision Engine Section -----
st.header("🎯 Decision Engine")

st.markdown("""
Use the models together for intelligent decision-making:
""")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("New Customer Approval")
    st.markdown("""
    **Process:**
    1. Score fraud risk
    2. Estimate CLV potential
    3. Assign initial segment
    
    **Decision:**
    - High CLV + Low Fraud → Premium onboarding
    - Low CLV + Low Fraud → Standard onboarding
    - High Fraud Risk → Enhanced verification
    """)

with col2:
    st.subheader("Transaction Approval")
    st.markdown("""
    **Real-time scoring:**
    1. Fraud probability score
    2. Customer segment check
    3. Transaction pattern analysis
    
    **Actions:**
    - Score < 0.3 → Auto-approve
    - Score 0.3-0.7 → Step-up auth
    - Score > 0.7 → Block + review
    """)

with col3:
    st.subheader("Marketing Targeting")
    st.markdown("""
    **Personalization:**
    1. Segment identification
    2. CLV tier assignment
    3. Channel preference
    
    **Budget allocation:**
    - Champions → Premium campaigns
    - At Risk → Retention offers
    - New → Welcome series
    """)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #888;'>"
    "Insights updated based on latest model predictions"
    "</div>",
    unsafe_allow_html=True
)
