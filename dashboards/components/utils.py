"""
Utility functions for the dashboard.
"""

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from functools import lru_cache


@st.cache_data
def load_parquet_cached(path):
    """
    Load a parquet file with caching.
    
    Args:
        path: Path to parquet file
    
    Returns:
        DataFrame or None if not found
    """
    try:
        return pd.read_parquet(path)
    except FileNotFoundError:
        return None


@st.cache_resource
def load_model_cached(path):
    """
    Load a pickled model with caching.
    
    Args:
        path: Path to pickle file
    
    Returns:
        Model object or None if not found
    """
    try:
        return joblib.load(path)
    except FileNotFoundError:
        return None


def check_data_availability(paths_dict):
    """
    Check which data files are available.
    
    Args:
        paths_dict: Dict of name -> Path
    
    Returns:
        Dict of name -> bool (exists)
    """
    return {name: Path(path).exists() for name, path in paths_dict.items()}


def display_data_status(status_dict):
    """
    Display data availability status.
    
    Args:
        status_dict: Dict of name -> bool
    """
    for name, available in status_dict.items():
        if available:
            st.success(f"✅ {name}")
        else:
            st.warning(f"⚠️ {name} not available")


def apply_custom_css():
    """Apply custom CSS styling to the dashboard."""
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
        .stMetric {
            background-color: #f0f2f6;
            padding: 10px;
            border-radius: 5px;
        }
        .insight-box {
            background-color: #e8f4f8;
            border-left: 4px solid #1f77b4;
            padding: 1rem;
            margin: 1rem 0;
        }
        .warning-box {
            background-color: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 1rem;
            margin: 1rem 0;
        }
        .success-box {
            background-color: #d4edda;
            border-left: 4px solid #28a745;
            padding: 1rem;
            margin: 1rem 0;
        }
    </style>
    """, unsafe_allow_html=True)


def create_download_link(df, filename, text="Download CSV"):
    """
    Create a download link for a DataFrame.
    
    Args:
        df: DataFrame to download
        filename: Name for downloaded file
        text: Link text
    
    Returns:
        Streamlit download button
    """
    csv = df.to_csv(index=False)
    return st.download_button(
        label=text,
        data=csv,
        file_name=filename,
        mime='text/csv'
    )


def display_info_card(title, content, color='blue'):
    """
    Display an info card with custom styling.
    
    Args:
        title: Card title
        content: Card content (markdown)
        color: Border color
    """
    colors = {
        'blue': '#1f77b4',
        'green': '#28a745',
        'orange': '#ff7f0e',
        'red': '#dc3545',
        'purple': '#9467bd'
    }
    
    border_color = colors.get(color, color)
    
    st.markdown(f"""
    <div style="background-color: #f8f9fa; border-left: 4px solid {border_color}; 
                padding: 1rem; margin: 1rem 0; border-radius: 0 5px 5px 0;">
        <h4 style="margin-top: 0;">{title}</h4>
        {content}
    </div>
    """, unsafe_allow_html=True)


def get_model_summary(metrics_dict, model_type):
    """
    Get a summary string for a model type.
    
    Args:
        metrics_dict: Dict of metrics
        model_type: Type of model (fraud, segmentation, clv, timeseries)
    
    Returns:
        Summary string
    """
    if not metrics_dict:
        return "Model not trained"
    
    best = metrics_dict.get('best_model', 'Unknown')
    
    if model_type == 'fraud':
        m = metrics_dict.get(best, {})
        return f"{best}: ROC-AUC={m.get('roc_auc', 0):.3f}, F1={m.get('f1', 0):.3f}"
    
    elif model_type == 'segmentation':
        m = metrics_dict.get(best, {})
        return f"{best}: Silhouette={m.get('silhouette', 0):.3f}, Clusters={m.get('n_clusters', 0)}"
    
    elif model_type == 'clv':
        m = metrics_dict.get(best, {})
        return f"{best}: R²={m.get('r2', 0):.3f}, RMSE=${m.get('rmse', 0):,.0f}"
    
    elif model_type == 'timeseries':
        m = metrics_dict.get(best.lower() if best else '', {})
        return f"{best}: MAPE={m.get('mape', 0):.1f}%"
    
    return "Unknown model type"


def filter_dataframe(df, filters):
    """
    Apply multiple filters to a dataframe.
    
    Args:
        df: DataFrame to filter
        filters: Dict of column -> (operator, value)
                 operators: 'eq', 'ne', 'gt', 'lt', 'ge', 'le', 'in', 'contains'
    
    Returns:
        Filtered DataFrame
    """
    filtered = df.copy()
    
    for col, (op, val) in filters.items():
        if col not in filtered.columns:
            continue
            
        if op == 'eq':
            filtered = filtered[filtered[col] == val]
        elif op == 'ne':
            filtered = filtered[filtered[col] != val]
        elif op == 'gt':
            filtered = filtered[filtered[col] > val]
        elif op == 'lt':
            filtered = filtered[filtered[col] < val]
        elif op == 'ge':
            filtered = filtered[filtered[col] >= val]
        elif op == 'le':
            filtered = filtered[filtered[col] <= val]
        elif op == 'in':
            filtered = filtered[filtered[col].isin(val)]
        elif op == 'contains':
            filtered = filtered[filtered[col].str.contains(val, case=False, na=False)]
    
    return filtered
