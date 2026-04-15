"""
Reusable table components for the dashboard.
"""

import pandas as pd
import streamlit as st


def format_metrics_table(df, highlight_cols=None, format_dict=None):
    """
    Format a metrics dataframe for display.
    
    Args:
        df: DataFrame to format
        highlight_cols: Columns to highlight max/min values
        format_dict: Dict of column -> format string
    
    Returns:
        Styled dataframe
    """
    styled = df.style
    
    if format_dict:
        styled = styled.format(format_dict)
    
    if highlight_cols:
        for col, mode in highlight_cols.items():
            if mode == 'max':
                styled = styled.highlight_max(subset=[col], color='lightgreen')
            elif mode == 'min':
                styled = styled.highlight_min(subset=[col], color='lightcoral')
    
    return styled


def create_comparison_table(models_dict, metrics):
    """
    Create a comparison table from a dict of model metrics.
    
    Args:
        models_dict: Dict of model_name -> metrics dict
        metrics: List of metric names to include
    
    Returns:
        DataFrame
    """
    rows = []
    for model, m in models_dict.items():
        row = {'Model': model}
        for metric in metrics:
            row[metric] = m.get(metric, None)
        rows.append(row)
    
    return pd.DataFrame(rows)


def display_summary_stats(df, columns=None):
    """
    Display summary statistics for selected columns.
    
    Args:
        df: DataFrame
        columns: Columns to summarize (default: all numeric)
    """
    if columns is None:
        columns = df.select_dtypes(include=['number']).columns.tolist()
    
    stats = df[columns].describe()
    st.dataframe(stats)


def create_ranking_table(df, value_col, name_col, ascending=False, top_n=10):
    """
    Create a ranked table.
    
    Args:
        df: DataFrame
        value_col: Column to rank by
        name_col: Column with item names
        ascending: Sort order
        top_n: Number of items to show
    
    Returns:
        DataFrame with rank column
    """
    sorted_df = df.sort_values(value_col, ascending=ascending).head(top_n).copy()
    sorted_df.insert(0, 'Rank', range(1, len(sorted_df) + 1))
    return sorted_df[[name_col, value_col, 'Rank'] if 'Rank' in sorted_df.columns else sorted_df.columns]


def display_metric_cards(metrics_dict, cols=4):
    """
    Display metrics as card-style layout.
    
    Args:
        metrics_dict: Dict of metric_name -> (value, delta)
        cols: Number of columns
    """
    items = list(metrics_dict.items())
    
    for i in range(0, len(items), cols):
        columns = st.columns(cols)
        for j, col in enumerate(columns):
            if i + j < len(items):
                name, (value, delta) = items[i + j]
                col.metric(label=name, value=value, delta=delta)


def create_segment_summary(cluster_data, segment_names=None):
    """
    Create a summary table for customer segments.
    
    Args:
        cluster_data: DataFrame with cluster statistics
        segment_names: Dict of cluster_id -> segment name
    
    Returns:
        Formatted DataFrame
    """
    df = cluster_data.copy()
    
    if segment_names:
        df['Segment'] = df['cluster'].map(segment_names)
    
    # Round numeric columns
    numeric_cols = df.select_dtypes(include=['float64', 'float32']).columns
    df[numeric_cols] = df[numeric_cols].round(2)
    
    return df


def format_currency(value, currency='$'):
    """Format a value as currency."""
    if pd.isna(value):
        return '-'
    return f"{currency}{value:,.2f}"


def format_percentage(value, decimals=1):
    """Format a value as percentage."""
    if pd.isna(value):
        return '-'
    return f"{value * 100:.{decimals}f}%"


def format_large_number(value):
    """Format large numbers with K/M/B suffixes."""
    if pd.isna(value):
        return '-'
    
    if abs(value) >= 1e9:
        return f"{value/1e9:.1f}B"
    elif abs(value) >= 1e6:
        return f"{value/1e6:.1f}M"
    elif abs(value) >= 1e3:
        return f"{value/1e3:.1f}K"
    else:
        return f"{value:.0f}"
