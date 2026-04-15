"""
Reusable chart components for the dashboard.
"""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np


def create_metric_comparison_bar(df, x_col, y_cols, title="Metric Comparison"):
    """
    Create a grouped bar chart comparing multiple metrics.
    
    Args:
        df: DataFrame with data
        x_col: Column name for x-axis (usually model names)
        y_cols: List of column names for y-axis values
        title: Chart title
    
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set2
    
    for i, col in enumerate(y_cols):
        fig.add_trace(go.Bar(
            name=col,
            x=df[x_col],
            y=df[col],
            marker_color=colors[i % len(colors)]
        ))
    
    fig.update_layout(
        barmode='group',
        title=title,
        xaxis_title=x_col,
        yaxis_title='Value',
        legend_title='Metrics'
    )
    
    return fig


def create_radar_chart(df, categories, model_col='Model', title="Model Comparison Radar"):
    """
    Create a radar chart comparing models across multiple metrics.
    
    Args:
        df: DataFrame with model metrics
        categories: List of metric columns to include
        model_col: Column containing model names
        title: Chart title
    
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    colors = px.colors.qualitative.Plotly
    
    for i, (_, row) in enumerate(df.iterrows()):
        values = [row[cat] for cat in categories]
        values.append(values[0])  # Close the polygon
        
        cats = categories + [categories[0]]
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=cats,
            fill='toself',
            name=row[model_col],
            line_color=colors[i % len(colors)]
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1])
        ),
        showlegend=True,
        title=title
    )
    
    return fig


def create_confusion_matrix_heatmap(cm, labels=None, title="Confusion Matrix"):
    """
    Create a heatmap visualization of a confusion matrix.
    
    Args:
        cm: 2D array confusion matrix
        labels: List of class labels
        title: Chart title
    
    Returns:
        Plotly figure
    """
    if labels is None:
        labels = ['Negative', 'Positive']
    
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=labels,
        y=labels,
        title=title,
        color_continuous_scale='Blues',
        text_auto=True
    )
    
    fig.update_layout(
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label"
    )
    
    return fig


def create_roc_curve(fpr_dict, tpr_dict, auc_dict, title="ROC Curves"):
    """
    Create ROC curves for multiple models.
    
    Args:
        fpr_dict: Dict of model_name -> false positive rates
        tpr_dict: Dict of model_name -> true positive rates
        auc_dict: Dict of model_name -> AUC values
        title: Chart title
    
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    colors = px.colors.qualitative.Set1
    
    for i, model in enumerate(fpr_dict.keys()):
        fig.add_trace(go.Scatter(
            x=fpr_dict[model],
            y=tpr_dict[model],
            mode='lines',
            name=f'{model} (AUC={auc_dict[model]:.3f})',
            line=dict(color=colors[i % len(colors)])
        ))
    
    # Random classifier line
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random',
        line=dict(color='gray', dash='dash')
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1])
    )
    
    return fig


def create_time_series_forecast(historical, forecast, dates_hist, dates_forecast, 
                                 confidence_interval=None, title="Time Series Forecast"):
    """
    Create a time series plot with historical data and forecast.
    
    Args:
        historical: Array of historical values
        forecast: Array of forecasted values
        dates_hist: Date index for historical data
        dates_forecast: Date index for forecast
        confidence_interval: Tuple of (lower, upper) bounds
        title: Chart title
    
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Historical data
    fig.add_trace(go.Scatter(
        x=dates_hist,
        y=historical,
        mode='lines',
        name='Historical',
        line=dict(color='blue')
    ))
    
    # Forecast
    fig.add_trace(go.Scatter(
        x=dates_forecast,
        y=forecast,
        mode='lines+markers',
        name='Forecast',
        line=dict(color='red', dash='dash')
    ))
    
    # Confidence interval
    if confidence_interval is not None:
        lower, upper = confidence_interval
        fig.add_trace(go.Scatter(
            x=pd.concat([dates_forecast, dates_forecast[::-1]]),
            y=pd.concat([pd.Series(upper), pd.Series(lower)[::-1]]),
            fill='toself',
            fillcolor='rgba(255,0,0,0.2)',
            line=dict(color='rgba(255,255,255,0)'),
            name='95% CI'
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Date',
        yaxis_title='Value',
        showlegend=True
    )
    
    return fig


def create_cluster_scatter(df, x_col, y_col, cluster_col, title="Cluster Visualization"):
    """
    Create a scatter plot colored by cluster.
    
    Args:
        df: DataFrame with cluster assignments
        x_col: Column for x-axis
        y_col: Column for y-axis
        cluster_col: Column with cluster labels
        title: Chart title
    
    Returns:
        Plotly figure
    """
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=cluster_col,
        title=title,
        color_discrete_sequence=px.colors.qualitative.Set1
    )
    
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col
    )
    
    return fig


def create_feature_importance_bar(features, importances, title="Feature Importance", top_n=15):
    """
    Create a horizontal bar chart of feature importances.
    
    Args:
        features: List of feature names
        importances: List of importance values
        title: Chart title
        top_n: Number of top features to show
    
    Returns:
        Plotly figure
    """
    # Sort by importance
    sorted_idx = np.argsort(importances)[-top_n:]
    
    fig = go.Figure(go.Bar(
        x=[importances[i] for i in sorted_idx],
        y=[features[i] for i in sorted_idx],
        orientation='h',
        marker_color='steelblue'
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title='Importance',
        yaxis_title='Feature',
        height=max(400, top_n * 25)
    )
    
    return fig
