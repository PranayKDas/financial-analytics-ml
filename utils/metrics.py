"""
Custom evaluation metrics for the Financial Analytics project.
Includes metrics for classification, regression, clustering, and time series.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, 
    average_precision_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)


# ==================== Classification Metrics ====================

def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for AUC metrics)
        
    Returns:
        Dictionary of metric names and values
    """
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
            metrics["pr_auc"] = average_precision_score(y_true, y_prob)
        except ValueError:
            # Handle case where only one class is present
            metrics["roc_auc"] = np.nan
            metrics["pr_auc"] = np.nan
    
    return metrics


def get_confusion_matrix_stats(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """
    Get confusion matrix components.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary with TP, TN, FP, FN counts
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn
    }


def calculate_cost_sensitive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fn: float = 100.0,
    cost_fp: float = 10.0
) -> Dict[str, float]:
    """
    Calculate cost-sensitive metrics for fraud detection.
    
    In fraud detection:
    - False Negatives (missed fraud) are expensive
    - False Positives (blocking legitimate transactions) cause customer friction
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        cost_fn: Cost of a false negative (missed fraud)
        cost_fp: Cost of a false positive (false alarm)
        
    Returns:
        Dictionary with cost-related metrics
    """
    cm_stats = get_confusion_matrix_stats(y_true, y_pred)
    
    fn_cost = cm_stats["false_negatives"] * cost_fn
    fp_cost = cm_stats["false_positives"] * cost_fp
    total_cost = fn_cost + fp_cost
    
    # Cost savings compared to no model (all positive predictions)
    baseline_fp_cost = cm_stats["true_negatives"] * cost_fp + cm_stats["false_positives"] * cost_fp
    cost_savings = baseline_fp_cost - total_cost
    
    return {
        "false_negative_cost": fn_cost,
        "false_positive_cost": fp_cost,
        "total_cost": total_cost,
        "cost_savings_vs_baseline": cost_savings,
        "avg_cost_per_transaction": total_cost / len(y_true)
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: str = "f1"
) -> Tuple[float, float]:
    """
    Find optimal probability threshold for classification.
    
    Args:
        y_true: True labels
        y_prob: Predicted probabilities
        metric: Metric to optimize ("f1", "precision", "recall")
        
    Returns:
        Tuple of (optimal threshold, metric value at threshold)
    """
    thresholds = np.arange(0.1, 0.95, 0.05)
    best_threshold = 0.5
    best_score = 0
    
    for thresh in thresholds:
        y_pred = (y_prob >= thresh).astype(int)
        
        if metric == "f1":
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true, y_pred, zero_division=0)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        if score > best_score:
            best_score = score
            best_threshold = thresh
    
    return best_threshold, best_score


# ==================== Regression Metrics ====================

def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive regression metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Dictionary of metric names and values
    """
    mse = mean_squared_error(y_true, y_pred)
    
    return {
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": mean_absolute_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "mape": calculate_mape(y_true, y_pred),
        "median_absolute_error": np.median(np.abs(y_true - y_pred))
    }


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Percentage Error.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        MAPE value (as percentage)
    """
    # Avoid division by zero
    mask = y_true != 0
    if not mask.any():
        return np.nan
    
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


# ==================== Clustering Metrics ====================

def calculate_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """
    Calculate clustering evaluation metrics.
    
    Args:
        X: Feature matrix
        labels: Cluster labels
        
    Returns:
        Dictionary of metric names and values
    """
    n_clusters = len(np.unique(labels))
    
    metrics = {
        "n_clusters": n_clusters,
    }
    
    # Silhouette score (higher is better, range -1 to 1)
    if n_clusters > 1:
        metrics["silhouette_score"] = silhouette_score(X, labels)
        metrics["davies_bouldin_index"] = davies_bouldin_score(X, labels)  # Lower is better
        metrics["calinski_harabasz_score"] = calinski_harabasz_score(X, labels)  # Higher is better
    else:
        metrics["silhouette_score"] = np.nan
        metrics["davies_bouldin_index"] = np.nan
        metrics["calinski_harabasz_score"] = np.nan
    
    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    metrics["cluster_sizes"] = dict(zip(unique.tolist(), counts.tolist()))
    metrics["min_cluster_size"] = counts.min()
    metrics["max_cluster_size"] = counts.max()
    metrics["cluster_size_std"] = counts.std()
    
    return metrics


# ==================== Time Series Metrics ====================

def calculate_timeseries_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate time series forecast evaluation metrics.
    
    Args:
        y_true: Actual values
        y_pred: Forecasted values
        
    Returns:
        Dictionary of metric names and values
    """
    metrics = {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
        "mape": calculate_mape(y_true, y_pred),
    }
    
    # Calculate direction accuracy (useful for trend forecasting)
    if len(y_true) > 1:
        actual_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        metrics["direction_accuracy"] = np.mean(actual_direction == pred_direction) * 100
    
    return metrics


def calculate_forecast_intervals_coverage(
    y_true: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray
) -> float:
    """
    Calculate coverage of prediction intervals.
    
    Args:
        y_true: Actual values
        lower_bound: Lower confidence bound
        upper_bound: Upper confidence bound
        
    Returns:
        Coverage percentage (how many actuals fall within intervals)
    """
    within_bounds = (y_true >= lower_bound) & (y_true <= upper_bound)
    return np.mean(within_bounds) * 100


# ==================== Model Comparison ====================

def compare_models(metrics_dict: Dict[str, Dict[str, float]], primary_metric: str) -> str:
    """
    Compare multiple models and return the best one.
    
    Args:
        metrics_dict: Dictionary of model names to their metrics
        primary_metric: Metric to use for comparison
        
    Returns:
        Name of the best model
    """
    best_model = None
    best_score = -np.inf
    
    # For metrics where lower is better
    lower_is_better = ["rmse", "mae", "mse", "mape", "davies_bouldin_index", "total_cost"]
    
    for model_name, metrics in metrics_dict.items():
        if primary_metric in metrics:
            score = metrics[primary_metric]
            
            if primary_metric in lower_is_better:
                score = -score  # Flip sign for comparison
            
            if score > best_score:
                best_score = score
                best_model = model_name
    
    return best_model
