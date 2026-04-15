"""
Time series analysis utilities.
Contains helper functions for ARIMA/SARIMA modeling and forecasting.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, List
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')


def test_stationarity(series: pd.Series, significance: float = 0.05) -> Dict[str, any]:
    """
    Perform stationarity tests on a time series.
    
    Args:
        series: Time series data
        significance: Significance level for tests
        
    Returns:
        Dictionary with test results and interpretation
    """
    results = {}
    
    # ADF Test (null hypothesis: series has unit root, i.e., non-stationary)
    adf_result = adfuller(series.dropna())
    results["adf_statistic"] = adf_result[0]
    results["adf_pvalue"] = adf_result[1]
    results["adf_critical_values"] = adf_result[4]
    results["adf_stationary"] = adf_result[1] < significance
    
    # KPSS Test (null hypothesis: series is stationary)
    try:
        kpss_result = kpss(series.dropna(), regression='c', nlags='auto')
        results["kpss_statistic"] = kpss_result[0]
        results["kpss_pvalue"] = kpss_result[1]
        results["kpss_stationary"] = kpss_result[1] > significance
    except Exception as e:
        results["kpss_error"] = str(e)
        results["kpss_stationary"] = None
    
    # Overall interpretation
    if results["adf_stationary"] and results.get("kpss_stationary", True):
        results["interpretation"] = "Stationary"
    elif not results["adf_stationary"] and not results.get("kpss_stationary", False):
        results["interpretation"] = "Non-stationary"
    else:
        results["interpretation"] = "Trend-stationary (consider differencing)"
    
    return results


def difference_series(series: pd.Series, periods: int = 1) -> pd.Series:
    """
    Difference a time series.
    
    Args:
        series: Time series data
        periods: Number of periods to difference
        
    Returns:
        Differenced series
    """
    return series.diff(periods).dropna()


def seasonal_difference(series: pd.Series, seasonal_period: int = 12) -> pd.Series:
    """
    Apply seasonal differencing.
    
    Args:
        series: Time series data
        seasonal_period: Seasonal period
        
    Returns:
        Seasonally differenced series
    """
    return series.diff(seasonal_period).dropna()


def decompose_series(
    series: pd.Series,
    period: int = None,
    model: str = 'additive'
) -> Dict[str, pd.Series]:
    """
    Decompose time series into trend, seasonal, and residual components.
    
    Args:
        series: Time series data
        period: Seasonal period (auto-detected if None)
        model: 'additive' or 'multiplicative'
        
    Returns:
        Dictionary with decomposed components
    """
    if period is None:
        period = min(len(series) // 2, 30)  # Default period
    
    decomposition = seasonal_decompose(series, model=model, period=period)
    
    return {
        "trend": decomposition.trend,
        "seasonal": decomposition.seasonal,
        "residual": decomposition.resid,
        "observed": decomposition.observed
    }


def find_best_arima_params(
    series: pd.Series,
    p_range: range = range(0, 4),
    d_range: range = range(0, 2),
    q_range: range = range(0, 4),
    criterion: str = 'aic'
) -> Tuple[Tuple[int, int, int], float]:
    """
    Grid search for best ARIMA parameters.
    
    Args:
        series: Time series data
        p_range: Range of p values to try
        d_range: Range of d values to try
        q_range: Range of q values to try
        criterion: 'aic' or 'bic'
        
    Returns:
        Tuple of (best_order, best_criterion_value)
    """
    best_order = (0, 0, 0)
    best_criterion = np.inf
    
    for p in p_range:
        for d in d_range:
            for q in q_range:
                try:
                    model = ARIMA(series, order=(p, d, q))
                    fitted = model.fit()
                    
                    if criterion == 'aic':
                        crit_value = fitted.aic
                    else:
                        crit_value = fitted.bic
                    
                    if crit_value < best_criterion:
                        best_criterion = crit_value
                        best_order = (p, d, q)
                        
                except Exception:
                    continue
    
    return best_order, best_criterion


def fit_arima(
    series: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1)
) -> Dict[str, any]:
    """
    Fit ARIMA model.
    
    Args:
        series: Time series data
        order: (p, d, q) order
        
    Returns:
        Dictionary with fitted model and summary statistics
    """
    model = ARIMA(series, order=order)
    fitted = model.fit()
    
    return {
        "model": fitted,
        "order": order,
        "aic": fitted.aic,
        "bic": fitted.bic,
        "residuals": fitted.resid,
        "fitted_values": fitted.fittedvalues
    }


def fit_sarima(
    series: pd.Series,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 12)
) -> Dict[str, any]:
    """
    Fit SARIMA model.
    
    Args:
        series: Time series data
        order: (p, d, q) order
        seasonal_order: (P, D, Q, s) seasonal order
        
    Returns:
        Dictionary with fitted model and summary statistics
    """
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order)
    fitted = model.fit(disp=False)
    
    return {
        "model": fitted,
        "order": order,
        "seasonal_order": seasonal_order,
        "aic": fitted.aic,
        "bic": fitted.bic,
        "residuals": fitted.resid,
        "fitted_values": fitted.fittedvalues
    }


def forecast(
    fitted_model,
    steps: int,
    confidence_level: float = 0.95
) -> Dict[str, np.ndarray]:
    """
    Generate forecasts from a fitted model.
    
    Args:
        fitted_model: Fitted ARIMA or SARIMA model
        steps: Number of steps to forecast
        confidence_level: Confidence level for intervals
        
    Returns:
        Dictionary with forecasts and confidence intervals
    """
    forecast_result = fitted_model.get_forecast(steps=steps)
    
    alpha = 1 - confidence_level
    conf_int = forecast_result.conf_int(alpha=alpha)
    
    return {
        "forecast": forecast_result.predicted_mean.values,
        "lower_bound": conf_int.iloc[:, 0].values,
        "upper_bound": conf_int.iloc[:, 1].values,
        "index": forecast_result.predicted_mean.index
    }


def cross_validate_timeseries(
    series: pd.Series,
    order: Tuple[int, int, int],
    n_splits: int = 5,
    test_size: int = None
) -> Dict[str, List[float]]:
    """
    Perform time series cross-validation.
    
    Args:
        series: Time series data
        order: ARIMA order
        n_splits: Number of CV splits
        test_size: Size of test set in each split
        
    Returns:
        Dictionary with metrics for each fold
    """
    from utils.metrics import calculate_timeseries_metrics
    
    if test_size is None:
        test_size = len(series) // (n_splits + 1)
    
    results = {"mae": [], "rmse": [], "mape": []}
    
    for i in range(n_splits):
        train_end = len(series) - test_size * (n_splits - i)
        test_end = train_end + test_size
        
        train = series.iloc[:train_end]
        test = series.iloc[train_end:test_end]
        
        if len(test) == 0:
            continue
        
        try:
            model = ARIMA(train, order=order)
            fitted = model.fit()
            predictions = fitted.forecast(steps=len(test))
            
            metrics = calculate_timeseries_metrics(test.values, predictions.values)
            
            results["mae"].append(metrics["mae"])
            results["rmse"].append(metrics["rmse"])
            results["mape"].append(metrics["mape"])
        except Exception:
            continue
    
    return results


def aggregate_to_timeseries(
    df,
    date_col: str,
    value_col: str,
    freq: str = 'D',
    agg_func: str = 'sum'
) -> pd.Series:
    """
    Aggregate transaction data to time series.
    
    Args:
        df: DataFrame with transactions
        date_col: Date column name
        value_col: Value column to aggregate
        freq: Frequency ('D' for daily, 'W' for weekly, 'M' for monthly)
        agg_func: Aggregation function ('sum', 'mean', 'count')
        
    Returns:
        Aggregated time series
    """
    # Convert to pandas if polars
    if hasattr(df, 'to_pandas'):
        df = df.to_pandas()
    
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col)
    
    if agg_func == 'sum':
        ts = df[value_col].resample(freq).sum()
    elif agg_func == 'mean':
        ts = df[value_col].resample(freq).mean()
    elif agg_func == 'count':
        ts = df[value_col].resample(freq).count()
    else:
        raise ValueError(f"Unknown aggregation function: {agg_func}")
    
    # Fill missing dates with 0 or forward fill
    ts = ts.fillna(0)
    
    return ts
