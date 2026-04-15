"""
Preprocessing and feature engineering utilities.
Contains functions for cleaning data and creating features using Polars.
"""

import polars as pl
import numpy as np
from typing import Tuple, List, Optional
from datetime import datetime, timedelta


def clean_amount(df: pl.DataFrame, amount_col: str = "amount") -> pl.DataFrame:
    """
    Clean the amount column by removing currency symbols and converting to float.
    
    Args:
        df: Input DataFrame
        amount_col: Name of the amount column
        
    Returns:
        DataFrame with cleaned amount column
    """
    return df.with_columns(
        pl.col(amount_col)
        .str.replace_all(r"[\$,]", "")
        .cast(pl.Float64)
        .alias(amount_col)
    )


def clean_credit_limit(df: pl.DataFrame, col: str = "credit_limit") -> pl.DataFrame:
    """
    Clean credit limit column.
    """
    return df.with_columns(
        pl.col(col)
        .str.replace_all(r"[\$,]", "")
        .cast(pl.Float64)
        .alias(col)
    )


def clean_income_columns(df: pl.DataFrame) -> pl.DataFrame:
    """
    Clean income-related columns in users data.
    """
    income_cols = ["per_capita_income", "yearly_income", "total_debt"]
    
    for col in income_cols:
        if col in df.columns:
            df = df.with_columns(
                pl.col(col)
                .str.replace_all(r"[\$,]", "")
                .cast(pl.Float64)
                .alias(col)
            )
    return df


def parse_date_column(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """
    Parse a date column to datetime.
    """
    return df.with_columns(
        pl.col(col).str.to_datetime().alias(col)
    )


def add_temporal_features(df: pl.DataFrame, date_col: str = "date") -> pl.DataFrame:
    """
    Add time-based features from a datetime column.
    
    Args:
        df: Input DataFrame
        date_col: Name of the date column
        
    Returns:
        DataFrame with additional temporal features
    """
    return df.with_columns([
        pl.col(date_col).dt.year().alias("year"),
        pl.col(date_col).dt.month().alias("month"),
        pl.col(date_col).dt.day().alias("day"),
        pl.col(date_col).dt.weekday().alias("day_of_week"),
        pl.col(date_col).dt.hour().alias("hour"),
        pl.col(date_col).dt.ordinal_day().alias("day_of_year"),
        (pl.col(date_col).dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
    ])


def calculate_rfm_features(
    df: pl.DataFrame,
    customer_col: str = "client_id",
    date_col: str = "date",
    amount_col: str = "amount",
    reference_date: Optional[datetime] = None
) -> pl.DataFrame:
    """
    Calculate RFM (Recency, Frequency, Monetary) features per customer.
    
    Args:
        df: Transaction DataFrame
        customer_col: Customer ID column
        date_col: Transaction date column
        amount_col: Transaction amount column
        reference_date: Reference date for recency calculation (default: max date in data)
        
    Returns:
        DataFrame with RFM features per customer
    """
    if reference_date is None:
        reference_date = df.select(pl.col(date_col).max()).item()
    
    rfm = df.group_by(customer_col).agg([
        # Recency: days since last transaction
        (pl.lit(reference_date) - pl.col(date_col).max()).dt.total_days().alias("recency"),
        
        # Frequency: number of transactions
        pl.count().alias("frequency"),
        
        # Monetary: total spend (only positive amounts)
        pl.col(amount_col).filter(pl.col(amount_col) > 0).sum().alias("monetary"),
        
        # Additional metrics
        pl.col(amount_col).filter(pl.col(amount_col) > 0).mean().alias("avg_transaction_value"),
        pl.col(amount_col).filter(pl.col(amount_col) > 0).std().alias("std_transaction_value"),
        pl.col(amount_col).filter(pl.col(amount_col) > 0).max().alias("max_transaction_value"),
    ])
    
    return rfm


def calculate_transaction_velocity(
    df: pl.DataFrame,
    customer_col: str = "client_id",
    date_col: str = "date"
) -> pl.DataFrame:
    """
    Calculate transaction velocity features per customer.
    
    Args:
        df: Transaction DataFrame
        customer_col: Customer ID column
        date_col: Transaction date column
        
    Returns:
        DataFrame with velocity features
    """
    # Sort by customer and date
    df_sorted = df.sort([customer_col, date_col])
    
    # Calculate time between transactions per customer
    velocity = df_sorted.group_by(customer_col).agg([
        # Average days between transactions
        (pl.col(date_col).diff().dt.total_days().mean()).alias("avg_days_between_txn"),
        
        # Std of days between transactions
        (pl.col(date_col).diff().dt.total_days().std()).alias("std_days_between_txn"),
        
        # Time span of activity
        ((pl.col(date_col).max() - pl.col(date_col).min()).dt.total_days()).alias("active_days"),
        
        # Transactions per month (approximate)
        (pl.count() / ((pl.col(date_col).max() - pl.col(date_col).min()).dt.total_days() / 30 + 1)).alias("txn_per_month"),
    ])
    
    return velocity


def calculate_behavioral_features(
    df: pl.DataFrame,
    customer_col: str = "client_id"
) -> pl.DataFrame:
    """
    Calculate behavioral features from transaction patterns.
    
    Args:
        df: Transaction DataFrame with temporal features
        customer_col: Customer ID column
        
    Returns:
        DataFrame with behavioral features
    """
    behavioral = df.group_by(customer_col).agg([
        # Preferred transaction hour (mode)
        pl.col("hour").mode().first().alias("preferred_hour"),
        
        # Weekend transaction ratio
        (pl.col("is_weekend").sum() / pl.count()).alias("weekend_ratio"),
        
        # Number of unique merchants
        pl.col("merchant_id").n_unique().alias("unique_merchants"),
        
        # Number of unique MCCs (merchant categories)
        pl.col("mcc").n_unique().alias("unique_mcc"),
        
        # Number of unique states
        pl.col("merchant_state").n_unique().alias("unique_states"),
        
        # Chip vs swipe usage
        (pl.col("use_chip") == "Chip Transaction").sum().alias("chip_transactions"),
        (pl.col("use_chip") == "Swipe Transaction").sum().alias("swipe_transactions"),
        (pl.col("use_chip") == "Online Transaction").sum().alias("online_transactions"),
        
        # Error transactions
        pl.col("errors").is_not_null().sum().alias("error_count"),
    ])
    
    # Calculate chip ratio
    behavioral = behavioral.with_columns(
        (pl.col("chip_transactions") / (pl.col("chip_transactions") + pl.col("swipe_transactions") + pl.col("online_transactions") + 1)).alias("chip_ratio"),
        (pl.col("online_transactions") / (pl.col("chip_transactions") + pl.col("swipe_transactions") + pl.col("online_transactions") + 1)).alias("online_ratio"),
    )
    
    return behavioral


def create_fraud_features(
    df: pl.DataFrame,
    customer_col: str = "client_id"
) -> pl.DataFrame:
    """
    Create features specifically useful for fraud detection.
    
    Args:
        df: Transaction DataFrame
        customer_col: Customer ID column
        
    Returns:
        DataFrame with fraud-relevant features
    """
    # First, calculate customer-level statistics
    customer_stats = df.group_by(customer_col).agg([
        pl.col("amount").mean().alias("customer_avg_amount"),
        pl.col("amount").std().alias("customer_std_amount"),
    ])
    
    # Join back to transactions
    df_with_stats = df.join(customer_stats, on=customer_col, how="left")
    
    # Calculate z-score of transaction amount
    df_with_stats = df_with_stats.with_columns([
        ((pl.col("amount") - pl.col("customer_avg_amount")) / (pl.col("customer_std_amount") + 0.01)).alias("amount_zscore"),
        
        # Is this a high amount transaction?
        (pl.col("amount") > pl.col("customer_avg_amount") + 2 * pl.col("customer_std_amount")).cast(pl.Int8).alias("is_high_amount"),
        
        # Negative amount (refund/chargeback)
        (pl.col("amount") < 0).cast(pl.Int8).alias("is_negative_amount"),
    ])
    
    return df_with_stats


def encode_categorical_features(
    df: pl.DataFrame,
    columns: List[str]
) -> Tuple[pl.DataFrame, dict]:
    """
    Label encode categorical columns.
    
    Args:
        df: Input DataFrame
        columns: List of columns to encode
        
    Returns:
        Tuple of (encoded DataFrame, encoding mappings)
    """
    encodings = {}
    
    for col in columns:
        if col in df.columns:
            unique_vals = df.select(pl.col(col).unique().sort()).to_series().to_list()
            encoding = {val: idx for idx, val in enumerate(unique_vals)}
            encodings[col] = encoding
            
            df = df.with_columns(
                pl.col(col).replace(encoding).alias(f"{col}_encoded")
            )
    
    return df, encodings


def scale_features(df: pl.DataFrame, columns: List[str]) -> Tuple[pl.DataFrame, dict]:
    """
    Standardize numeric features (z-score normalization).
    
    Args:
        df: Input DataFrame
        columns: Columns to scale
        
    Returns:
        Tuple of (scaled DataFrame, scaling parameters)
    """
    scaling_params = {}
    
    for col in columns:
        if col in df.columns:
            mean_val = df.select(pl.col(col).mean()).item()
            std_val = df.select(pl.col(col).std()).item()
            
            scaling_params[col] = {"mean": mean_val, "std": std_val}
            
            df = df.with_columns(
                ((pl.col(col) - mean_val) / (std_val + 1e-8)).alias(f"{col}_scaled")
            )
    
    return df, scaling_params
