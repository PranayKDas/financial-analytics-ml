"""
Data loading utilities using Polars for efficient data processing.
Handles both raw CSV files and processed parquet files.
"""

import polars as pl
import json
from pathlib import Path
from typing import Optional, Dict, Any


def load_transactions_lazy(file_path: Path) -> pl.LazyFrame:
    """
    Load transactions data as a LazyFrame for memory-efficient processing.
    
    Args:
        file_path: Path to the transactions CSV file
        
    Returns:
        Polars LazyFrame with transactions data
    """
    return pl.scan_csv(
        file_path,
        try_parse_dates=True,
        infer_schema_length=10000
    )


def load_transactions(file_path: Path, n_rows: Optional[int] = None) -> pl.DataFrame:
    """
    Load transactions data into memory.
    
    Args:
        file_path: Path to the transactions CSV
        n_rows: Optional limit on number of rows to load
        
    Returns:
        Polars DataFrame with transactions
    """
    if n_rows:
        return pl.read_csv(file_path, n_rows=n_rows, try_parse_dates=True)
    return pl.read_csv(file_path, try_parse_dates=True)


def load_users(file_path: Path) -> pl.DataFrame:
    """
    Load users data.
    
    Args:
        file_path: Path to users CSV
        
    Returns:
        Polars DataFrame with user information
    """
    return pl.read_csv(file_path)


def load_cards(file_path: Path) -> pl.DataFrame:
    """
    Load cards data.
    
    Args:
        file_path: Path to cards CSV
        
    Returns:
        Polars DataFrame with card information
    """
    return pl.read_csv(file_path)


def load_mcc_codes(file_path: Path) -> Dict[str, str]:
    """
    Load MCC codes mapping.
    
    Args:
        file_path: Path to MCC codes JSON
        
    Returns:
        Dictionary mapping MCC codes to descriptions
    """
    with open(file_path, 'r') as f:
        return json.load(f)


def load_fraud_labels(file_path: Path) -> Dict[str, str]:
    """
    Load fraud labels from JSON file.
    
    Args:
        file_path: Path to fraud labels JSON
        
    Returns:
        Dictionary mapping transaction IDs to fraud labels
    """
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data.get('target', data)


def load_parquet(file_path: Path) -> pl.DataFrame:
    """
    Load a parquet file.
    
    Args:
        file_path: Path to parquet file
        
    Returns:
        Polars DataFrame
    """
    return pl.read_parquet(file_path)


def load_parquet_lazy(file_path: Path) -> pl.LazyFrame:
    """
    Load a parquet file as LazyFrame.
    
    Args:
        file_path: Path to parquet file
        
    Returns:
        Polars LazyFrame
    """
    return pl.scan_parquet(file_path)


def save_parquet(df: pl.DataFrame, file_path: Path, compression: str = "zstd") -> None:
    """
    Save DataFrame to parquet format.
    
    Args:
        df: Polars DataFrame to save
        file_path: Output path
        compression: Compression algorithm (default: zstd for good compression/speed balance)
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(file_path, compression=compression)
    print(f"Saved {len(df):,} rows to {file_path}")


def polars_to_pandas(df: pl.DataFrame):
    """
    Convert Polars DataFrame to pandas.
    Use this when ML libraries require pandas input.
    
    Args:
        df: Polars DataFrame
        
    Returns:
        pandas DataFrame
    """
    return df.to_pandas()


def get_memory_usage(df: pl.DataFrame) -> str:
    """
    Get estimated memory usage of a Polars DataFrame.
    
    Args:
        df: Polars DataFrame
        
    Returns:
        Human-readable memory usage string
    """
    bytes_used = df.estimated_size()
    
    if bytes_used < 1024:
        return f"{bytes_used} B"
    elif bytes_used < 1024**2:
        return f"{bytes_used/1024:.2f} KB"
    elif bytes_used < 1024**3:
        return f"{bytes_used/1024**2:.2f} MB"
    else:
        return f"{bytes_used/1024**3:.2f} GB"
