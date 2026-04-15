"""
Configuration file for the Financial Analytics ML project.
Contains paths, constants, and settings used across notebooks.
"""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

# Model paths
MODELS_DIR = PROJECT_ROOT / "models"
FRAUD_MODELS_DIR = MODELS_DIR / "fraud"
SEGMENTATION_MODELS_DIR = MODELS_DIR / "segmentation"
CLV_MODELS_DIR = MODELS_DIR / "clv"
PREPROCESSING_DIR = MODELS_DIR / "preprocessing"
TIME_SERIES_MODELS_DIR = MODELS_DIR / "time_series"

# Reports
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Aliases for convenience (used in some notebooks)
FRAUD_MODEL_PATH = FRAUD_MODELS_DIR
SEGMENTATION_MODEL_PATH = SEGMENTATION_MODELS_DIR
CLV_MODEL_PATH = CLV_MODELS_DIR
TIME_SERIES_MODEL_PATH = TIME_SERIES_MODELS_DIR
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR
FIGURES_PATH = FIGURES_DIR
MODELS_PATH = MODELS_DIR
RANDOM_STATE = 42  # Alias for RANDOM_SEED

# Raw data files
TRANSACTIONS_FILE = RAW_DATA_DIR / "transactions_data.csv"
USERS_FILE = RAW_DATA_DIR / "users_data.csv"
CARDS_FILE = RAW_DATA_DIR / "cards_data.csv"
MCC_CODES_FILE = RAW_DATA_DIR / "mcc_codes.json"
FRAUD_LABELS_FILE = RAW_DATA_DIR / "train_fraud_labels.json"

# Processed data files
TRANSACTIONS_PARQUET = PROCESSED_DATA_DIR / "transactions_clean.parquet"
USERS_PARQUET = PROCESSED_DATA_DIR / "users_clean.parquet"
CARDS_PARQUET = PROCESSED_DATA_DIR / "cards_clean.parquet"
FEATURES_PARQUET = PROCESSED_DATA_DIR / "features.parquet"
CLV_FEATURES_PARQUET = PROCESSED_DATA_DIR / "clv_features.parquet"

# Random seed for reproducibility
RANDOM_SEED = 42

# Model training settings
TEST_SIZE = 0.2
CV_FOLDS = 5

# Feature engineering settings
RFM_RECENCY_DAYS = 365
CLV_OBSERVATION_PERIOD = 365  # days

# Fraud detection thresholds
FRAUD_PROBABILITY_THRESHOLD = 0.5
HIGH_RISK_THRESHOLD = 0.7

# Clustering settings
MAX_CLUSTERS = 10
MIN_CLUSTERS = 2

# Time series settings
FORECAST_PERIODS = 30  # days to forecast

# Dashboard settings
DASHBOARD_TITLE = "Financial Analytics Dashboard"

def ensure_directories():
    """Create all necessary directories if they don't exist."""
    dirs = [
        RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR,
        FRAUD_MODELS_DIR, SEGMENTATION_MODELS_DIR, CLV_MODELS_DIR, 
        PREPROCESSING_DIR, TIME_SERIES_MODELS_DIR, FIGURES_DIR
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    ensure_directories()
    print("All directories created successfully.")
