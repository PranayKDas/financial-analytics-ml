# Financial Analytics & ML System

An end-to-end machine learning system for financial transaction analysis, including fraud detection, customer segmentation, lifetime value prediction, and volume forecasting.

## Project Overview

This project analyzes a large-scale financial transactions dataset (~13 million transactions) to build actionable business intelligence:

- **Fraud Detection**: Classify transactions as fraudulent or legitimate
- **Customer Segmentation**: Group customers based on behavior patterns
- **CLV Prediction**: Estimate customer lifetime value for prioritization
- **Time Series Forecasting**: Predict future transaction volumes

## Dataset

The system is built on the [Transactions Fraud Dataset](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets) from Kaggle:

- 13.3 million transactions
- 2,000 users
- 6,147 cards
- Transaction data from 2019-2020

## Project Structure

```
financial-analytics-ml/
├── data/
│   ├── raw/                  # Original CSV files
│   ├── processed/            # Cleaned parquet files
│   └── interim/              # Intermediate data
│
├── notebooks/
│   ├── 01_data_ingestion_polars.ipynb
│   ├── 02_eda_business_insights.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_fraud_detection_model.ipynb
│   ├── 05_customer_segmentation.ipynb
│   ├── 06_clv_prediction.ipynb
│   ├── 07_time_series_forecasting.ipynb
│   └── 08_model_evaluation_dashboard.ipynb
│
├── models/                   # Saved trained models
│   ├── fraud/
│   ├── segmentation/
│   ├── clv/
│   └── time_series/
│
├── dashboards/               # Streamlit app
│   ├── app.py
│   └── pages/
│
├── utils/                    # Reusable code
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── metrics.py
│   └── time_series.py
│
└── reports/
    └── figures/
```

## Key Features

### Data Processing
- Uses **Polars** for efficient large-scale data processing
- Lazy evaluation for memory optimization
- Parquet format for fast I/O

### Machine Learning Models

**Fraud Detection**
- Logistic Regression (baseline)
- Random Forest
- XGBoost (best performer)
- Handles class imbalance with SMOTE

**Customer Segmentation**
- K-Means clustering
- Hierarchical clustering
- RFM-based feature engineering

**CLV Prediction**
- Linear Regression
- Random Forest
- XGBoost
- Log-transformed target for skewed data

**Time Series Forecasting**
- ARIMA
- SARIMA with seasonal components
- Cross-validation for robustness

### Dashboard

Interactive Streamlit dashboard with:
- Model performance comparison
- Business insights visualization
- Fraud risk scoring
- Customer segment profiles
- Transaction forecasts

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/financial-analytics-ml.git
cd financial-analytics-ml
```

2. Create and activate virtual environment:
```bash
# Create venv
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

4. Register the kernel for Jupyter notebooks:
```bash
python -m ipykernel install --user --name=financial-analytics --display-name="Financial Analytics (venv)"
```

5. Download the dataset from Kaggle and place files in `data/raw/`:
   - transactions_data.csv
   - users_data.csv
   - cards_data.csv
   - mcc_codes.json
   - train_fraud_labels.json

## Usage

### Run Notebooks

Execute notebooks in order (01-08) using Jupyter:

```bash
jupyter notebook
```

Or run from command line:
```bash
jupyter nbconvert --execute notebooks/01_data_ingestion_polars.ipynb
```

### Run Dashboard

```bash
cd dashboards
streamlit run app.py
```

## Results Summary

| Task | Best Model | Key Metric |
|------|-----------|------------|
| Fraud Detection | XGBoost | ROC-AUC ~0.95 |
| Segmentation | K-Means | Silhouette ~0.4 |
| CLV Prediction | XGBoost | R² ~0.7 |
| Forecasting | SARIMA | MAPE <10% |

## Business Insights

1. **Fraud Patterns**: Cards on dark web show 15x higher fraud rate. Night transactions and chip-not-used are risk indicators.

2. **Customer Segments**: Five distinct groups identified - Champions (high value), Loyal, Big Spenders, At Risk, and New Customers.

3. **CLV Drivers**: Transaction frequency is the strongest predictor of lifetime value.

4. **Seasonal Trends**: Clear monthly patterns exist, useful for capacity planning and marketing timing.

## Tech Stack

- **Data Processing**: Polars, Pandas, NumPy
- **ML**: Scikit-learn, XGBoost, Imbalanced-learn
- **Time Series**: Statsmodels
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Dashboard**: Streamlit
- **Storage**: Parquet, Joblib

## Contributing

This is a portfolio project. Feel free to fork and adapt for your own use.

## License

MIT License
