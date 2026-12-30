import pandas as pd
import numpy as np
import logging

# Configure logger
logger = logging.getLogger(__name__)

def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw stock market data fetched from APIs or uploaded via files.
    - Handles missing values using forward-fill then backward-fill.
    - Ensures date columns are correctly parsed and sorted.
    - Ensures numeric values are properly cast.
    
    Parameters:
    df (pd.DataFrame): The raw DataFrame containing stock data.
    
    Returns:
    pd.DataFrame: Cleaned DataFrame.
    """
    logger.info("Starting stock data cleaning...")
    
    if df is None or df.empty:
        logger.error("Empty DataFrame passed to clean_stock_data.")
        raise ValueError("The provided stock DataFrame is empty.")
    
    # Copy DataFrame to avoid modifying in-place
    clean_df = df.copy()
    
    # Standardize column names (case-insensitive)
    clean_df.columns = [col.strip().capitalize() for col in clean_df.columns]
    
    # Handle Date column
    if 'Date' in clean_df.columns:
        clean_df['Date'] = pd.to_datetime(clean_df['Date'], utc=True).dt.tz_localize(None)
        clean_df = clean_df.sort_values(by='Date').reset_index(drop=True)
    elif clean_df.index.name == 'Date' or (isinstance(clean_df.index, pd.DatetimeIndex)):
        clean_df = clean_df.reset_index()
        clean_df['Date'] = pd.to_datetime(clean_df['Date'], utc=True).dt.tz_localize(None)
        clean_df = clean_df.sort_values(by='Date').reset_index(drop=True)
    else:
        logger.warning("No 'Date' column or Datetime index found in the stock data.")
        
    # Check for required columns
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    missing_cols = [col for col in required_cols if col not in clean_df.columns]
    if missing_cols:
        logger.error(f"Missing required columns in stock data: {missing_cols}")
        raise ValueError(f"Stock data is missing required columns: {missing_cols}")
        
    # Ensure numeric types
    for col in required_cols:
        clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce')
        
    # Handle missing values: Forward fill first (temporal propagation), then backward fill for any remaining values
    null_counts_before = clean_df[required_cols].isnull().sum().sum()
    if null_counts_before > 0:
        logger.warning(f"Found {null_counts_before} missing values. Performing imputation...")
        clean_df[required_cols] = clean_df[required_cols].ffill().bfill()
        null_counts_after = clean_df[required_cols].isnull().sum().sum()
        logger.info(f"Imputation completed. Missing values remaining: {null_counts_after}")
        
    # Drop rows that still have nulls in required columns (e.g. if everything is null)
    clean_df = clean_df.dropna(subset=required_cols)
    
    # Filter out logical outliers (e.g., negative stock prices or volume)
    clean_df = clean_df[clean_df['Close'] > 0]
    clean_df = clean_df[clean_df['Volume'] >= 0]
    
    logger.info(f"Stock data cleaning complete. Data size: {len(clean_df)} rows.")
    return clean_df
