import pandas as pd
import numpy as np
import logging

# Configure logger
logger = logging.getLogger(__name__)

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes technical stock indicators using the 'Close' price column:
    - SMA (10, 50 days)
    - RSI (14 days)
    - MACD (Line, Signal, Histogram)
    - Bollinger Bands (20 days, 2 standard deviations)
    
    Parameters:
    df (pd.DataFrame): Cleaned stock price DataFrame.
    
    Returns:
    pd.DataFrame: DataFrame containing engineered technical indicators.
    """
    logger.info("Computing technical indicators...")
    
    if df is None or df.empty:
        logger.error("Empty DataFrame passed to add_technical_indicators.")
        raise ValueError("DataFrame cannot be empty.")
        
    res = df.copy()
    
    # Simple Moving Averages
    res['SMA_10'] = res['Close'].rolling(window=10, min_periods=1).mean()
    res['SMA_50'] = res['Close'].rolling(window=50, min_periods=1).mean()
    
    # Relative Strength Index (RSI - 14)
    delta = res['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -1 * delta.clip(upper=0)
    
    # Simple moving average of gains/losses
    avg_gain = gain.rolling(window=14, min_periods=1).mean()
    avg_loss = loss.rolling(window=14, min_periods=1).mean()
    
    rs = avg_gain / (avg_loss + 1e-9)
    res['RSI_14'] = 100 - (100 / (1.0 + rs))
    # Replace initial NaNs with default middle RSI
    res['RSI_14'] = res['RSI_14'].fillna(50.0)
    
    # MACD (12, 26, 9)
    ema_12 = res['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = res['Close'].ewm(span=26, adjust=False).mean()
    res['MACD_line'] = ema_12 - ema_26
    res['MACD_signal'] = res['MACD_line'].ewm(span=9, adjust=False).mean()
    res['MACD_hist'] = res['MACD_line'] - res['MACD_signal']
    
    # Bollinger Bands (20-day SMA, 2 standard deviations)
    res['BB_middle'] = res['Close'].rolling(window=20, min_periods=1).mean()
    bb_std = res['Close'].rolling(window=20, min_periods=1).std()
    
    res['BB_upper'] = res['BB_middle'] + (2 * bb_std)
    res['BB_lower'] = res['BB_middle'] - (2 * bb_std)
    
    # Fill initial NaNs for Bollinger Bands standard deviation (usually the first row std is NaN)
    res['BB_upper'] = res['BB_upper'].fillna(res['Close'])
    res['BB_lower'] = res['BB_lower'].fillna(res['Close'])
    
    logger.info("Technical indicators computation completed successfully.")
    return res

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes lag features and percentage daily returns:
    - Close_Lag_1 (yesterday's close price)
    - Close_Lag_5 (close price 5 trading days ago)
    - Daily_Return (percentage price change)
    
    Parameters:
    df (pd.DataFrame): Stock DataFrame.
    
    Returns:
    pd.DataFrame: DataFrame with lag features added.
    """
    logger.info("Computing lag features...")
    res = df.copy()
    
    # Lag features
    res['Close_Lag_1'] = res['Close'].shift(1)
    res['Close_Lag_5'] = res['Close'].shift(5)
    
    # Daily return percentage
    res['Daily_Return'] = res['Close'].pct_change() * 100
    
    # Fill missing values created by shifting with the earliest available value (or Close if series is too short)
    res['Close_Lag_1'] = res['Close_Lag_1'].bfill().fillna(res['Close'])
    res['Close_Lag_5'] = res['Close_Lag_5'].bfill().fillna(res['Close'])
    res['Daily_Return'] = res['Daily_Return'].fillna(0.0)
    
    logger.info("Lag features computation completed successfully.")
    return res

def prepare_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combines cleaning, technical indicators, and lag features to form a full pipeline.
    
    Parameters:
    df (pd.DataFrame): Raw stock DataFrame.
    
    Returns:
    pd.DataFrame: Fully engineered features DataFrame.
    """
    # Technical Indicators
    df_indicators = add_technical_indicators(df)
    
    # Lag Features
    df_lags = add_lag_features(df_indicators)
    
    return df_lags
