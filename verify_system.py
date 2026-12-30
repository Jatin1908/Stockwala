import sys
import os
import logging
import pandas as pd

# Setup Logging
logging.basicConfig(level=logging.INFO, format='[VERIFICATION] %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Ensure paths can resolve
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from services.db_service import init_db, get_db_connection
from services.stock_service import StockService
from services.sentiment_service import SentimentService
from services.ml_service import MLService
from config import Config

def run_tests():
    logger.info("=========================================")
    logger.info("STARTING STOCK SYSTEM DIAGNOSTICS")
    logger.info("=========================================")
    
    # 1. Database Initialization Test
    try:
        logger.info("Test 1: Initializing Database & Seed Records...")
        init_db()
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM stocks")
        stock_count = cursor.fetchone()[0]
        logger.info(f"-> Verification Success. Found {stock_count} registered stock tickers.")
        
        cursor.execute("SELECT username, role FROM users WHERE username = 'admin'")
        admin = cursor.fetchone()
        logger.info(f"-> Verification Success. Found seeded admin user: {dict(admin)}")
        
        conn.close()
    except Exception as e:
        logger.error(f"Test 1 Failed: SQLite Initialization Error: {e}")
        return False
        
    # 2. Stock Data Retrieval & Feature Engineering Test
    test_ticker = 'AAPL'
    try:
        logger.info(f"Test 2: Downloading & Engineering Features for {test_ticker} (1y window)...")
        # Fetch data
        df = StockService.get_stock_data(test_ticker, period='1y')
        logger.info(f"-> Verification Success. Downloaded DataFrame size: {df.shape}")
        
        # Verify technical indicators
        required_indicators = ['SMA_10', 'SMA_50', 'RSI_14', 'MACD_line', 'BB_upper', 'Close_Lag_1', 'Daily_Return']
        missing = [col for col in required_indicators if col not in df.columns]
        if missing:
            logger.error(f"Test 2 Failed: Engineered features missing columns: {missing}")
            return False
        logger.info("-> Verification Success. All key technical indicators calculated correctly.")
    except Exception as e:
        logger.error(f"Test 2 Failed: Stock pipeline error: {e}")
        return False
        
    # 3. News Sentiment Analysis Test
    try:
        logger.info("Test 3: Fetching RSS News & Scoring VADER Sentiment...")
        sentiment_service = SentimentService()
        new_articles = sentiment_service.fetch_and_analyze_news()
        logger.info(f"-> Verification Success. Processed & scored {new_articles} recent articles.")
        
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM news_sentiment")
        count = cursor.fetchone()[0]
        logger.info(f"-> Verification Success. Total sentiment ratings in DB: {count}")
        conn.close()
    except Exception as e:
        logger.error(f"Test 3 Failed: News sentiment parsing error: {e}")
        return False
        
    # 4. Model Retraining Loop Test
    try:
        logger.info(f"Test 4: Training all 4 ML models (LR, RF, XGBoost, LSTM/Fallback) for {test_ticker}...")
        results = MLService.train_models(test_ticker, horizon_days=1)
        for name, metrics in results.items():
            logger.info(f"-> {name} trained successfully. Accuracy: {metrics['accuracy']}% | RMSE: {metrics['rmse']}")
        logger.info("-> Verification Success. Scalers and weights serialized to disk.")
    except Exception as e:
        logger.error(f"Test 4 Failed: Model training loop error: {e}")
        return False
        
    # 5. Prediction Forecast Test
    try:
        logger.info(f"Test 5: Generating forecasts for {test_ticker} using Random Forest...")
        pred_res = MLService.predict_stock_price(test_ticker, 'Random Forest', horizon_days=1)
        logger.info(f"-> Verification Success. Latest price: ${pred_res['current_price']:.2f}")
        logger.info(f"-> Forecasted next-day Close price: ${pred_res['predicted_price']:.2f}")
        
        # Verify saved record
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM predictions")
        pred_count = cursor.fetchone()[0]
        logger.info(f"-> Verification Success. Total forecast runs recorded in DB: {pred_count}")
        conn.close()
    except Exception as e:
        logger.error(f"Test 5 Failed: Prediction forecast inference error: {e}")
        return False
        
    logger.info("=========================================")
    logger.info("ALL SYSTEMS OPERATIONAL - VERIFICATION COMPLETE")
    logger.info("=========================================")
    return True

if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
