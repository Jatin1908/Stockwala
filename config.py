import os
import secrets
from datetime import timedelta


def _load_dotenv(dotenv_path: str) -> None:
    """Lightweight .env loader so environment variables work without extra dependencies."""
    if not os.path.isfile(dotenv_path):
        return
    try:
        with open(dotenv_path, 'r', encoding='utf-8') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith('#') or '=' not in line:
                    continue
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    except OSError:
        pass


_BASE_DIR = os.path.abspath(os.path.dirname(__file__))
_load_dotenv(os.path.join(_BASE_DIR, '.env'))


class Config:
    """
    Configuration settings for the AI-Powered Stock Price Prediction System.
    Stores secret keys, database URIs, directories, default tickers, and news feeds.
    """
    # Security & Sessions (reads SECRET_KEY from environment; falls back to an ephemeral key)
    SECRET_KEY = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = 'Lax'
    PERMANENT_SESSION_LIFETIME = timedelta(days=7)
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max CSV upload size
    DEBUG = os.environ.get('FLASK_DEBUG', '0') == '1'

    # Paths
    BASE_DIR = _BASE_DIR
    DATABASE_PATH = os.environ.get('DATABASE_PATH') or os.path.join(BASE_DIR, 'database.db')

    # ML & Data directories
    DATASETS_DIR = os.path.join(BASE_DIR, 'datasets')
    TRAINED_MODELS_DIR = os.path.join(BASE_DIR, 'trained_models')

    # Create directories if they don't exist
    for directory in [DATASETS_DIR, TRAINED_MODELS_DIR]:
        os.makedirs(directory, exist_ok=True)

    # Default Stocks
    DEFAULT_TICKERS = {
        'AAPL': 'Apple Inc.',
        'MSFT': 'Microsoft Corporation',
        'GOOGL': 'Alphabet Inc.',
        'AMZN': 'Amazon.com Inc.',
        'TSLA': 'Tesla Inc.'
    }

    # Supported ML Models
    SUPPORTED_MODELS = [
        'Linear Regression',
        'Random Forest',
        'XGBoost',
        'LSTM'
    ]

    # Supported Forecast Horizons (days)
    SUPPORTED_HORIZONS = [1, 7, 30]

    # RSS Feeds for Financial News Sentiment Analysis
    NEWS_FEEDS = [
        'https://feeds.finance.yahoo.com/rss/2.0/headline?s=AAPL,MSFT,GOOGL,AMZN,TSLA&region=US&lang=en-US',
        'https://news.google.com/rss/search?q=stock+market+finance&hl=en-US&gl=US&ceid=US:en'
    ]

    # Application Logging
    LOG_FILE = os.environ.get('LOG_FILE') or os.path.join(BASE_DIR, 'app.log')
