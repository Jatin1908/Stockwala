import os
import sqlite3
import logging
import pandas as pd
from werkzeug.security import generate_password_hash
from config import Config

# Configure logger
logger = logging.getLogger(__name__)


def get_db_connection():
    """
    Establishes a connection to the SQLite database with WAL mode and timeout.
    Configures row factory to return dict-like objects.
    """
    conn = sqlite3.connect(Config.DATABASE_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def _ensure_column(cursor, table: str, column: str, definition: str):
    """Safely adds a column to an existing SQLite table without losing records."""
    cursor.execute(f"PRAGMA table_info({table})")
    existing = {row['name'] for row in cursor.fetchall()}
    if column not in existing:
        cursor.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        logger.info(f"Migrated table '{table}': added column '{column}'.")


def init_db():
    """
    Creates tables if they do not exist, runs safe migrations, and seeds initial data.
    Preserves all existing records.
    """
    logger.info("Initializing database...")
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Users table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'user',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 2. Stocks table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS stocks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ticker TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        sector TEXT,
        added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 3. Predictions table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        stock_id INTEGER NOT NULL,
        model_name TEXT NOT NULL,
        prediction_date DATE NOT NULL,
        target_date DATE NOT NULL,
        predicted_price REAL NOT NULL,
        actual_price REAL,
        horizon_days INTEGER NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (stock_id) REFERENCES stocks(id) ON DELETE CASCADE
    );
    """)

    # 4. News Sentiment table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS news_sentiment (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        stock_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        summary TEXT,
        source TEXT,
        published_at TIMESTAMP,
        sentiment_score REAL NOT NULL,
        sentiment_label TEXT NOT NULL,
        url TEXT,
        FOREIGN KEY (stock_id) REFERENCES stocks(id) ON DELETE CASCADE
    );
    """)

    # 5. Model Logs table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS model_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name TEXT NOT NULL,
        action TEXT NOT NULL,
        status TEXT NOT NULL,
        metrics TEXT,
        message TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """)

    # 6. User Preferences table (new, non-destructive)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user_preferences (
        user_id INTEGER PRIMARY KEY,
        default_ticker TEXT NOT NULL DEFAULT 'AAPL',
        default_model TEXT NOT NULL DEFAULT 'Random Forest',
        default_horizon INTEGER NOT NULL DEFAULT 1,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
    """)

    # Safe migrations for pre-existing databases
    _ensure_column(cursor, 'news_sentiment', 'url', 'TEXT')

    # Helpful indexes for faster lookups and filtering
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_predictions_stock ON predictions(stock_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_predictions_target ON predictions(target_date);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_news_stock_pub ON news_sentiment(stock_id, published_at DESC);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_model_logs_ts ON model_logs(timestamp DESC);")

    conn.commit()
    logger.info("Tables created or verified.")

    # Seed default tickers (only when missing)
    for ticker, name in Config.DEFAULT_TICKERS.items():
        cursor.execute("SELECT id FROM stocks WHERE ticker = ?", (ticker,))
        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO stocks (ticker, name, sector) VALUES (?, ?, ?)",
                (ticker, name, 'Technology')
            )
            logger.info(f"Seeded default ticker: {ticker}")

    # Seed default Admin user (only when missing)
    default_admin_user = os.environ.get('DEFAULT_ADMIN_USERNAME', 'admin')
    default_admin_email = os.environ.get('DEFAULT_ADMIN_EMAIL', 'admin@stockpred.com')
    default_admin_pass = os.environ.get('DEFAULT_ADMIN_PASSWORD', 'admin')
    cursor.execute("SELECT id FROM users WHERE username = ?", (default_admin_user,))
    if not cursor.fetchone():
        admin_pass = generate_password_hash(default_admin_pass)
        cursor.execute(
            "INSERT INTO users (username, email, password_hash, role) VALUES (?, ?, ?, ?)",
            (default_admin_user, default_admin_email, admin_pass, 'admin')
        )
        logger.info(f"Seeded default admin user ({default_admin_user})")

    conn.commit()
    conn.close()
    logger.info("Database initialization complete.")


def get_user_preferences(user_id: int) -> dict:
    """Fetches saved forecasting preferences for a user with safe defaults."""
    defaults = {
        'default_ticker': 'AAPL',
        'default_model': 'Random Forest',
        'default_horizon': 1,
    }
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT default_ticker, default_model, default_horizon FROM user_preferences WHERE user_id = ?",
        (user_id,)
    )
    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            'default_ticker': row['default_ticker'] or 'AAPL',
            'default_model': row['default_model'] or 'Random Forest',
            'default_horizon': int(row['default_horizon'] or 1),
        }
    return defaults


def save_user_preferences(user_id: int, default_ticker: str, default_model: str, default_horizon: int):
    """Upserts a user's forecasting preferences."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO user_preferences (user_id, default_ticker, default_model, default_horizon, updated_at)
        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(user_id) DO UPDATE SET
            default_ticker = excluded.default_ticker,
            default_model = excluded.default_model,
            default_horizon = excluded.default_horizon,
            updated_at = CURRENT_TIMESTAMP
        """,
        (user_id, default_ticker.upper(), default_model, int(default_horizon))
    )
    conn.commit()
    conn.close()


def reconcile_actual_prices() -> int:
    """
    Backfills predictions.actual_price using cached historical market data
    wherever the target_date (or next available trading day) has passed.
    Returns count of updated prediction rows.
    """
    updated = 0
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT p.id, p.target_date, s.ticker
        FROM predictions p
        JOIN stocks s ON p.stock_id = s.id
        WHERE p.actual_price IS NULL
        """
    )
    pending = cursor.fetchall()
    if not pending:
        conn.close()
        return 0

    price_maps = {}
    for row in pending:
        ticker = row['ticker'].upper()
        if ticker not in price_maps:
            cache_path = os.path.join(Config.DATASETS_DIR, f"{ticker}_data.csv")
            if os.path.exists(cache_path):
                try:
                    df = pd.read_csv(cache_path)
                    if 'Date' in df.columns and 'Close' in df.columns:
                        df['DateStr'] = pd.to_datetime(df['Date'], utc=True).dt.tz_localize(None).dt.strftime('%Y-%m-%d')
                        price_maps[ticker] = dict(zip(df['DateStr'], df['Close'].astype(float)))
                    else:
                        price_maps[ticker] = {}
                except Exception as e:
                    logger.warning(f"Failed loading cache for reconciliation ({ticker}): {e}")
                    price_maps[ticker] = {}
            else:
                price_maps[ticker] = {}

        t_map = price_maps[ticker]
        target_str = str(row['target_date'])[:10]
        actual_val = t_map.get(target_str)
        if actual_val is None and t_map:
            # If target falls on a weekend/holiday, use the first trading day within +3 days
            try:
                t_dt = pd.to_datetime(target_str)
                for offset in range(1, 4):
                    candidate = (t_dt + pd.Timedelta(days=offset)).strftime('%Y-%m-%d')
                    if candidate in t_map:
                        actual_val = t_map[candidate]
                        break
            except Exception:
                pass

        if actual_val is not None:
            cursor.execute(
                "UPDATE predictions SET actual_price = ? WHERE id = ?",
                (round(float(actual_val), 4), row['id'])
            )
            updated += 1

    if updated:
        conn.commit()
    conn.close()
    logger.info(f"Reconciled actual_price for {updated} prediction records.")
    return updated
