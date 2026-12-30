import os
import re
import time
import logging
import pandas as pd
# pyrefly: ignore [missing-import]
import yfinance as yf

from config import Config
from preprocessing.clean_data import clean_stock_data
from preprocessing.feature_engineering import prepare_ml_features
from services.db_service import get_db_connection

# Configure logger
logger = logging.getLogger(__name__)

# Cache TTL in seconds (30 minutes) to avoid redundant network downloads
CACHE_TTL_SECONDS = 1800
TICKER_RE = re.compile(r'^[A-Z0-9.\-^]{1,15}$')


def is_valid_ticker(ticker: str) -> bool:
    return bool(ticker and TICKER_RE.match(ticker.upper().strip()))


class StockService:
    """
    Handles fetching, preprocessing, caching, and technical indicator extraction
    for stock market data. Provides fallback to local datasets if network fails.
    """

    @staticmethod
    def _load_cached_csv(cache_path: str) -> pd.DataFrame | None:
        if not os.path.exists(cache_path):
            return None
        try:
            cached_df = pd.read_csv(cache_path)
            if 'Date' in cached_df.columns:
                cached_df['Date'] = pd.to_datetime(cached_df['Date'], utc=True).dt.tz_localize(None)
            return cached_df
        except Exception as e:
            logger.error(f"Failed to read cached file {cache_path}: {e}")
            return None

    @staticmethod
    def get_stock_data(ticker: str, period: str = '2y', force_refresh: bool = False) -> pd.DataFrame:
        """
        Downloads historical stock data, preprocesses it, and caches it to disk.
        If cache is fresh and sufficiently long, returns cached data without extra network calls.
        Never overwrites a larger historical cache with a shorter slice (e.g., period='5d').
        """
        ticker = ticker.upper().strip()
        if not is_valid_ticker(ticker):
            raise ValueError(f"Invalid ticker symbol: {ticker}")

        cache_path = os.path.join(Config.DATASETS_DIR, f"{ticker}_data.csv")
        logger.info(f"Requested data for stock '{ticker}' over period '{period}'")

        cached_df = StockService._load_cached_csv(cache_path)
        cache_is_fresh = (
            os.path.exists(cache_path)
            and (time.time() - os.path.getmtime(cache_path)) < CACHE_TTL_SECONDS
        )
        min_expected_rows = 5 if period == '5d' else 60
        if (
            not force_refresh
            and cache_is_fresh
            and cached_df is not None
            and len(cached_df) >= min_expected_rows
        ):
            logger.info(f"Returning fresh cached data for {ticker} ({len(cached_df)} rows).")
            return cached_df

        df = None
        download_success = False

        try:
            logger.info(f"Downloading live stock data for {ticker} via yfinance...")
            ticker_obj = yf.Ticker(ticker)
            df = ticker_obj.history(period=period)

            if df is not None and not df.empty:
                logger.info(f"Successfully downloaded {len(df)} rows of data for {ticker}.")
                download_success = True

                try:
                    info = ticker_obj.info or {}
                    name = info.get('longName') or info.get('shortName') or ticker
                    sector = info.get('sector') or 'Unknown'
                    StockService._register_stock_in_db(ticker, name, sector)
                except Exception as meta_err:
                    logger.warning(f"Could not update metadata for {ticker}: {meta_err}")
            else:
                logger.warning(f"yfinance returned empty DataFrame for {ticker}.")
        except Exception as e:
            logger.error(f"yfinance download failed for {ticker}: {e}")

        if download_success and df is not None:
            try:
                cleaned_df = clean_stock_data(df)
                featured_df = prepare_ml_features(cleaned_df)

                existing_len = len(cached_df) if cached_df is not None else 0
                if len(featured_df) >= existing_len or existing_len < 60 or force_refresh:
                    featured_df.to_csv(cache_path, index=False)
                    logger.info(f"Cached processed data to {cache_path} ({len(featured_df)} rows)")
                else:
                    logger.info(
                        f"Skipping cache overwrite for {ticker}: keeping existing {existing_len}-row cache "
                        f"instead of {len(featured_df)}-row '{period}' slice."
                    )
                return featured_df
            except Exception as e:
                logger.error(f"Failed to process downloaded data for {ticker}: {e}. Trying cache fallback.")

        if cached_df is not None and not cached_df.empty:
            logger.info(f"Loading cached stock data for {ticker} from {cache_path} ({len(cached_df)} rows)...")
            return cached_df

        raise FileNotFoundError(f"Could not retrieve stock data for {ticker} (Network failed and no cache found).")

    @staticmethod
    def add_stock_ticker(ticker: str) -> dict:
        """
        Validates a ticker via yfinance, downloads 2y history, caches CSV, and registers in SQLite.
        """
        ticker = ticker.upper().strip()
        if not is_valid_ticker(ticker):
            raise ValueError("Ticker must be 1–15 characters (letters, numbers, '.', '-', '^').")

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM stocks WHERE UPPER(ticker) = ?", (ticker,))
        existing = cursor.fetchone()
        conn.close()
        if existing:
            return dict(existing)

        df = StockService.get_stock_data(ticker, period='2y', force_refresh=True)
        if df.empty:
            raise ValueError(f"No historical market data found for ticker '{ticker}'.")

        # Ensure stock exists in DB even if yfinance .info failed
        StockService._register_stock_in_db(ticker, ticker, 'Unknown', overwrite=False)

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM stocks WHERE UPPER(ticker) = ?", (ticker,))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else {'ticker': ticker, 'name': ticker, 'sector': 'Unknown'}

    @staticmethod
    def extract_latest_price_details(df: pd.DataFrame) -> dict:
        """
        Extracts the latest available close, open, high, low, volume, and previous-close delta.
        """
        if df is not None and not df.empty:
            latest = df.iloc[-1]
            prev_close = float(df.iloc[-2]['Close']) if len(df) > 1 else float(latest['Open'])
            open_price = float(latest['Open'])
            close_price = float(latest['Close'])
            change = close_price - prev_close
            pct_change = (change / prev_close) * 100 if prev_close else 0.0
            date_val = latest['Date'] if 'Date' in df.columns else None
            date_str = pd.to_datetime(date_val).strftime('%Y-%m-%d') if date_val is not None else 'N/A'
            return {
                'date': date_str,
                'open': open_price,
                'high': float(latest['High']),
                'low': float(latest['Low']),
                'close': close_price,
                'prev_close': prev_close,
                'volume': int(latest['Volume']),
                'change': float(change),
                'pct_change': float(pct_change),
            }

        return {
            'date': 'N/A', 'open': 0.0, 'high': 0.0, 'low': 0.0,
            'close': 0.0, 'prev_close': 0.0, 'volume': 0, 'change': 0.0, 'pct_change': 0.0
        }

    @staticmethod
    def get_latest_price_details(ticker: str, df: pd.DataFrame | None = None) -> dict:
        try:
            if df is None:
                df = StockService.get_stock_data(ticker, period='2y')
            return StockService.extract_latest_price_details(df)
        except Exception as e:
            logger.error(f"Failed to get latest price details for {ticker}: {e}")
        return {
            'date': 'N/A', 'open': 0.0, 'high': 0.0, 'low': 0.0,
            'close': 0.0, 'prev_close': 0.0, 'volume': 0, 'change': 0.0, 'pct_change': 0.0
        }

    @staticmethod
    def get_stock_indicators_payload(df: pd.DataFrame, limit: int = 90) -> dict:
        """
        Extracts clean JSON-serializable historical prices & technical indicators for charts.
        """
        if df is None or df.empty:
            return {'dates': [], 'close': [], 'volume': [], 'latest_signals': {}}

        sub = df.tail(limit).copy()
        dates = [pd.to_datetime(d).strftime('%Y-%m-%d') for d in sub['Date']] if 'Date' in sub.columns else []

        def _series(col):
            if col not in sub.columns:
                return []
            return [round(float(v), 2) if pd.notna(v) else None for v in sub[col]]

        latest = sub.iloc[-1]
        rsi = float(latest.get('RSI_14', 50.0)) if pd.notna(latest.get('RSI_14', 50.0)) else 50.0
        macd = float(latest.get('MACD_line', 0.0)) if pd.notna(latest.get('MACD_line', 0.0)) else 0.0
        macd_sig = float(latest.get('MACD_signal', 0.0)) if pd.notna(latest.get('MACD_signal', 0.0)) else 0.0
        sma10 = float(latest.get('SMA_10', latest['Close']))
        sma50 = float(latest.get('SMA_50', latest['Close']))
        bb_up = float(latest.get('BB_upper', latest['Close']))
        bb_low = float(latest.get('BB_lower', latest['Close']))
        close = float(latest['Close'])

        if rsi >= 70:
            rsi_signal = ('Overbought', 'danger')
        elif rsi <= 30:
            rsi_signal = ('Oversold', 'success')
        else:
            rsi_signal = ('Neutral', 'secondary')

        macd_signal_lbl = ('Bullish', 'success') if macd >= macd_sig else ('Bearish', 'danger')
        trend_signal_lbl = ('Uptrend', 'success') if sma10 >= sma50 else ('Downtrend', 'danger')

        if close >= bb_up:
            bb_signal = ('Upper Band', 'warning')
        elif close <= bb_low:
            bb_signal = ('Lower Band', 'success')
        else:
            bb_signal = ('Inside Bands', 'secondary')

        # Compute 52w high/low from full df
        year_df = df.tail(252)
        high_52w = round(float(year_df['High'].max()), 2)
        low_52w = round(float(year_df['Low'].min()), 2)
        avg_vol = int(df.tail(20)['Volume'].mean())

        return {
            'dates': dates,
            'open': _series('Open'),
            'high': _series('High'),
            'low': _series('Low'),
            'close': _series('Close'),
            'volume': [int(v) if pd.notna(v) else 0 for v in sub['Volume']],
            'sma_10': _series('SMA_10'),
            'sma_50': _series('SMA_50'),
            'bb_upper': _series('BB_upper'),
            'bb_middle': _series('BB_middle'),
            'bb_lower': _series('BB_lower'),
            'rsi_14': _series('RSI_14'),
            'macd_line': _series('MACD_line'),
            'macd_signal': _series('MACD_signal'),
            'macd_hist': _series('MACD_hist'),
            'daily_return': _series('Daily_Return'),
            'latest_signals': {
                'rsi': round(rsi, 2),
                'rsi_label': rsi_signal[0],
                'rsi_badge': rsi_signal[1],
                'macd': round(macd, 3),
                'macd_sig_val': round(macd_sig, 3),
                'macd_label': macd_signal_lbl[0],
                'macd_badge': macd_signal_lbl[1],
                'sma_10': round(sma10, 2),
                'sma_50': round(sma50, 2),
                'trend_label': trend_signal_lbl[0],
                'trend_badge': trend_signal_lbl[1],
                'bb_upper': round(bb_up, 2),
                'bb_lower': round(bb_low, 2),
                'bb_label': bb_signal[0],
                'bb_badge': bb_signal[1],
                'high_52w': high_52w,
                'low_52w': low_52w,
                'avg_volume': avg_vol,
                'daily_return': round(float(latest.get('Daily_Return', 0.0)), 2),
            }
        }

    @staticmethod
    def get_normalized_performance(tickers: list, days: int = 30) -> dict:
        """
        Builds normalized % return series (base 0%) from cached CSVs for Dashboard comparison chart.
        """
        series = []
        common_dates = []
        for t in tickers[:6]:
            cache_path = os.path.join(Config.DATASETS_DIR, f"{t}_data.csv")
            df = StockService._load_cached_csv(cache_path)
            if df is None or len(df) < 5:
                continue
            sub = df.tail(days).copy()
            base = float(sub['Close'].iloc[0])
            if base == 0:
                continue
            pct = [round(((float(v) - base) / base) * 100, 2) for v in sub['Close']]
            dates = [pd.to_datetime(d).strftime('%Y-%m-%d') for d in sub['Date']]
            if len(dates) > len(common_dates):
                common_dates = dates
            series.append({'ticker': t, 'data': pct})
        return {'dates': common_dates, 'series': series}

    @staticmethod
    def _register_stock_in_db(ticker: str, name: str, sector: str, overwrite: bool = True):
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM stocks WHERE UPPER(ticker) = ?", (ticker,))
            row = cursor.fetchone()
            if not row:
                cursor.execute(
                    "INSERT INTO stocks (ticker, name, sector) VALUES (?, ?, ?)",
                    (ticker, name, sector)
                )
                logger.info(f"Registered stock {ticker} in DB.")
            elif overwrite:
                cursor.execute(
                    "UPDATE stocks SET name = ?, sector = ? WHERE UPPER(ticker) = ?",
                    (name, sector, ticker)
                )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Error registering stock {ticker} in DB: {e}")

    @staticmethod
    def get_all_registered_stocks(search: str | None = None, sector: str | None = None) -> list:
        conn = get_db_connection()
        cursor = conn.cursor()

        clauses = []
        params = []
        if search:
            clauses.append("(LOWER(ticker) LIKE ? OR LOWER(name) LIKE ? OR LOWER(COALESCE(sector, '')) LIKE ?)")
            like = f"%{search.lower().strip()}%"
            params.extend([like, like, like])
        if sector:
            clauses.append("sector = ?")
            params.append(sector)

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        cursor.execute(f"SELECT * FROM stocks {where_sql} ORDER BY ticker ASC", params)
        rows = cursor.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    @staticmethod
    def get_distinct_sectors() -> list:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT DISTINCT sector FROM stocks WHERE sector IS NOT NULL AND sector != '' ORDER BY sector ASC")
        sectors = [r['sector'] for r in cursor.fetchall()]
        conn.close()
        return sectors
