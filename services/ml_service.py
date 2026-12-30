import os
import re
import json
import datetime
import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

from config import Config
from services.stock_service import StockService
from services.db_service import get_db_connection
from models.linear_regression import LinearRegressionModel
from models.random_forest import RandomForestModel
from models.xgboost_model import XGBoostModel
from models.lstm_model import LSTMModel

# Configure logger
logger = logging.getLogger(__name__)

# Feature columns used for ML training
FEATURES = [
    'Open', 'High', 'Low', 'Close', 'Volume',
    'SMA_10', 'SMA_50', 'RSI_14',
    'MACD_line', 'MACD_signal', 'MACD_hist',
    'BB_upper', 'BB_middle', 'BB_lower',
    'Close_Lag_1', 'Close_Lag_5', 'Daily_Return'
]


class MLService:
    """
    Coordinates stock price ML model training, prediction, multi-model comparison,
    scaling, evaluation, and prediction history management.
    """

    @staticmethod
    def get_model_file_path(model_name: str, ticker: str, horizon_days: int) -> str:
        model_key = model_name.lower().replace(" ", "_")
        ticker = ticker.upper()
        if 'lstm' in model_key:
            from models.lstm_model import TENSORFLOW_AVAILABLE
            ext = 'h5' if TENSORFLOW_AVAILABLE else 'pkl'
        else:
            ext = 'pkl'
        return os.path.join(Config.TRAINED_MODELS_DIR, f"{model_key}_{ticker}_{horizon_days}d.{ext}")

    @staticmethod
    def get_scaler_file_path(ticker: str, horizon_days: int) -> str:
        return os.path.join(Config.TRAINED_MODELS_DIR, f"scaler_{ticker.upper()}_{horizon_days}d.pkl")

    @staticmethod
    def _load_model_wrapper(model_name: str, model_path: str):
        key = model_name.lower()
        if 'linear' in key:
            return LinearRegressionModel().load(model_path)
        elif 'random' in key:
            return RandomForestModel().load(model_path)
        elif 'xgb' in key:
            return XGBoostModel().load(model_path)
        elif 'lstm' in key:
            return LSTMModel().load(model_path)
        raise ValueError(f"Unknown model name: {model_name}")

    @staticmethod
    def train_models(ticker: str, horizon_days: int = 1) -> dict:
        """
        Loads dataset, performs chronological split, scales features,
        trains all 4 ML models, evaluates metrics, and persists artifacts to disk.
        """
        ticker = ticker.upper().strip()
        logger.info(f"Initiating training for {ticker} (Horizon: {horizon_days} days)")

        df = StockService.get_stock_data(ticker)
        if len(df) < 60:
            raise ValueError(f"Insufficient historical data ({len(df)} rows). Need at least 60 rows to train models.")

        df = df.copy()
        df['Target'] = df['Close'].shift(-horizon_days)
        train_val_df = df.iloc[:-horizon_days].copy().dropna(subset=FEATURES + ['Target'])

        if len(train_val_df) < 30:
            raise ValueError("Insufficient data left for training after shifting targets.")

        # Chronological 80/20 split to prevent temporal leakage
        split_idx = int(len(train_val_df) * 0.8)
        train_df = train_val_df.iloc[:split_idx]
        val_df = train_val_df.iloc[split_idx:]

        X_train_raw = train_df[FEATURES].values
        y_train = train_df['Target'].values
        X_val_raw = val_df[FEATURES].values
        y_val = val_df['Target'].values

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_val = scaler.transform(X_val_raw)

        scaler_path = MLService.get_scaler_file_path(ticker, horizon_days)
        joblib.dump(scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")

        results = {}
        models_dict = {
            'Linear Regression': LinearRegressionModel(),
            'Random Forest': RandomForestModel(),
            'XGBoost': XGBoostModel(),
            'LSTM': LSTMModel()
        }

        for name, model_instance in models_dict.items():
            start_time = datetime.datetime.now()
            status = "Success"
            err_msg = ""
            metrics = {}

            try:
                model_instance.train(X_train, y_train)
                y_pred = model_instance.predict(X_val)

                mse = float(mean_squared_error(y_val, y_pred))
                rmse = float(np.sqrt(mse))
                r2 = float(r2_score(y_val, y_pred))

                nonzero_mask = y_val != 0
                if np.any(nonzero_mask):
                    mape = float(np.mean(np.abs((y_val[nonzero_mask] - y_pred[nonzero_mask]) / y_val[nonzero_mask])) * 100)
                    accuracy = max(0.0, min(100.0, 100.0 - mape))
                else:
                    accuracy = 0.0

                metrics = {
                    'mse': round(mse, 4),
                    'rmse': round(rmse, 4),
                    'r2': round(r2, 4),
                    'accuracy': round(accuracy, 2)
                }

                model_path = MLService.get_model_file_path(name, ticker, horizon_days)
                model_instance.save(model_path)
                logger.info(f"Model {name} saved to {model_path}")

            except Exception as e:
                status = "Failed"
                err_msg = str(e)
                logger.error(f"Error training model {name} for {ticker}: {e}")
                metrics = {'mse': 0, 'rmse': 0, 'r2': 0, 'accuracy': 0}

            duration = (datetime.datetime.now() - start_time).total_seconds()
            MLService._log_model_training(
                model_name=name,
                action="Train",
                status=status,
                metrics=metrics,
                message=f"Trained ticker {ticker} for {horizon_days}d horizon in {duration:.2f}s. {err_msg}".strip()
            )

            if status == "Success":
                results[name] = metrics

        return results

    @staticmethod
    def predict_stock_price(ticker: str, model_name: str, horizon_days: int = 1, df: pd.DataFrame | None = None) -> dict:
        """
        Uses a pre-trained model and scaler to forecast the stock price at target horizon.
        """
        ticker = ticker.upper().strip()
        model_name_clean = model_name.strip()

        if df is None:
            df = StockService.get_stock_data(ticker)
        if df.empty:
            raise FileNotFoundError(f"No stock data available for {ticker}")

        scaler_path = MLService.get_scaler_file_path(ticker, horizon_days)
        model_path = MLService.get_model_file_path(model_name_clean, ticker, horizon_days)

        if not os.path.exists(scaler_path) or not os.path.exists(model_path):
            logger.warning(f"Model or scaler not found for {model_name_clean} on {ticker}. Training now...")
            MLService.train_models(ticker, horizon_days)

        if not os.path.exists(scaler_path) or not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model or scaler could not be resolved for {model_name_clean} on {ticker}")

        try:
            scaler = joblib.load(scaler_path)
            model_wrapper = MLService._load_model_wrapper(model_name_clean, model_path)
        except (TypeError, ValueError, AttributeError, EOFError) as load_err:
            logger.warning(f"Incompatible saved model for {model_name_clean} on {ticker} ({load_err}). Retraining...")
            MLService.train_models(ticker, horizon_days)
            scaler = joblib.load(scaler_path)
            model_wrapper = MLService._load_model_wrapper(model_name_clean, model_path)

        latest_row = df.tail(1)
        latest_features = latest_row[FEATURES].values
        scaled_features = scaler.transform(latest_features)

        predicted_price = float(model_wrapper.predict(scaled_features)[0])
        current_price = float(latest_row['Close'].iloc[0])
        price_change = predicted_price - current_price
        pct_change = (price_change / current_price) * 100 if current_price else 0.0

        today_date = pd.to_datetime(latest_row['Date'].iloc[0])
        target_date = today_date + datetime.timedelta(days=horizon_days)

        hist_df = df.tail(30).copy()
        hist_scaled = scaler.transform(hist_df[FEATURES].values)
        hist_preds = model_wrapper.predict(hist_scaled)

        historical_comparison = []
        for idx in range(len(hist_df)):
            historical_comparison.append({
                'date': pd.to_datetime(hist_df['Date'].iloc[idx]).strftime('%Y-%m-%d'),
                'actual': round(float(hist_df['Close'].iloc[idx]), 2),
                'predicted': round(float(hist_preds[idx]), 2),
            })

        MLService._record_prediction_in_db(
            ticker=ticker,
            model_name=model_name_clean,
            prediction_date=today_date.strftime('%Y-%m-%d'),
            target_date=target_date.strftime('%Y-%m-%d'),
            predicted_price=predicted_price,
            horizon_days=horizon_days
        )

        metrics_map = MLService.get_latest_model_metrics(ticker=ticker, horizon_days=horizon_days)
        model_metrics = metrics_map.get(model_name_clean)

        return {
            'ticker': ticker,
            'model_name': model_name_clean,
            'prediction_date': today_date.strftime('%Y-%m-%d'),
            'target_date': target_date.strftime('%Y-%m-%d'),
            'predicted_price': round(predicted_price, 2),
            'current_price': round(current_price, 2),
            'price_change': round(price_change, 2),
            'pct_change': round(pct_change, 2),
            'horizon_days': horizon_days,
            'metrics': model_metrics,
            'comparison': historical_comparison,
        }

    @staticmethod
    def compare_all_models(ticker: str, horizon_days: int = 1, df: pd.DataFrame | None = None) -> dict:
        """
        Runs all 4 ML models on the given ticker & horizon and returns a unified comparison
        with ensemble consensus, validation metrics, and overlaid 30-day history.
        """
        ticker = ticker.upper().strip()
        if df is None:
            df = StockService.get_stock_data(ticker)
        if df.empty:
            raise FileNotFoundError(f"No stock data available for {ticker}")

        scaler_path = MLService.get_scaler_file_path(ticker, horizon_days)
        missing_any = not os.path.exists(scaler_path) or any(
            not os.path.exists(MLService.get_model_file_path(m, ticker, horizon_days))
            for m in Config.SUPPORTED_MODELS
        )
        if missing_any:
            logger.info(f"Missing model(s) for {ticker} ({horizon_days}d). Training all models now...")
            MLService.train_models(ticker, horizon_days)

        def _load_all_artifacts():
            loaded_scaler = joblib.load(scaler_path)
            loaded_wrappers = {}
            for m_name in Config.SUPPORTED_MODELS:
                m_path = MLService.get_model_file_path(m_name, ticker, horizon_days)
                if os.path.exists(m_path):
                    loaded_wrappers[m_name] = MLService._load_model_wrapper(m_name, m_path)
            return loaded_scaler, loaded_wrappers

        try:
            scaler, model_wrappers = _load_all_artifacts()
        except (TypeError, ValueError, AttributeError, EOFError) as load_err:
            logger.warning(f"Incompatible saved model(s) for {ticker} ({horizon_days}d): {load_err}. Retraining...")
            MLService.train_models(ticker, horizon_days)
            scaler, model_wrappers = _load_all_artifacts()

        metrics_map = MLService.get_latest_model_metrics(ticker=ticker, horizon_days=horizon_days)

        latest_row = df.tail(1)
        latest_scaled = scaler.transform(latest_row[FEATURES].values)
        current_price = float(latest_row['Close'].iloc[0])
        today_date = pd.to_datetime(latest_row['Date'].iloc[0])
        target_date = today_date + datetime.timedelta(days=horizon_days)

        hist_df = df.tail(30).copy()
        hist_scaled = scaler.transform(hist_df[FEATURES].values)
        dates = [pd.to_datetime(d).strftime('%Y-%m-%d') for d in hist_df['Date']]
        actuals = [round(float(v), 2) for v in hist_df['Close']]

        models_output = []
        series_map = {}
        pred_values = []

        for model_name in Config.SUPPORTED_MODELS:
            wrapper = model_wrappers.get(model_name)
            if wrapper is None:
                continue
            pred_price = float(wrapper.predict(latest_scaled)[0])
            hist_preds = [round(float(v), 2) for v in wrapper.predict(hist_scaled)]
            delta = pred_price - current_price
            pct = (delta / current_price) * 100 if current_price else 0.0

            pred_values.append(pred_price)
            series_map[model_name] = hist_preds
            models_output.append({
                'model_name': model_name,
                'predicted_price': round(pred_price, 2),
                'price_change': round(delta, 2),
                'pct_change': round(pct, 2),
                'metrics': metrics_map.get(model_name),
            })

            MLService._record_prediction_in_db(
                ticker=ticker,
                model_name=model_name,
                prediction_date=today_date.strftime('%Y-%m-%d'),
                target_date=target_date.strftime('%Y-%m-%d'),
                predicted_price=pred_price,
                horizon_days=horizon_days
            )

        if not pred_values:
            raise RuntimeError(f"No models could generate forecasts for {ticker}.")

        ensemble_price = float(np.mean(pred_values))
        ensemble_delta = ensemble_price - current_price
        ensemble_pct = (ensemble_delta / current_price) * 100 if current_price else 0.0

        # Identify best model by validation accuracy (or lowest RMSE)
        scored = [m for m in models_output if m['metrics'] and m['metrics'].get('accuracy') is not None]
        best_model = max(scored, key=lambda x: x['metrics']['accuracy'])['model_name'] if scored else models_output[0]['model_name']

        return {
            'ticker': ticker,
            'model_name': 'All Models (Ensemble)',
            'is_compare': True,
            'prediction_date': today_date.strftime('%Y-%m-%d'),
            'target_date': target_date.strftime('%Y-%m-%d'),
            'predicted_price': round(ensemble_price, 2),
            'current_price': round(current_price, 2),
            'price_change': round(ensemble_delta, 2),
            'pct_change': round(ensemble_pct, 2),
            'horizon_days': horizon_days,
            'best_model': best_model,
            'models': models_output,
            'dates': dates,
            'actuals': actuals,
            'model_series': series_map,
        }

    @staticmethod
    def get_latest_model_metrics(ticker: str | None = None, horizon_days: int | None = None) -> dict:
        """
        Parses real training logs from model_logs to return the latest metrics per model.
        If ticker is given, prioritizes logs matching that ticker & horizon.
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT model_name, metrics, message, timestamp
            FROM model_logs
            WHERE action = 'Train' AND status = 'Success'
            ORDER BY id DESC
            """
        )
        rows = cursor.fetchall()
        conn.close()

        ticker_u = ticker.upper().strip() if ticker else None
        result = {}
        fallback = {}

        for r in rows:
            m_name = r['model_name']
            msg = r['message'] or ''
            try:
                metrics = json.loads(r['metrics']) if r['metrics'] else None
            except Exception:
                continue
            if not metrics:
                continue

            if m_name not in fallback:
                fallback[m_name] = {**metrics, 'timestamp': r['timestamp']}

            if ticker_u and f"Trained ticker {ticker_u} " in msg:
                if horizon_days is None or f"for {horizon_days}d horizon" in msg:
                    if m_name not in result:
                        result[m_name] = {**metrics, 'timestamp': r['timestamp']}

        if ticker_u:
            for k, v in fallback.items():
                result.setdefault(k, v)
            return result
        return fallback

    @staticmethod
    def get_average_model_metrics() -> dict:
        """
        Computes real aggregate average accuracy & RMSE across latest successful training logs.
        Returns None values when no logs exist (never returns dummy numbers).
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT model_name, metrics, message
            FROM model_logs
            WHERE action = 'Train' AND status = 'Success'
            ORDER BY id DESC
            """
        )
        rows = cursor.fetchall()
        conn.close()

        # Track latest metric per (model_name, ticker, horizon)
        latest_per_key = {}
        by_model = {}
        for r in rows:
            try:
                m = json.loads(r['metrics'])
            except Exception:
                continue
            if 'accuracy' not in m:
                continue
            msg = r['message'] or ''
            match = re.search(r'Trained ticker (\S+) for (\d+)d horizon', msg)
            key = (r['model_name'], match.group(1), match.group(2)) if match else (r['model_name'], msg, '')
            if key not in latest_per_key:
                latest_per_key[key] = m
                by_model.setdefault(r['model_name'], []).append(m)

        all_acc = [m['accuracy'] for m in latest_per_key.values()]
        model_avgs = {}
        for model_name, items in by_model.items():
            model_avgs[model_name] = {
                'accuracy': round(sum(i['accuracy'] for i in items) / len(items), 2),
                'rmse': round(sum(i.get('rmse', 0) for i in items) / len(items), 2),
                'r2': round(sum(i.get('r2', 0) for i in items) / len(items), 3),
                'runs': len(items),
            }

        return {
            'avg_accuracy': round(sum(all_acc) / len(all_acc), 2) if all_acc else None,
            'total_trained': len(latest_per_key),
            'by_model': model_avgs,
        }

    @staticmethod
    def _log_model_training(model_name: str, action: str, status: str, metrics: dict, message: str):
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO model_logs (model_name, action, status, metrics, message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (model_name, action, status, json.dumps(metrics), message)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to log model training: {e}")

    @staticmethod
    def _record_prediction_in_db(ticker: str, model_name: str, prediction_date: str, target_date: str, predicted_price: float, horizon_days: int):
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM stocks WHERE UPPER(ticker) = ?", (ticker,))
            stock_row = cursor.fetchone()
            if stock_row:
                stock_id = stock_row['id']
                cursor.execute(
                    """
                    SELECT id FROM predictions
                    WHERE stock_id = ? AND model_name = ? AND prediction_date = ? AND target_date = ? AND horizon_days = ?
                    """,
                    (stock_id, model_name, prediction_date, target_date, horizon_days)
                )
                existing = cursor.fetchone()
                if not existing:
                    cursor.execute(
                        """
                        INSERT INTO predictions (stock_id, model_name, prediction_date, target_date, predicted_price, horizon_days)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (stock_id, model_name, prediction_date, target_date, predicted_price, horizon_days)
                    )
                else:
                    cursor.execute(
                        "UPDATE predictions SET predicted_price = ?, created_at = CURRENT_TIMESTAMP WHERE id = ?",
                        (predicted_price, existing['id'])
                    )
                conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"Failed to record prediction in DB: {e}")

    @staticmethod
    def get_latest_predictions_summary(limit: int = 8) -> list:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT p.*, s.ticker, s.name
            FROM predictions p
            JOIN stocks s ON p.stock_id = s.id
            ORDER BY p.created_at DESC, p.id DESC
            LIMIT ?
            """,
            (limit,)
        )
        rows = cursor.fetchall()
        conn.close()
        return [dict(r) for r in rows]

    @staticmethod
    def get_prediction_history(ticker=None, model_name=None, horizon=None, search=None, limit=250) -> list:
        conn = get_db_connection()
        cursor = conn.cursor()
        clauses = []
        params = []

        if ticker:
            clauses.append("UPPER(s.ticker) = ?")
            params.append(ticker.upper().strip())
        if model_name:
            clauses.append("p.model_name = ?")
            params.append(model_name)
        if horizon:
            clauses.append("p.horizon_days = ?")
            params.append(int(horizon))
        if search:
            clauses.append("(LOWER(s.ticker) LIKE ? OR LOWER(s.name) LIKE ? OR LOWER(p.model_name) LIKE ?)")
            like = f"%{search.lower().strip()}%"
            params.extend([like, like, like])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT p.*, s.ticker, s.name
            FROM predictions p
            JOIN stocks s ON p.stock_id = s.id
            {where_sql}
            ORDER BY p.created_at DESC, p.id DESC
            LIMIT ?
        """
        params.append(limit)
        cursor.execute(sql, params)
        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return rows

    @staticmethod
    def delete_prediction(prediction_id: int) -> bool:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return deleted

    @staticmethod
    def get_model_logs(status: str | None = None, model_name: str | None = None, limit: int = 50) -> list:
        conn = get_db_connection()
        cursor = conn.cursor()
        clauses = []
        params = []
        if status and status in ('Success', 'Failed'):
            clauses.append("status = ?")
            params.append(status)
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM model_logs {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(limit)
        cursor.execute(sql, params)
        rows = [dict(r) for r in cursor.fetchall()]
        conn.close()
        return rows

    @staticmethod
    def clear_model_logs() -> int:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM model_logs")
        count = cursor.rowcount
        conn.commit()
        conn.close()
        return count

    @staticmethod
    def delete_stock_artifacts(ticker: str):
        """Removes cached CSV and trained model binaries for a deleted ticker."""
        ticker_u = ticker.upper().strip()
        csv_path = os.path.join(Config.DATASETS_DIR, f"{ticker_u}_data.csv")
        if os.path.exists(csv_path):
            try:
                os.remove(csv_path)
            except OSError as e:
                logger.warning(f"Failed removing {csv_path}: {e}")

        if os.path.isdir(Config.TRAINED_MODELS_DIR):
            suffix = f"_{ticker_u}_"
            for fname in os.listdir(Config.TRAINED_MODELS_DIR):
                if suffix in fname:
                    try:
                        os.remove(os.path.join(Config.TRAINED_MODELS_DIR, fname))
                    except OSError as e:
                        logger.warning(f"Failed removing {fname}: {e}")
