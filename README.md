# Stockwala — AI-Powered Stock Price Prediction & Sentiment Analytics Platform

Stockwala is a full-stack Flask web application that combines **multi-model machine learning forecasting**, **technical indicator analysis**, and **financial news sentiment scoring** into an interactive analytics dashboard.

---

## Problem Statement

Retail investors and learners often struggle to evaluate stock trends because market data, technical indicators, price forecasting models, and news sentiment live in disconnected tools. **Stockwala** unifies historical market data ingestion, automated technical feature engineering, 4-model ML/DL price forecasting, and RSS news sentiment analysis into a single self-hosted web platform with user authentication, role-based admin controls, and exportable reports.

---

## Main Features

- **Multi-Model Price Forecasting**
  - Supports **Linear Regression**, **Random Forest**, **XGBoost**, and **LSTM** (with automatic scikit-learn `MLPRegressor` fallback when TensorFlow is unavailable, e.g., on Python 3.13+).
  - Supports **1-day**, **7-day**, and **30-day** forecast horizons.
  - **All-Models Ensemble Comparison** mode computes an ensemble consensus alongside per-model validation metrics (`Accuracy`, `RMSE`, `R²`, `MSE`) and 30-day overlaid history.
- **Technical Indicator Engine**
  - Automatically computes `SMA_10`, `SMA_50`, `RSI_14`, `MACD_line`, `MACD_signal`, `MACD_hist`, Bollinger Bands (`BB_upper`, `BB_middle`, `BB_lower`), lag features (`Close_Lag_1`, `Close_Lag_5`), and `Daily_Return`.
  - Surfaces real-time signal badges (Overbought/Oversold, Bullish/Bearish MACD, Uptrend/Downtrend, Bollinger Band position, 52-week high/low).
- **Financial News Sentiment Analysis**
  - Polls Yahoo Finance and Google News RSS feeds (`feedparser`) with timeout protection.
  - Scores headlines and summaries using **NLTK VADER** (with optional FinBERT `transformers` support in `SentimentAnalyzer`) and maps articles to tracked tickers.
- **Interactive Analytics Dashboard & Stock Detail Views**
  - Normalized 30-day watchlist comparison, model accuracy breakdown, sentiment distribution, and searchable watchlist.
  - Dedicated `/stocks/<ticker>` pages with selectable chart ranges (`30`, `90`, `180`, `252`, `504` days).
- **Prediction History & Actual Price Reconciliation**
  - Searchable/filterable prediction log (`/history`) with automated `actual_price` backfilling (`reconcile_actual_prices`) from cached market data.
- **Export & Reporting**
  - Downloadable **CSV** prediction exports (`/predictions/export/csv`).
  - Formatted **PDF** stock analysis reports (`/predictions/export/pdf`) generated with ReportLab.
- **Authentication, Preferences & Admin Control Center**
  - Session-based authentication via **Flask-Login**, CSRF token protection on all mutating requests, and security headers.
  - Per-user default ticker, model, and horizon preferences (`/settings`).
  - Admin panel (`/admin`) for single/bulk model retraining, custom CSV dataset upload, stock CRUD, user role management, and training log inspection.
- **REST API Endpoints**
  - `/api/health`, `/api/stocks`, `/api/stocks/<ticker>/history`, `/api/predictions`, `/api/sentiment`, and `/api/dashboard/metrics`.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend** | Python 3.13, Flask 3.1, Flask-Login, Werkzeug |
| **Database** | SQLite (WAL mode, foreign keys, indexed tables) |
| **Data & ML** | Pandas, NumPy, Scikit-learn, XGBoost, Joblib, TensorFlow/Keras (optional LSTM) |
| **NLP / Sentiment** | NLTK (VADER), Feedparser, BeautifulSoup4 / HTML cleaning |
| **Market Data & Reports** | yfinance, ReportLab, Matplotlib, Seaborn |
| **Frontend** | HTML5, CSS3, JavaScript, Jinja2 Templates |

---

## Project Architecture

```mermaid
flowchart TD
    U[User Browser] -->|HTTP / CSRF Protected Forms| F[Flask App Factory - app.py]
    F --> BP_Auth[routes/auth.py]
    F --> BP_Dash[routes/dashboard.py]
    F --> BP_Pred[routes/predictions.py]
    F --> BP_Stock[routes/stocks.py]
    F --> BP_Hist[routes/history.py]
    F --> BP_Sent[routes/sentiment.py]
    F --> BP_Admin[routes/admin.py]
    F --> BP_API[routes/api.py]

    BP_Dash & BP_Pred & BP_Stock & BP_Admin --> S_Stock[services/stock_service.py]
    BP_Pred & BP_Hist & BP_Admin --> S_ML[services/ml_service.py]
    BP_Dash & BP_Pred & BP_Sent --> S_Sent[services/sentiment_service.py]

    S_Stock -->|yfinance + CSV Cache| D_CSV[(datasets/*.csv)]
    S_Stock --> P_Clean[preprocessing/clean_data.py]
    P_Clean --> P_Feat[preprocessing/feature_engineering.py]

    S_ML --> M_LR[models/linear_regression.py]
    S_ML --> M_RF[models/random_forest.py]
    S_ML --> M_XGB[models/xgboost_model.py]
    S_ML --> M_LSTM[models/lstm_model.py]
    S_ML -->|Joblib / Keras| D_Models[(trained_models/*.pkl)]

    S_Sent -->|RSS Feeds| M_Sent[models/sentiment_model.py]
    BP_Auth & S_Stock & S_ML & S_Sent --> DB[(SQLite database.db)]
```

### Directory Structure

```text
Stockwala/
├── app.py                        # Flask app factory, CSRF, security headers, error handlers
├── config.py                     # Environment-based configuration & .env loader
├── verify_system.py              # End-to-end diagnostic verification script
├── requirements.txt              # Python dependencies
├── .env.example                  # Sample environment variables
├── models/                       # ML & NLP model wrappers
│   ├── linear_regression.py
│   ├── random_forest.py
│   ├── xgboost_model.py
│   ├── lstm_model.py             # Keras LSTM with scikit-learn MLP fallback
│   └── sentiment_model.py        # NLTK VADER (with optional FinBERT)
├── preprocessing/                # Data cleaning & technical indicator engineering
│   ├── clean_data.py
│   └── feature_engineering.py
├── routes/                       # Modular Flask Blueprints
│   ├── admin.py
│   ├── api.py
│   ├── auth.py
│   ├── dashboard.py
│   ├── history.py
│   ├── predictions.py
│   ├── sentiment.py
│   ├── settings.py
│   └── stocks.py
├── services/                     # Business logic & persistence
│   ├── db_service.py
│   ├── ml_service.py
│   ├── sentiment_service.py
│   └── stock_service.py
├── datasets/                     # Cached historical OHLCV + indicator CSVs
├── trained_models/               # Serialized scalers & trained model artifacts
├── static/                       # CSS & client-side JavaScript
└── templates/                    # Jinja2 HTML templates
```

---

## Installation Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/Jatin1908/Stockwala.git
   cd Stockwala
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
   *(Optional)* If running on a Python version supported by TensorFlow and you want native Keras LSTM instead of the scikit-learn `MLPRegressor` fallback, install `tensorflow>=2.15.0`.

4. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set a strong `SECRET_KEY` (you can generate one with `python -c "import secrets; print(secrets.token_hex(32))"`).

---

## How to Run the Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```
2. Open your browser at `http://127.0.0.1:5000`.
3. On first startup, `init_db()` creates the SQLite schema, seeds the 5 default tickers (`AAPL`, `MSFT`, `GOOGL`, `AMZN`, `TSLA`), and seeds the default admin account (`DEFAULT_ADMIN_USERNAME` / `DEFAULT_ADMIN_PASSWORD` from `.env`, or `admin` / `admin` if unset — change this immediately in production).

---

## How to Train or Load ML Models

- **Pre-trained Artifacts**: The `trained_models/` directory includes pre-trained `.pkl` models and `StandardScaler` artifacts for the default tickers (`AAPL`, `AMZN`, `GOOGL`, `MSFT`, `TSLA`) at the `1d` horizon (plus `AAPL` `7d`).
- **Automatic On-Demand Training**: When you request a forecast for a ticker/horizon whose model or scaler is missing (or incompatible with the current library version), `MLService.predict_stock_price()` or `MLService.compare_all_models()` automatically trains all 4 models and saves the artifacts.
- **Manual Retraining via Admin Panel**: Sign in as an administrator, open `/admin`, select a ticker (or `ALL`) and a horizon (`1`, `7`, or `30` days), and trigger retraining.
- **CLI Verification & Training**:
  ```bash
  python verify_system.py
  ```

---

## Stock Prediction Workflow

1. **Ingestion & Caching (`StockService.get_stock_data`)**: Fetches 2 years of OHLCV data via `yfinance` (with a 30-minute CSV cache TTL and automatic fallback to `datasets/<TICKER>_data.csv` if offline).
2. **Preprocessing (`clean_stock_data`)**: Normalizes dates, casts numeric columns, imputes missing values (`ffill` + `bfill`), and filters invalid prices/volumes.
3. **Feature Engineering (`prepare_ml_features`)**: Computes 17 model features (`Open`, `High`, `Low`, `Close`, `Volume`, `SMA_10`, `SMA_50`, `RSI_14`, `MACD_line`, `MACD_signal`, `MACD_hist`, `BB_upper`, `BB_middle`, `BB_lower`, `Close_Lag_1`, `Close_Lag_5`, `Daily_Return`).
4. **Chronological Split & Scaling (`MLService.train_models`)**: Shifts `Close` by `-horizon_days` to build targets, performs an 80/20 chronological split (no temporal leakage), fits a `StandardScaler`, and trains all 4 models.
5. **Inference & Persistence**: Scales the latest feature vector, generates single-model or 4-model ensemble predictions, logs results to SQLite `predictions`, and reconciles `actual_price` once target dates pass.

---

## Sentiment Analysis Workflow

1. **RSS Polling (`SentimentService.fetch_and_analyze_news`)**: Fetches headlines and summaries from Yahoo Finance and Google News RSS feeds using a configurable timeout (`8s`).
2. **HTML Cleaning & Ticker Matching**: Strips HTML tags/entities and matches articles to registered stocks by ticker symbol or company name (falling back to general market association).
3. **Scoring (`SentimentAnalyzer.analyze`)**: Computes VADER compound polarity (`-1.0` to `+1.0`) and classifies each article as `Positive` (`>= 0.05`), `Negative` (`<= -0.05`), or `Neutral`.
4. **Aggregation**: Stores deduplicated articles in `news_sentiment` and computes per-stock and global sentiment summaries for the dashboard, forecast workspace, `/sentiment` page, and PDF reports.

---

## Future Improvements

- Add scheduled background jobs (e.g., APScheduler or Celery) for automated daily data refresh, model retraining, and price reconciliation.
- Expand unit and integration test coverage with `pytest` and GitHub Actions CI.
- Add multi-step sequence windowing (`lookback > 1`) for native Keras LSTM training when TensorFlow is enabled.
- Support FinBERT transformer sentiment scoring toggle in the UI for GPU-enabled deployments.
- Add containerization (`Dockerfile` and `docker-compose.yml`) for one-command deployment.
