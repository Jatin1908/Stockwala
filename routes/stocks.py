import logging
from flask import Blueprint, render_template, request, flash, redirect, url_for
# pyrefly: ignore [missing-import]
from flask_login import login_required

from services.db_service import get_db_connection
from services.stock_service import StockService
from services.sentiment_service import SentimentService
from services.ml_service import MLService

logger = logging.getLogger(__name__)

stocks_bp = Blueprint('stocks', __name__)


@stocks_bp.route('/stocks/<string:ticker>')
@login_required
def detail(ticker: str):
    """Dedicated stock analytics page with interactive indicator charts, predictions & news."""
    ticker_u = ticker.upper().strip()

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM stocks WHERE UPPER(ticker) = ?", (ticker_u,))
    stock_row = cursor.fetchone()
    conn.close()

    if not stock_row:
        flash(f"Ticker '{ticker_u}' is not in your watchlist yet.", "warning")
        return redirect(url_for('dashboard.index'))

    stock = dict(stock_row)
    try:
        limit = int(request.args.get('range', 90))
        if limit not in (30, 90, 180, 252, 504):
            limit = 90
    except ValueError:
        limit = 90

    try:
        df = StockService.get_stock_data(ticker_u)
        latest = StockService.extract_latest_price_details(df)
        chart_data = StockService.get_stock_indicators_payload(df, limit=limit)
    except Exception as e:
        logger.error(f"Error loading stock detail for {ticker_u}: {e}")
        flash(f"Failed to load historical data for {ticker_u}: {e}", "danger")
        latest = StockService.extract_latest_price_details(None)
        chart_data = {'dates': [], 'close': [], 'volume': [], 'latest_signals': {}}

    sentiment = SentimentService.get_stock_sentiment_summary(stock['id'])
    predictions = MLService.get_prediction_history(ticker=ticker_u, limit=15)
    model_metrics = MLService.get_latest_model_metrics(ticker=ticker_u)

    return render_template(
        'stock_detail.html',
        stock=stock,
        latest=latest,
        chart_data=chart_data,
        signals=chart_data.get('latest_signals', {}),
        sentiment=sentiment,
        predictions=predictions,
        model_metrics=model_metrics,
        selected_range=limit,
    )


@stocks_bp.route('/stocks/add', methods=['POST'])
@login_required
def add():
    """Allows any authenticated user to add/track a new ticker from Dashboard."""
    ticker = request.form.get('ticker', '').upper().strip()
    next_url = request.form.get('next') or url_for('dashboard.index')
    if not (next_url.startswith('/') and not next_url.startswith('//')):
        next_url = url_for('dashboard.index')

    if not ticker:
        flash("Please enter a valid stock ticker symbol.", "warning")
        return redirect(next_url)

    try:
        stock = StockService.add_stock_ticker(ticker)
        flash(f"Now tracking {stock['ticker']} ({stock['name']})!", "success")
        return redirect(url_for('stocks.detail', ticker=stock['ticker']))
    except Exception as e:
        logger.error(f"Failed to add ticker {ticker}: {e}")
        flash(f"Could not track ticker '{ticker}': {e}", "danger")
        return redirect(next_url)


@stocks_bp.route('/stocks/<string:ticker>/refresh', methods=['POST'])
@login_required
def refresh(ticker: str):
    """Force-refreshes historical stock data from Yahoo Finance."""
    ticker_u = ticker.upper().strip()
    try:
        df = StockService.get_stock_data(ticker_u, period='2y', force_refresh=True)
        flash(f"Refreshed {len(df)} historical trading rows for {ticker_u}.", "success")
    except Exception as e:
        logger.error(f"Failed refreshing {ticker_u}: {e}")
        flash(f"Failed to refresh {ticker_u}: {e}", "danger")
    return redirect(url_for('stocks.detail', ticker=ticker_u))
