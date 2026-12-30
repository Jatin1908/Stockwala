import logging
from flask import Blueprint, render_template, request
# pyrefly: ignore [missing-import]
from flask_login import login_required

from services.db_service import get_db_connection
from services.stock_service import StockService
from services.sentiment_service import SentimentService
from services.ml_service import MLService

# Configure logger
logger = logging.getLogger(__name__)

dashboard_bp = Blueprint('dashboard', __name__)


@dashboard_bp.route('/')
@dashboard_bp.route('/dashboard')
@login_required
def index():
    """
    Renders the main SaaS analytics dashboard with real KPIs, normalized trend chart,
    model accuracy comparison, sentiment breakdown, searchable watchlist, and news.
    """
    search_query = request.args.get('q', '').strip()
    sector_filter = request.args.get('sector', '').strip()

    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Total Stocks (global count)
    cursor.execute("SELECT COUNT(id) FROM stocks")
    total_stocks = cursor.fetchone()[0] or 0

    # 2. Total Predictions Made
    cursor.execute("SELECT COUNT(id) FROM predictions")
    total_predictions = cursor.fetchone()[0] or 0

    # 3. Real Model Accuracy Metrics (no dummy fallbacks)
    model_stats = MLService.get_average_model_metrics()
    avg_accuracy = model_stats['avg_accuracy']
    model_comparison_chart = [
        {'model': name, 'accuracy': data['accuracy'], 'rmse': data['rmse'], 'r2': data['r2']}
        for name, data in model_stats['by_model'].items()
    ]

    # 4. Global Sentiment Summary & Distribution
    cursor.execute("SELECT AVG(sentiment_score), COUNT(id) FROM news_sentiment")
    sent_row = cursor.fetchone()
    global_sentiment_score = round(float(sent_row[0]), 3) if sent_row and sent_row[0] is not None else 0.0
    total_news = sent_row[1] or 0

    if total_news == 0:
        global_sentiment_label = "No Data"
    elif global_sentiment_score >= 0.05:
        global_sentiment_label = "Bullish"
    elif global_sentiment_score <= -0.05:
        global_sentiment_label = "Bearish"
    else:
        global_sentiment_label = "Neutral"

    sentiment_dist = SentimentService.get_sentiment_distribution()

    # Recent cleaned news feed
    recent_news = SentimentService.get_news_articles(limit=6)

    # 5. Filtered Watchlist Stocks
    all_stocks = StockService.get_all_registered_stocks()
    sectors = StockService.get_distinct_sectors()
    filtered_stocks = StockService.get_all_registered_stocks(search=search_query or None, sector=sector_filter or None)

    stocks_summary = []
    for s in filtered_stocks:
        latest = StockService.get_latest_price_details(s['ticker'])
        cursor.execute("SELECT COUNT(id) FROM predictions WHERE stock_id = ?", (s['id'],))
        pred_count = cursor.fetchone()[0] or 0

        cursor.execute("SELECT AVG(sentiment_score) FROM news_sentiment WHERE stock_id = ?", (s['id'],))
        stock_sent = cursor.fetchone()[0]
        stock_sent = round(float(stock_sent), 2) if stock_sent is not None else 0.0

        stocks_summary.append({
            'id': s['id'],
            'ticker': s['ticker'],
            'name': s['name'],
            'sector': s['sector'] or 'Unknown',
            'latest_price': latest['close'],
            'change': latest['change'],
            'pct_change': latest['pct_change'],
            'volume': latest['volume'],
            'date': latest['date'],
            'pred_count': pred_count,
            'sentiment': stock_sent,
        })

    # 6. Normalized 30-day performance chart from local cache
    perf_tickers = [s['ticker'] for s in all_stocks[:5]]
    market_performance = StockService.get_normalized_performance(perf_tickers, days=30)

    # 7. Recent Predictions
    recent_predictions = MLService.get_latest_predictions_summary(limit=7)

    conn.close()

    return render_template(
        'dashboard.html',
        total_stocks=total_stocks,
        total_predictions=total_predictions,
        avg_accuracy=avg_accuracy,
        total_trained=model_stats['total_trained'],
        global_sentiment_score=global_sentiment_score,
        global_sentiment_label=global_sentiment_label,
        total_news=total_news,
        sentiment_dist=sentiment_dist,
        model_comparison=model_comparison_chart,
        market_performance=market_performance,
        recent_news=recent_news,
        stocks=stocks_summary,
        sectors=sectors,
        search_query=search_query,
        sector_filter=sector_filter,
        recent_predictions=recent_predictions,
    )
