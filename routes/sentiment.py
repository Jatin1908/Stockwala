from flask import Blueprint, render_template, request, flash, redirect, url_for
# pyrefly: ignore [missing-import]
from flask_login import login_required

from services.stock_service import StockService
from services.sentiment_service import SentimentService

sentiment_bp = Blueprint('sentiment', __name__)


@sentiment_bp.route('/sentiment', methods=['GET'])
@login_required
def index():
    """Dedicated Market News & Sentiment Analysis view."""
    ticker_filter = request.args.get('ticker', '').upper().strip()
    label_filter = request.args.get('label', '').strip()
    search_q = request.args.get('q', '').strip()

    articles = SentimentService.get_news_articles(
        ticker=ticker_filter or None,
        label=label_filter or None,
        search=search_q or None,
        limit=80
    )
    distribution = SentimentService.get_sentiment_distribution(ticker=ticker_filter or None)
    stocks = StockService.get_all_registered_stocks()

    return render_template(
        'sentiment.html',
        articles=articles,
        distribution=distribution,
        stocks=stocks,
        ticker_filter=ticker_filter,
        label_filter=label_filter,
        search_q=search_q,
    )


@sentiment_bp.route('/sentiment/refresh', methods=['POST'])
@login_required
def refresh():
    """Triggers live RSS synchronization & VADER sentiment scoring."""
    next_url = request.form.get('next') or url_for('sentiment.index')
    if not (next_url.startswith('/') and not next_url.startswith('//')):
        next_url = url_for('sentiment.index')
    try:
        added = SentimentService().fetch_and_analyze_news()
        flash(f"News feed synchronized! Added {added} new sentiment ratings.", "success")
    except Exception as e:
        flash(f"News synchronization failed: {e}", "danger")
    return redirect(next_url)
