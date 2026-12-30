from flask import Blueprint, jsonify, request
# pyrefly: ignore [missing-import]
from flask_login import login_required

from services.stock_service import StockService
from services.ml_service import MLService
from services.sentiment_service import SentimentService
from services.db_service import get_db_connection

api_bp = Blueprint('api', __name__, url_prefix='/api')


@api_bp.route('/health', methods=['GET'])
def health():
    """Lightweight health check endpoint for monitoring."""
    try:
        conn = get_db_connection()
        conn.execute("SELECT 1")
        conn.close()
        return jsonify({'status': 'ok', 'database': 'connected'})
    except Exception as e:
        return jsonify({'status': 'error', 'database': str(e)}), 500


@api_bp.route('/stocks', methods=['GET'])
@login_required
def list_stocks():
    q = request.args.get('q', '').strip() or None
    sector = request.args.get('sector', '').strip() or None
    stocks = StockService.get_all_registered_stocks(search=q, sector=sector)
    for s in stocks:
        latest = StockService.get_latest_price_details(s['ticker'])
        s['latest_price'] = round(latest['close'], 2)
        s['pct_change'] = round(latest['pct_change'], 2)
    return jsonify({'count': len(stocks), 'stocks': stocks})


@api_bp.route('/stocks/<string:ticker>/history', methods=['GET'])
@login_required
def stock_history(ticker: str):
    try:
        limit = min(504, max(10, int(request.args.get('range', 90))))
    except ValueError:
        limit = 90
    try:
        df = StockService.get_stock_data(ticker.upper().strip())
        payload = StockService.get_stock_indicators_payload(df, limit=limit)
        return jsonify({'ticker': ticker.upper(), **payload})
    except Exception as e:
        return jsonify({'error': str(e)}), 404


@api_bp.route('/predictions', methods=['GET'])
@login_required
def list_predictions():
    ticker = request.args.get('ticker', '').upper().strip() or None
    model = request.args.get('model', '').strip() or None
    rows = MLService.get_prediction_history(ticker=ticker, model_name=model, limit=100)
    return jsonify({'count': len(rows), 'predictions': rows})


@api_bp.route('/sentiment', methods=['GET'])
@login_required
def sentiment_overview():
    ticker = request.args.get('ticker', '').upper().strip() or None
    dist = SentimentService.get_sentiment_distribution(ticker=ticker)
    return jsonify(dist)


@api_bp.route('/dashboard/metrics', methods=['GET'])
@login_required
def dashboard_metrics():
    return jsonify({
        'models': MLService.get_average_model_metrics(),
        'sentiment': SentimentService.get_sentiment_distribution(),
    })
