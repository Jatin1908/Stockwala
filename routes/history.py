from flask import Blueprint, render_template, request, flash, redirect, url_for
# pyrefly: ignore [missing-import]
from flask_login import login_required

from config import Config
from services.db_service import reconcile_actual_prices
from services.stock_service import StockService
from services.ml_service import MLService

history_bp = Blueprint('history', __name__)


@history_bp.route('/history', methods=['GET'])
@login_required
def index():
    """Searchable, filterable Prediction History manager with actual price reconciliation."""
    ticker_filter = request.args.get('ticker', '').upper().strip()
    model_filter = request.args.get('model', '').strip()
    search_q = request.args.get('q', '').strip()
    horizon_raw = request.args.get('horizon', '').strip()
    horizon_filter = None
    if horizon_raw:
        try:
            horizon_filter = int(horizon_raw)
        except ValueError:
            horizon_filter = None

    records = MLService.get_prediction_history(
        ticker=ticker_filter or None,
        model_name=model_filter or None,
        horizon=horizon_filter,
        search=search_q or None,
        limit=250
    )

    reconciled_records = [r for r in records if r['actual_price'] is not None]
    avg_error_pct = None
    if reconciled_records:
        errs = [
            abs(r['predicted_price'] - r['actual_price']) / r['actual_price'] * 100
            for r in reconciled_records if r['actual_price']
        ]
        if errs:
            avg_error_pct = round(sum(errs) / len(errs), 2)

    stocks = StockService.get_all_registered_stocks()

    return render_template(
        'history.html',
        records=records,
        stocks=stocks,
        supported_models=Config.SUPPORTED_MODELS,
        ticker_filter=ticker_filter,
        model_filter=model_filter,
        horizon_filter=horizon_filter,
        search_q=search_q,
        total_count=len(records),
        reconciled_count=len(reconciled_records),
        avg_error_pct=avg_error_pct,
    )


@history_bp.route('/history/delete/<int:pred_id>', methods=['POST'])
@login_required
def delete(pred_id: int):
    if MLService.delete_prediction(pred_id):
        flash("Prediction record deleted.", "success")
    else:
        flash("Prediction record not found.", "warning")
    return redirect(url_for('history.index'))


@history_bp.route('/history/reconcile', methods=['POST'])
@login_required
def reconcile():
    count = reconcile_actual_prices()
    if count > 0:
        flash(f"Synced actual closing prices for {count} historical prediction(s).", "success")
    else:
        flash("All eligible predictions are already up to date with actual market prices.", "info")
    return redirect(url_for('history.index'))
