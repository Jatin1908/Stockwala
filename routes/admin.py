import os
import functools
import logging
import pandas as pd
from flask import Blueprint, render_template, request, flash, redirect, url_for
# pyrefly: ignore [missing-import]
from flask_login import login_required, current_user

from config import Config
from services.db_service import get_db_connection
from services.ml_service import MLService
from services.stock_service import StockService, is_valid_ticker
from preprocessing.clean_data import clean_stock_data
from preprocessing.feature_engineering import prepare_ml_features

# Configure logger
logger = logging.getLogger(__name__)

admin_bp = Blueprint('admin', __name__)


def admin_required(func):
    """Decorator to restrict route access to administrators only."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != 'admin':
            flash("Administrator permissions required to access this resource.", "danger")
            return redirect(url_for('dashboard.index'))
        return func(*args, **kwargs)
    return wrapper


@admin_bp.route('/admin', methods=['GET'])
@login_required
@admin_required
def index():
    """Admin control center: retraining, CSV import, Stock CRUD, User CRUD, Logs."""
    user_q = request.args.get('user_q', '').strip()
    log_status = request.args.get('log_status', '').strip()
    log_model = request.args.get('log_model', '').strip()

    conn = get_db_connection()
    cursor = conn.cursor()

    if user_q:
        like = f"%{user_q.lower()}%"
        cursor.execute(
            """
            SELECT id, username, email, role, created_at FROM users
            WHERE LOWER(username) LIKE ? OR LOWER(email) LIKE ? OR LOWER(role) LIKE ?
            ORDER BY created_at DESC
            """,
            (like, like, like)
        )
    else:
        cursor.execute("SELECT id, username, email, role, created_at FROM users ORDER BY created_at DESC")
    users = [dict(r) for r in cursor.fetchall()]

    cursor.execute("SELECT COUNT(id) FROM predictions")
    total_predictions = cursor.fetchone()[0] or 0
    cursor.execute("SELECT COUNT(id) FROM news_sentiment")
    total_articles = cursor.fetchone()[0] or 0
    cursor.execute("SELECT COUNT(id) FROM users")
    total_users = cursor.fetchone()[0] or 0
    conn.close()

    model_logs = MLService.get_model_logs(
        status=log_status or None,
        model_name=log_model or None,
        limit=60
    )
    stocks = StockService.get_all_registered_stocks()

    return render_template(
        'admin.html',
        users=users,
        logs=model_logs,
        stocks=stocks,
        supported_models=Config.SUPPORTED_MODELS,
        user_q=user_q,
        log_status=log_status,
        log_model=log_model,
        stats={
            'users': total_users,
            'stocks': len(stocks),
            'predictions': total_predictions,
            'articles': total_articles,
        }
    )


@admin_bp.route('/admin/retrain', methods=['POST'])
@login_required
@admin_required
def retrain():
    """Retrains ML models for a single stock or ALL registered stocks."""
    ticker = request.form.get('ticker', '').upper().strip()
    try:
        horizon = int(request.form.get('horizon', 1))
        if horizon not in Config.SUPPORTED_HORIZONS:
            horizon = 1
    except (ValueError, TypeError):
        horizon = 1

    if not ticker:
        flash("Please select a valid ticker symbol.", "warning")
        return redirect(url_for('admin.index'))

    targets = [s['ticker'] for s in StockService.get_all_registered_stocks()] if ticker == 'ALL' else [ticker]
    succeeded = 0
    failed = []
    summaries = []

    for t in targets:
        try:
            logger.info(f"Admin triggered retrain for {t} ({horizon}d)")
            results = MLService.train_models(ticker=t, horizon_days=horizon)
            succeeded += 1
            if len(targets) == 1:
                summaries = [f"{m}: {metrics['accuracy']}%" for m, metrics in results.items()]
        except Exception as e:
            logger.error(f"Failed manual retrain for {t}: {e}")
            failed.append(f"{t} ({e})")

    if succeeded and len(targets) == 1:
        flash(f"Retrained {targets[0]} ({horizon}d)! Accuracy: {', '.join(summaries)}", "success")
    elif succeeded:
        flash(f"Retrained models for {succeeded}/{len(targets)} tickers ({horizon}d horizon).", "success")
    if failed:
        flash(f"Retraining failed for: {'; '.join(failed)}", "danger")

    return redirect(url_for('admin.index'))


@admin_bp.route('/admin/upload', methods=['POST'])
@login_required
@admin_required
def upload_dataset():
    """Uploads, cleans, engineers features, caches CSV, and registers stock."""
    ticker = request.form.get('ticker', '').upper().strip()
    company_name = request.form.get('name', '').strip()
    sector = request.form.get('sector', '').strip() or 'Custom Upload'
    file = request.files.get('dataset_file')

    if not is_valid_ticker(ticker):
        flash("Please enter a valid stock ticker symbol (1–15 chars: letters, numbers, '.', '-', '^').", "warning")
        return redirect(url_for('admin.index'))

    if not file or not file.filename or not file.filename.lower().endswith('.csv'):
        flash("Please upload a valid CSV file (.csv).", "danger")
        return redirect(url_for('admin.index'))

    try:
        raw_df = pd.read_csv(file)
        cleaned_df = clean_stock_data(raw_df)
        featured_df = prepare_ml_features(cleaned_df)
        filepath = os.path.join(Config.DATASETS_DIR, f"{ticker}_data.csv")
        featured_df.to_csv(filepath, index=False)

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM stocks WHERE UPPER(ticker) = ?", (ticker,))
        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO stocks (ticker, name, sector) VALUES (?, ?, ?)",
                (ticker, company_name or f"{ticker} Stock", sector)
            )
            conn.commit()
        conn.close()

        flash(f"Dataset for {ticker} imported ({len(featured_df)} processed rows). Ready for training!", "success")
    except Exception as e:
        logger.error(f"Failed uploading dataset for {ticker}: {e}")
        flash(f"Error processing CSV dataset: {e}", "danger")

    return redirect(url_for('admin.index'))


@admin_bp.route('/admin/stocks/add', methods=['POST'])
@login_required
@admin_required
def add_stock():
    ticker = request.form.get('ticker', '').upper().strip()
    try:
        stock = StockService.add_stock_ticker(ticker)
        flash(f"Added stock {stock['ticker']} ({stock['name']}) with 2y historical data.", "success")
    except Exception as e:
        flash(f"Could not add stock '{ticker}': {e}", "danger")
    return redirect(url_for('admin.index'))


@admin_bp.route('/admin/stocks/<int:stock_id>/edit', methods=['POST'])
@login_required
@admin_required
def edit_stock(stock_id):
    name = request.form.get('name', '').strip()
    sector = request.form.get('sector', '').strip() or 'Unknown'
    if not name:
        flash("Company name cannot be empty.", "warning")
        return redirect(url_for('admin.index'))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE stocks SET name = ?, sector = ? WHERE id = ?", (name, sector, stock_id))
    conn.commit()
    conn.close()
    flash("Stock metadata updated successfully.", "success")
    return redirect(url_for('admin.index'))


@admin_bp.route('/admin/stocks/<int:stock_id>/delete', methods=['POST'])
@login_required
@admin_required
def delete_stock(stock_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT ticker FROM stocks WHERE id = ?", (stock_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        flash("Stock not found.", "warning")
        return redirect(url_for('admin.index'))

    ticker = row['ticker']
    cursor.execute("DELETE FROM stocks WHERE id = ?", (stock_id,))
    conn.commit()
    conn.close()

    MLService.delete_stock_artifacts(ticker)
    flash(f"Deleted {ticker} and cleaned up its predictions, news, and model files.", "success")
    return redirect(url_for('admin.index'))


@admin_bp.route('/admin/users/<int:user_id>/role', methods=['POST'])
@login_required
@admin_required
def update_user_role(user_id):
    new_role = request.form.get('role', '').strip().lower()
    if new_role not in ('user', 'admin'):
        flash("Invalid role specified.", "warning")
        return redirect(url_for('admin.index'))

    if user_id == current_user.id and new_role != 'admin':
        flash("You cannot demote your own admin account.", "warning")
        return redirect(url_for('admin.index'))

    conn = get_db_connection()
    cursor = conn.cursor()
    if new_role != 'admin':
        cursor.execute("SELECT COUNT(id) FROM users WHERE role = 'admin'")
        if (cursor.fetchone()[0] or 0) <= 1:
            cursor.execute("SELECT role FROM users WHERE id = ?", (user_id,))
            target = cursor.fetchone()
            if target and target['role'] == 'admin':
                conn.close()
                flash("Cannot demote the last remaining administrator.", "warning")
                return redirect(url_for('admin.index'))

    cursor.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, user_id))
    conn.commit()
    conn.close()
    flash(f"Updated user role to {new_role.capitalize()}.", "success")
    return redirect(url_for('admin.index'))


@admin_bp.route('/admin/users/<int:user_id>/delete', methods=['POST'])
@login_required
@admin_required
def delete_user(user_id):
    if user_id == current_user.id:
        flash("You cannot delete your own logged-in account.", "warning")
        return redirect(url_for('admin.index'))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT username, role FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        flash("User not found.", "warning")
        return redirect(url_for('admin.index'))

    if row['role'] == 'admin':
        cursor.execute("SELECT COUNT(id) FROM users WHERE role = 'admin'")
        if (cursor.fetchone()[0] or 0) <= 1:
            conn.close()
            flash("Cannot delete the last remaining administrator.", "warning")
            return redirect(url_for('admin.index'))

    cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    flash(f"Deleted user '{row['username']}'.", "success")
    return redirect(url_for('admin.index'))


@admin_bp.route('/admin/logs/clear', methods=['POST'])
@login_required
@admin_required
def clear_logs():
    count = MLService.clear_model_logs()
    flash(f"Cleared {count} model training log entries.", "info")
    return redirect(url_for('admin.index'))
