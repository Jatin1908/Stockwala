import re
from flask import Blueprint, render_template, request, flash, redirect, url_for
# pyrefly: ignore [missing-import]
from flask_login import login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash

from config import Config
from services.db_service import get_db_connection, get_user_preferences, save_user_preferences
from services.stock_service import StockService

EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')

settings_bp = Blueprint('settings', __name__)


@settings_bp.route('/settings', methods=['GET'])
@login_required
def index():
    """User Profile, Password Security & Default Forecasting Preferences."""
    prefs = get_user_preferences(current_user.id)
    stocks = StockService.get_all_registered_stocks()
    return render_template(
        'settings.html',
        prefs=prefs,
        stocks=stocks,
        supported_models=Config.SUPPORTED_MODELS,
        supported_horizons=Config.SUPPORTED_HORIZONS,
    )


@settings_bp.route('/settings/profile', methods=['POST'])
@login_required
def update_profile():
    username = request.form.get('username', '').strip()
    email = request.form.get('email', '').strip().lower()

    if len(username) < 3 or len(username) > 32:
        flash("Username must be between 3 and 32 characters.", "warning")
        return redirect(url_for('settings.index'))
    if not EMAIL_RE.match(email):
        flash("Please enter a valid email address.", "warning")
        return redirect(url_for('settings.index'))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(?) AND id != ?", (username, current_user.id))
    if cursor.fetchone():
        conn.close()
        flash("That username is already taken.", "danger")
        return redirect(url_for('settings.index'))

    cursor.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?) AND id != ?", (email, current_user.id))
    if cursor.fetchone():
        conn.close()
        flash("That email is already registered to another account.", "danger")
        return redirect(url_for('settings.index'))

    cursor.execute("UPDATE users SET username = ?, email = ? WHERE id = ?", (username, email, current_user.id))
    conn.commit()
    conn.close()
    flash("Profile updated successfully.", "success")
    return redirect(url_for('settings.index'))


@settings_bp.route('/settings/password', methods=['POST'])
@login_required
def update_password():
    current_pw = request.form.get('current_password', '')
    new_pw = request.form.get('new_password', '')
    confirm_pw = request.form.get('confirm_password', '')

    if len(new_pw) < 4:
        flash("New password must be at least 4 characters long.", "warning")
        return redirect(url_for('settings.index'))
    if new_pw != confirm_pw:
        flash("New passwords do not match.", "danger")
        return redirect(url_for('settings.index'))

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT password_hash FROM users WHERE id = ?", (current_user.id,))
    row = cursor.fetchone()
    if not row or not check_password_hash(row['password_hash'], current_pw):
        conn.close()
        flash("Current password is incorrect.", "danger")
        return redirect(url_for('settings.index'))

    cursor.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(new_pw), current_user.id))
    conn.commit()
    conn.close()
    flash("Password updated successfully.", "success")
    return redirect(url_for('settings.index'))


@settings_bp.route('/settings/preferences', methods=['POST'])
@login_required
def update_preferences():
    default_ticker = request.form.get('default_ticker', 'AAPL').upper().strip()
    default_model = request.form.get('default_model', 'Random Forest').strip()
    try:
        default_horizon = int(request.form.get('default_horizon', 1))
        if default_horizon not in Config.SUPPORTED_HORIZONS:
            default_horizon = 1
    except (ValueError, TypeError):
        default_horizon = 1

    if default_model not in Config.SUPPORTED_MODELS:
        default_model = 'Random Forest'

    save_user_preferences(current_user.id, default_ticker, default_model, default_horizon)
    flash("Forecasting preferences saved!", "success")
    return redirect(url_for('settings.index'))
