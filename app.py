import os
import secrets
import logging
from flask import Flask, render_template, session, request, abort, redirect, url_for, flash
# pyrefly: ignore [missing-import]
from flask_login import LoginManager

from config import Config
from services.db_service import init_db, get_db_connection, reconcile_actual_prices
from routes.auth import auth_bp, User
from routes.dashboard import dashboard_bp
from routes.predictions import predictions_bp
from routes.admin import admin_bp
from routes.stocks import stocks_bp
from routes.history import history_bp
from routes.sentiment import sentiment_bp
from routes.settings import settings_bp
from routes.api import api_bp

# 1. Setup Application Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[
        logging.FileHandler(Config.LOG_FILE, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def _generate_csrf_token() -> str:
    if '_csrf_token' not in session:
        session['_csrf_token'] = secrets.token_hex(32)
    return session['_csrf_token']


def create_app():
    """
    App Factory that instantiates the Flask application, registers blueprints,
    configures authentication, CSRF protection, and security headers.
    """
    app = Flask(__name__)
    app.config.from_object(Config)

    # 2. Initialize Database Schema & safe migrations
    try:
        init_db()
        reconcile_actual_prices()
        logger.info("Database schema initialized and verified successfully.")
    except Exception as e:
        logger.critical(f"Failed to initialize SQLite database: {e}")

    # 3. Setup Flask-Login session management
    login_manager = LoginManager()
    login_manager.login_view = 'auth.login'
    login_manager.login_message = 'Please sign in to access the platform.'
    login_manager.login_message_category = 'info'
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id):
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, email, role FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        conn.close()
        if row:
            return User(row['id'], row['username'], row['email'], row['role'])
        return None

    # 4. CSRF Protection & Security Headers
    app.jinja_env.globals['csrf_token'] = _generate_csrf_token

    @app.before_request
    def csrf_protect():
        if request.method in ('POST', 'PUT', 'PATCH', 'DELETE'):
            if app.config.get('TESTING') and app.config.get('WTF_CSRF_ENABLED') is False:
                return None
            session_token = session.get('_csrf_token')
            req_token = request.form.get('csrf_token') or request.headers.get('X-CSRF-Token')
            if not session_token or not req_token or not secrets.compare_digest(session_token, req_token):
                logger.warning(f"CSRF validation failed on {request.method} {request.path}")
                if request.path.startswith('/api/'):
                    return {'error': 'Invalid or missing CSRF token.'}, 403
                flash('Your session token expired. Please try again.', 'warning')
                return redirect(request.referrer or url_for('dashboard.index'))

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault('X-Content-Type-Options', 'nosniff')
        response.headers.setdefault('X-Frame-Options', 'SAMEORIGIN')
        response.headers.setdefault('Referrer-Policy', 'strict-origin-when-cross-origin')
        return response

    # 5. Register Modular Blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(predictions_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(stocks_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(sentiment_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(api_bp)

    # 6. Global HTTP Error Handlers
    @app.errorhandler(403)
    def forbidden(e):
        return render_template(
            'error.html',
            error_code=403,
            error_message='You do not have permission to access this resource.'
        ), 403

    @app.errorhandler(404)
    def page_not_found(e):
        return render_template(
            'error.html',
            error_code=404,
            error_message='The requested page or stock resource could not be found.'
        ), 404

    @app.errorhandler(413)
    def payload_too_large(e):
        flash('Uploaded file exceeds the 16 MB limit.', 'danger')
        return redirect(url_for('admin.index'))

    @app.errorhandler(500)
    def internal_server_error(e):
        return render_template(
            'error.html',
            error_code=500,
            error_message='An unexpected server error occurred. Please check app.log for details.'
        ), 500

    logger.info("Flask application instantiation complete.")
    return app


app = create_app()

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = Config.DEBUG
    app.run(host='0.0.0.0', port=port, debug=debug, use_reloader=debug)
