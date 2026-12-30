import re
import logging
from flask import Blueprint, render_template, redirect, url_for, request, flash
# pyrefly: ignore [missing-import]
from flask_login import login_user, logout_user, login_required, current_user, UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

from services.db_service import get_db_connection

# Configure logger
logger = logging.getLogger(__name__)

EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')

auth_bp = Blueprint('auth', __name__)


class User(UserMixin):
    """User class representation for Flask-Login integration."""

    def __init__(self, id, username, email, role):
        self.id = id
        self.username = username
        self.email = email
        self.role = role

    @property
    def is_admin(self):
        return self.role == 'admin'


def _is_safe_next_url(target: str | None) -> bool:
    """Prevents open redirect vulnerabilities by allowing only local relative paths."""
    return bool(target and target.startswith('/') and not target.startswith('//') and '\\' not in target)


@auth_bp.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard.index'))

    if request.method == 'POST':
        username_or_email = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember = bool(request.form.get('remember'))

        if not username_or_email or not password:
            flash('Please enter both your username/email and password.', 'warning')
            return render_template('login.html')

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM users WHERE LOWER(username) = LOWER(?) OR LOWER(email) = LOWER(?)",
            (username_or_email, username_or_email)
        )
        row = cursor.fetchone()
        conn.close()

        if row and check_password_hash(row['password_hash'], password):
            user = User(row['id'], row['username'], row['email'], row['role'])
            login_user(user, remember=remember)
            logger.info(f"User {row['username']} logged in successfully.")
            flash(f"Welcome back, {row['username']}!", 'success')

            next_page = request.args.get('next')
            if _is_safe_next_url(next_page):
                return redirect(next_page)
            return redirect(url_for('dashboard.index'))
        else:
            logger.warning(f"Failed login attempt for identifier: {username_or_email}")
            flash('Invalid username, email, or password.', 'danger')

    return render_template('login.html')


@auth_bp.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard.index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if len(username) < 3 or len(username) > 32:
            flash('Username must be between 3 and 32 characters.', 'warning')
            return render_template('register.html')
        if not EMAIL_RE.match(email):
            flash('Please enter a valid email address.', 'warning')
            return render_template('register.html')
        if len(password) < 4:
            flash('Password must be at least 4 characters long.', 'warning')
            return render_template('register.html')
        if password != confirm_password:
            flash('Passwords do not match.', 'danger')
            return render_template('register.html')

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (username,))
        if cursor.fetchone():
            flash('Username already exists.', 'danger')
            conn.close()
            return render_template('register.html')

        cursor.execute("SELECT id FROM users WHERE LOWER(email) = LOWER(?)", (email,))
        if cursor.fetchone():
            flash('Email already registered.', 'danger')
            conn.close()
            return render_template('register.html')

        try:
            password_hash = generate_password_hash(password)
            cursor.execute(
                "INSERT INTO users (username, email, password_hash, role) VALUES (?, ?, ?, 'user')",
                (username, email, password_hash)
            )
            conn.commit()
            logger.info(f"New user registered: {username} ({email})")
            flash('Registration successful! Please log in.', 'success')
            conn.close()
            return redirect(url_for('auth.login'))
        except Exception as e:
            logger.error(f"Error registering user {username}: {e}")
            flash('An error occurred during registration. Please try again.', 'danger')
            conn.close()

    return render_template('register.html')


@auth_bp.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('auth.login'))
