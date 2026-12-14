"""Application configuration.

All secrets and database credentials come from environment variables
(normally the ``.env`` file).  There are deliberately NO default passwords or
secret keys in this file: the application refuses to start without a real
SECRET_KEY.
"""
import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class Config:
    # --- Security ---------------------------------------------------------
    SECRET_KEY = os.environ.get("SECRET_KEY", "")
    SESSION_COOKIE_NAME = "fnd_session"
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    # Set SESSION_COOKIE_SECURE=true when the site is served over HTTPS.
    SESSION_COOKIE_SECURE = _env_bool("SESSION_COOKIE_SECURE", False)
    PERMANENT_SESSION_LIFETIME = timedelta(minutes=_env_int("SESSION_MINUTES", 120))
    SESSION_REFRESH_EACH_REQUEST = True
    WTF_CSRF_TIME_LIMIT = None  # a CSRF token is valid for the whole session
    MAX_CONTENT_LENGTH = 512 * 1024  # reject request bodies larger than 512 KB

    # Password hashing (Werkzeug). PBKDF2-SHA256 with 600k iterations (OWASP 2023).
    PASSWORD_HASH_METHOD = "pbkdf2:sha256:600000"

    # Brute-force protection
    MAX_FAILED_LOGINS = _env_int("MAX_FAILED_LOGINS", 5)
    LOCKOUT_MINUTES = _env_int("LOCKOUT_MINUTES", 15)

    # --- Database (MySQL) -------------------------------------------------
    DB_HOST = os.environ.get("DB_HOST", "127.0.0.1")
    DB_PORT = _env_int("DB_PORT", 3306)
    DB_USER = os.environ.get("DB_USER", "")
    DB_PASSWORD = os.environ.get("DB_PASSWORD", "")
    DB_NAME = os.environ.get("DB_NAME", "fake_news_db")

    # --- Analysis limits --------------------------------------------------
    MAX_HEADLINE_CHARS = 300
    MAX_ARTICLE_CHARS = 50000
    HISTORY_PAGE_SIZE = 10

    # --- Server -----------------------------------------------------------
    HOST = os.environ.get("HOST", "127.0.0.1")
    PORT = _env_int("PORT", 5000)
    DEBUG = _env_bool("FLASK_DEBUG", False)


class TestConfig(Config):
    """Used by the automated tests only (never by the real application)."""

    TESTING = True
    SECRET_KEY = "test-only-secret-key-not-used-outside-the-test-suite-0123456789"
    PASSWORD_HASH_METHOD = "pbkdf2:sha256:1000"  # fast hashing keeps the tests quick
    WTF_CSRF_ENABLED = False
    DB_NAME = os.environ.get("TEST_DB_NAME", "fake_news_db_test")
    MAX_FAILED_LOGINS = 5
