"""AI-Powered Fake News Detection and Verification System - application entry point.

Run (Windows, from the project folder, virtual environment active):

    python app.py

then open http://127.0.0.1:5000
"""
from __future__ import annotations

import logging
import os
import sys
from datetime import datetime

from flask import Flask, g, jsonify, redirect, render_template, request, url_for
from flask_wtf.csrf import CSRFError, CSRFProtect

from config import Config, TestConfig
from database import db_connection
from authentication.utils import load_logged_in_user

csrf = CSRFProtect()

SECRET_PLACEHOLDERS = {"", "change-me", "changeme", "your-secret-key", "replace-me"}


def create_app(test: bool = False, overrides: dict | None = None) -> Flask:
    app = Flask(__name__, static_folder="assets", static_url_path="/assets", template_folder="templates")
    app.config.from_object(TestConfig if test else Config)
    if overrides:
        app.config.update(overrides)

    secret = app.config.get("SECRET_KEY", "")
    if secret.strip().lower() in SECRET_PLACEHOLDERS or len(secret) < 32:
        raise RuntimeError(
            "SECRET_KEY is missing or too short. Create your .env file with:  python scripts/create_env.py  "
            "(or set SECRET_KEY to a random string of at least 32 characters)."
        )

    csrf.init_app(app)
    db_connection.init_app(app)
    app.before_request(load_logged_in_user)

    # ---- blueprints ------------------------------------------------------
    from authentication import login, logout, register
    from pages import analysis_history, dashboard, model_performance, news_analysis, profile

    for module in (register, login, logout, dashboard, news_analysis, model_performance, analysis_history, profile):
        app.register_blueprint(module.bp)

    # ---- routes that belong to no page ----------------------------------
    @app.route("/")
    def home():
        return redirect(url_for("dashboard.index" if g.get("user") else "login.login"))

    @app.route("/health")
    def health():
        ok, message = db_connection.check_connection(app.config)
        from src.prediction import get_predictor

        models = [m["key"] for m in get_predictor().available_models() if m["available"]]
        body = {"status": "ok" if ok and models else "degraded", "database": "ok" if ok else "unavailable", "models": models}
        return jsonify(body), (200 if ok else 503)

    # ---- template helpers ------------------------------------------------
    @app.template_filter("dt")
    def format_datetime(value, fmt="%d %b %Y, %H:%M"):
        return value.strftime(fmt) if isinstance(value, datetime) else (value or "")

    @app.template_filter("pct")
    def format_pct(value, digits=1):
        try:
            return f"{float(value):.{digits}f}%"
        except (TypeError, ValueError):
            return "-"

    @app.context_processor
    def inject_globals():
        return {"current_user": g.get("user"), "endpoint": request.endpoint or ""}

    # ---- security headers -----------------------------------------------
    @app.after_request
    def secure_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
            "form-action 'self'; frame-ancestors 'none'; base-uri 'self'"
        )
        if request.endpoint != "static":
            # Pages hold personal data: do not let the browser cache them
            # (also stops the Back button showing private pages after logout).
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    # ---- errors ----------------------------------------------------------
    def render_error(code, title, message):
        template = "errors/error.html" if g.get("user") else "errors/error_public.html"
        return render_template(template, code=code, title=title, message=message), code

    @app.errorhandler(CSRFError)
    def csrf_error(_e):
        return render_error(400, "Form expired", "Your form session expired or was invalid. Go back, reload the page and try again.")

    @app.errorhandler(400)
    def bad_request(_e):
        return render_error(400, "Bad request", "The request could not be understood.")

    @app.errorhandler(404)
    def not_found(_e):
        return render_error(404, "Page not found", "That page does not exist, or it is not yours to view.")

    @app.errorhandler(405)
    def method_not_allowed(_e):
        return render_error(405, "Not allowed", "This action is not available that way.")

    @app.errorhandler(413)
    def too_large(_e):
        return render_error(413, "Text too large", "The text you submitted is too large. Shorten the article and try again.")

    @app.errorhandler(500)
    def server_error(_e):
        return render_error(500, "Something went wrong", "An unexpected error occurred. Nothing was lost; please try again.")

    return app


def startup_report(app: Flask) -> None:
    """Print a short, friendly health check before serving requests."""
    ok, message = db_connection.check_connection(app.config)
    print(f"  Database : {'OK - ' + message if ok else 'PROBLEM - ' + message}")
    if not ok:
        print("             Run:  python database/init_db.py   (and check the DB_* values in .env)")
    from src.prediction import get_predictor

    models = get_predictor().available_models()
    ready = [m["name"] for m in models if m["available"]]
    print(f"  Models   : {', '.join(ready) if ready else 'none trained yet - run: python -m src.model_training --models lr rf'}")
    missing = [f"{m['name']} ({m['reason']})" for m in models if not m["available"]]
    if missing and ready:
        print(f"             not available: {'; '.join(missing)}")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        app = create_app()
    except RuntimeError as exc:
        print(f"\nCannot start: {exc}\n")
        return 1
    print("\nAI-Powered Fake News Detection and Verification System")
    startup_report(app)
    host, port = app.config["HOST"], app.config["PORT"]
    print(f"\n  Open  http://{host}:{port}  in your browser.  Press Ctrl+C to stop.\n")
    if app.config["DEBUG"]:
        app.run(host=host, port=port, debug=True)
    else:
        from waitress import serve

        serve(app, host=host, port=port, threads=4)
    return 0


if __name__ == "__main__":
    sys.exit(main())
