"""Login with username or email, plus basic brute-force protection."""
from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for

from database.db_connection import execute, query_one

from .utils import anonymous_only, burn_password_check, login_user, safe_next_url, verify_password

bp = Blueprint("login", __name__)

INVALID_MESSAGE = "Invalid username/email or password."


@bp.route("/login", methods=["GET", "POST"])
@anonymous_only
def login():
    next_url = safe_next_url(request.values.get("next"))
    error = None
    identifier = ""

    if request.method == "POST":
        identifier = (request.form.get("identifier") or "").strip()
        password = request.form.get("password") or ""

        if not identifier or not password:
            error = "Enter your username or email and your password."
        elif len(identifier) > 254 or len(password) > 1024:
            error = INVALID_MESSAGE
        else:
            user = query_one(
                "SELECT id, password_hash, failed_login_attempts, "
                "       (locked_until IS NOT NULL AND locked_until > NOW()) AS is_locked, "
                "       GREATEST(CEIL(TIMESTAMPDIFF(SECOND, NOW(), locked_until) / 60), 1) AS lock_minutes "
                "FROM users WHERE username = %s OR email = %s",
                (identifier, identifier.lower()),
            )
            if user is None:
                burn_password_check(password)
                error = INVALID_MESSAGE
            elif user["is_locked"]:
                burn_password_check(password)
                error = f"Too many failed attempts. Try again in {int(user['lock_minutes'])} minute(s)."
            elif not verify_password(user["password_hash"], password):
                limit = current_app.config["MAX_FAILED_LOGINS"]
                if user["failed_login_attempts"] + 1 >= limit:
                    execute(
                        "UPDATE users SET failed_login_attempts = 0, "
                        "locked_until = DATE_ADD(NOW(), INTERVAL %s MINUTE) WHERE id = %s",
                        (current_app.config["LOCKOUT_MINUTES"], user["id"]),
                    )
                else:
                    execute(
                        "UPDATE users SET failed_login_attempts = failed_login_attempts + 1 WHERE id = %s",
                        (user["id"],),
                    )
                error = INVALID_MESSAGE
            else:
                execute(
                    "UPDATE users SET failed_login_attempts = 0, locked_until = NULL, "
                    "last_login_at = NOW() WHERE id = %s",
                    (user["id"],),
                )
                login_user(user)
                flash("Welcome back! You are signed in.", "success")
                return redirect(next_url or url_for("dashboard.index"))

    status = 401 if error and request.method == "POST" else 200
    return render_template("auth/login.html", error=error, identifier=identifier, next_url=next_url), status
