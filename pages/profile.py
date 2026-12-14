"""User profile: account details, password change and analysis preferences."""
from flask import Blueprint, flash, g, redirect, render_template, request, url_for

from authentication.utils import (
    hash_password,
    refresh_session_version,
    validate_email,
    validate_full_name,
    validate_new_password,
    verify_password,
)
from authentication.utils import login_required
from database.db_connection import execute, query_one
from src.prediction import get_predictor

from .common import get_user_settings, to_int

bp = Blueprint("profile", __name__)


def _render(errors=None, form=None, status=200, open_section=None):
    uid = g.user["id"]
    stats = query_one(
        "SELECT COUNT(*) AS total, MAX(created_at) AS last_analysis FROM analysis_history WHERE user_id = %s", (uid,)
    )
    return (
        render_template(
            "app/profile.html",
            errors=errors or {},
            form=form or {},
            settings=get_user_settings(uid),
            models=get_predictor().available_models(),
            stats=stats,
            open_section=open_section,
        ),
        status,
    )


@bp.route("/profile")
@login_required
def index():
    return _render()


@bp.route("/profile/details", methods=["POST"])
@login_required
def update_details():
    full_name, name_err = validate_full_name(request.form.get("full_name", ""))
    email, email_err = validate_email(request.form.get("email", ""))
    errors = {}
    if name_err:
        errors["full_name"] = name_err
    if email_err:
        errors["email"] = email_err
    if not errors and query_one("SELECT id FROM users WHERE email = %s AND id <> %s", (email, g.user["id"])):
        errors["email"] = "Another account already uses this email address."
    if errors:
        return _render(errors, {"full_name": full_name, "email": email}, 400, "details")
    execute("UPDATE users SET full_name = %s, email = %s WHERE id = %s", (full_name, email, g.user["id"]))
    flash("Your details were updated.", "success")
    return redirect(url_for("profile.index"))


@bp.route("/profile/password", methods=["POST"])
@login_required
def change_password():
    current = request.form.get("current_password", "")
    new = request.form.get("new_password", "")
    confirm = request.form.get("confirm_password", "")
    errors = {}
    if not verify_password(g.user["password_hash"], current):
        errors["current_password"] = "Your current password is incorrect."
    else:
        err = validate_new_password(new, confirm, g.user["username"], g.user["email"])
        if err:
            errors["confirm_password" if "match" in err else "new_password"] = err
        elif verify_password(g.user["password_hash"], new):
            errors["new_password"] = "Choose a password that is different from your current one."
    if errors:
        return _render(errors, status=400, open_section="password")
    new_hash = hash_password(new)
    execute(
        "UPDATE users SET password_hash = %s, failed_login_attempts = 0, locked_until = NULL WHERE id = %s",
        (new_hash, g.user["id"]),
    )
    refresh_session_version(new_hash)  # keeps this browser signed in; every other session is ended
    flash("Password changed. Other devices have been signed out.", "success")
    return redirect(url_for("profile.index"))


@bp.route("/profile/preferences", methods=["POST"])
@login_required
def update_preferences():
    model = request.form.get("preferred_model", "auto")
    threshold = to_int(request.form.get("threshold"), -1)
    valid_models = {"auto"} | {m["key"] for m in get_predictor().available_models()}
    errors = {}
    if model not in valid_models:
        errors["preferred_model"] = "Choose one of the listed models."
    if not 50 <= threshold <= 99:
        errors["threshold"] = "Enter a whole number between 50 and 99."
    if errors:
        return _render(errors, {"preferred_model": model, "threshold": request.form.get("threshold", "")}, 400, "preferences")
    execute(
        "INSERT INTO user_settings (user_id, preferred_model, verification_threshold) VALUES (%s, %s, %s) "
        "ON DUPLICATE KEY UPDATE preferred_model = VALUES(preferred_model), "
        "verification_threshold = VALUES(verification_threshold)",
        (g.user["id"], model, threshold / 100),
    )
    flash("Preferences saved.", "success")
    return redirect(url_for("profile.index"))
