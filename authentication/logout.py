"""Logout: POST-only (with CSRF token) so another website cannot sign a user out."""
from flask import Blueprint, flash, g, redirect, request, url_for

from .utils import logout_user

bp = Blueprint("logout", __name__)


@bp.route("/logout", methods=["GET", "POST"])
def logout():
    if request.method == "POST":
        was_signed_in = g.get("user") is not None
        logout_user()  # clears the whole session
        if was_signed_in:
            flash("You have been signed out.", "success")
        return redirect(url_for("login.login"))
    # A plain link or typed URL must not sign anyone out.
    return redirect(url_for("dashboard.index") if g.get("user") else url_for("login.login"))
