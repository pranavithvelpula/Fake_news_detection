"""Registration: every person creates their own account."""
from flask import Blueprint, current_app, flash, redirect, render_template, request, url_for
from pymysql.err import IntegrityError

from database.db_connection import get_db, query_one

from .utils import (
    anonymous_only,
    hash_password,
    validate_email,
    validate_full_name,
    validate_new_password,
    validate_username,
)

bp = Blueprint("register", __name__)


@bp.route("/register", methods=["GET", "POST"])
@anonymous_only
def register():
    form, errors = {}, {}
    if request.method == "POST":
        full_name, err = validate_full_name(request.form.get("full_name", ""))
        if err:
            errors["full_name"] = err
        email, err = validate_email(request.form.get("email", ""))
        if err:
            errors["email"] = err
        username, err = validate_username(request.form.get("username", ""))
        if err:
            errors["username"] = err
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")
        err = validate_new_password(password, confirm, username, email)
        if err:
            errors["confirm_password" if "match" in err else "password"] = err
        form = {"full_name": full_name, "email": email, "username": username}

        # Duplicate checks (parameterised queries).
        if "email" not in errors and query_one("SELECT id FROM users WHERE email = %s", (email,)):
            errors["email"] = "An account with this email address already exists."
        if "username" not in errors and query_one("SELECT id FROM users WHERE username = %s", (username,)):
            errors["username"] = "That username is already taken. Try another one."

        if not errors:
            db = get_db()
            try:
                with db.cursor() as cur:
                    cur.execute(
                        "INSERT INTO users (full_name, email, username, password_hash) VALUES (%s, %s, %s, %s)",
                        (full_name, email, username, hash_password(password)),
                    )
                    cur.execute("INSERT INTO user_settings (user_id) VALUES (%s)", (cur.lastrowid,))
                db.commit()
            except IntegrityError as exc:
                # Two people registering the same name at the same moment.
                db.rollback()
                if "uq_users_email" in str(exc):
                    errors["email"] = "An account with this email address already exists."
                else:
                    errors["username"] = "That username is already taken. Try another one."
            except Exception:
                db.rollback()
                current_app.logger.exception("Registration failed")
                errors["form"] = "We could not create your account right now. Please try again."
            else:
                flash("Account created. Sign in with your new username and password.", "success")
                return redirect(url_for("login.login"))

        if errors:
            return render_template("auth/register.html", errors=errors, form=form), 400
    return render_template("auth/register.html", errors=errors, form=form)
