"""Shared authentication helpers: validation, password hashing, session handling."""
from __future__ import annotations

import hashlib
import re
from functools import wraps
from urllib.parse import urlparse

from flask import current_app, flash, g, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from database.db_connection import query_one

# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #
USERNAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.]{2,29}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$")

# A short list of the most frequently breached passwords (case-insensitive).
COMMON_PASSWORDS = frozenset(
    {
        "password", "password1", "password123", "passw0rd", "p@ssw0rd", "p@ssword1", "qwerty123", "qwertyuiop",
        "123456789", "1234567890", "12345678", "iloveyou", "admin123", "welcome1", "welcome123", "letmein123",
        "abc12345", "changeme", "changeme123", "test1234", "football1", "monkey123", "dragon123", "master123",
    }
)

CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def validate_full_name(value: str) -> tuple[str, str | None]:
    name = re.sub(r"\s+", " ", (value or "").strip())
    if not name:
        return name, "Enter your full name."
    if not 2 <= len(name) <= 100:
        return name, "Full name must be between 2 and 100 characters."
    if not any(ch.isalpha() for ch in name) or any(not (ch.isalpha() or ch in " .'-") for ch in name):
        return name, "Full name may contain letters, spaces, apostrophes, hyphens and full stops only."
    return name, None


def validate_email(value: str) -> tuple[str, str | None]:
    email = (value or "").strip().lower()
    if not email:
        return email, "Enter your email address."
    if len(email) > 254 or not EMAIL_RE.match(email):
        return email, "Enter a valid email address, for example name@example.com."
    return email, None


def validate_username(value: str) -> tuple[str, str | None]:
    username = (value or "").strip()
    if not username:
        return username, "Choose a username."
    if not USERNAME_RE.match(username):
        return username, "Username must be 3-30 characters, start with a letter, and use only letters, numbers, underscores or dots."
    return username, None


def password_problems(password: str, username: str = "", email: str = "") -> list[str]:
    """Return a list of unmet password rules (empty list = password accepted)."""
    problems = []
    password = password or ""
    if len(password) < 8:
        problems.append("at least 8 characters")
    if len(password) > 128:
        problems.append("no more than 128 characters")
    if not re.search(r"[a-z]", password):
        problems.append("a lowercase letter")
    if not re.search(r"[A-Z]", password):
        problems.append("an uppercase letter")
    if not re.search(r"\d", password):
        problems.append("a number")
    if not re.search(r"[^A-Za-z0-9]", password):
        problems.append("a special character (for example ! @ # $ %)")
    return problems


def validate_new_password(password: str, confirm: str, username: str = "", email: str = "") -> str | None:
    """Full password policy. Returns an error message or ``None``."""
    problems = password_problems(password, username, email)
    if problems:
        return "Password must include " + ", ".join(problems) + "."
    if CONTROL_CHARS_RE.search(password):
        return "Password contains invalid characters."
    lowered = password.lower()
    if lowered in COMMON_PASSWORDS:
        return "That password is too common. Choose something harder to guess."
    if username and len(username) >= 3 and username.lower() in lowered:
        return "Password must not contain your username."
    local_part = email.split("@")[0] if email else ""
    if local_part and len(local_part) >= 4 and local_part.lower() in lowered:
        return "Password must not contain the first part of your email address."
    if password != confirm:
        return "Password and confirmation do not match."
    return None


# --------------------------------------------------------------------------- #
# Password hashing
# --------------------------------------------------------------------------- #
def hash_password(password: str) -> str:
    return generate_password_hash(password, method=current_app.config["PASSWORD_HASH_METHOD"])


def verify_password(password_hash: str, password: str) -> bool:
    return check_password_hash(password_hash, password)


def burn_password_check(password: str) -> None:
    """Spend the same time as a real check so unknown usernames cannot be detected by timing."""
    cache = current_app.extensions.setdefault("dummy_hash", {})
    method = current_app.config["PASSWORD_HASH_METHOD"]
    if method not in cache:
        cache[method] = generate_password_hash("not-a-real-password", method=method)
    check_password_hash(cache[method], password)


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #
def _session_version(password_hash: str) -> str:
    """Changes whenever the password changes, which invalidates all older sessions."""
    return hashlib.sha256(password_hash.encode("utf-8")).hexdigest()[:20]


def login_user(user: dict) -> None:
    """Start a fresh session (any old session data is discarded to prevent session fixation)."""
    session.clear()
    session["user_id"] = int(user["id"])
    session["sv"] = _session_version(user["password_hash"])
    session.permanent = True


def refresh_session_version(password_hash: str) -> None:
    session["sv"] = _session_version(password_hash)


def logout_user() -> None:
    session.clear()


def load_logged_in_user() -> None:
    """``before_request`` hook: put the signed-in user (or ``None``) on ``g.user``."""
    g.user = None
    user_id = session.get("user_id")
    if user_id is None:
        return
    user = query_one(
        "SELECT id, full_name, email, username, password_hash, created_at, last_login_at "
        "FROM users WHERE id = %s",
        (user_id,),
    )
    if user is None or session.get("sv") != _session_version(user["password_hash"]):
        # Account deleted, or the password was changed elsewhere: end this session.
        session.clear()
        return
    g.user = user


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.get("user") is None:
            flash("Please sign in to continue.", "info")
            next_url = request.full_path.rstrip("?") if request.method == "GET" else None
            return redirect(url_for("login.login", next=next_url) if next_url else url_for("login.login"))
        return view(*args, **kwargs)

    return wrapped


def anonymous_only(view):
    """Signed-in users have no business on the login/registration pages."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.get("user") is not None:
            return redirect(url_for("dashboard.index"))
        return view(*args, **kwargs)

    return wrapped


def safe_next_url(target: str | None) -> str | None:
    """Only allow redirects to paths on this site (prevents open-redirect attacks)."""
    if not target:
        return None
    parsed = urlparse(target)
    if parsed.scheme or parsed.netloc or not target.startswith("/") or target.startswith("//") or "\\" in target:
        return None
    return target
