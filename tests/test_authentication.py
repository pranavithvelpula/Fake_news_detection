import re

import pytest

from tests.conftest import STRONG_PASSWORD, login, register

PROTECTED = ["/dashboard", "/analyze", "/model-performance", "/history", "/profile"]


def count_users(db):
    with db.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM users")
        n = cur.fetchone()["n"]
    db.commit()
    return n


def test_fresh_database_has_no_default_accounts(db):
    assert count_users(db) == 0


def test_register_creates_account_with_hashed_password(client, db):
    resp = register(client)
    assert resp.status_code == 302 and resp.headers["Location"].endswith("/login")
    with db.cursor() as cur:
        cur.execute("SELECT * FROM users WHERE username = 'alice'")
        row = cur.fetchone()
        cur.execute("SELECT * FROM user_settings WHERE user_id = %s", (row["id"],))
        settings = cur.fetchone()
    db.commit()
    assert row["password_hash"] != STRONG_PASSWORD
    assert STRONG_PASSWORD not in row["password_hash"]
    assert row["password_hash"].startswith("pbkdf2:sha256")
    assert settings["preferred_model"] == "auto"


def test_every_user_registers_independently(client, db):
    for name in ("alice", "bob", "carol"):
        assert register(client, name).status_code == 302
    assert count_users(db) == 3


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"password": "short1!"}, "at least 8 characters"),
        ({"password": "alllowercase1!"}, "uppercase"),
        ({"password": "NoNumbers!!"}, "number"),
        ({"password": "NoSpecial123"}, "special character"),
        ({"password": "Password123!x", "confirm_password": "Different123!"}, "do not match"),
        ({"password": "Alice!2024aa"}, "username"),
        ({"email": "not-an-email"}, "valid email"),
        ({"username": "1bad"}, "Username must"),
        ({"username": "a b"}, "Username must"),
        ({"full_name": "X"}, "Full name"),
        ({"full_name": "<script>"}, "Full name"),
    ],
)
def test_registration_validation(client, db, kwargs, fragment):
    resp = register(client, **kwargs)
    assert resp.status_code == 400
    assert fragment in resp.get_data(as_text=True)
    assert count_users(db) == 0


def test_duplicate_username_and_email_rejected(client, db):
    register(client, "alice")
    r = register(client, "ALICE", email="other@example.com")
    assert r.status_code == 400 and "already taken" in r.get_data(as_text=True)
    r = register(client, "alice2", email="ALICE@example.com")
    assert r.status_code == 400 and "already exists" in r.get_data(as_text=True)
    assert count_users(db) == 1


def test_login_with_username_and_email(client, app):
    register(client, "alice")
    c1, c2 = app.test_client(), app.test_client()
    assert login(c1, "alice").status_code == 302
    assert login(c2, "Alice@Example.com").status_code == 302
    assert c1.get("/dashboard").status_code == 200
    assert c2.get("/dashboard").status_code == 200


def test_invalid_credentials_give_same_generic_error(client):
    register(client, "alice")
    wrong_pw = login(client, "alice", "Wrong!Pass123")
    unknown = login(client, "nobody", "Wrong!Pass123")
    for resp in (wrong_pw, unknown):
        assert resp.status_code == 401
        assert "Invalid username/email or password." in resp.get_data(as_text=True)
    assert client.get("/dashboard").status_code == 302  # still signed out


def test_account_locks_after_repeated_failures(client):
    register(client, "alice")
    for _ in range(5):
        login(client, "alice", "Wrong!Pass123")
    resp = login(client, "alice", STRONG_PASSWORD)  # even the right password is refused while locked
    assert resp.status_code == 401
    assert "Too many failed attempts" in resp.get_data(as_text=True)


@pytest.mark.parametrize("path", PROTECTED)
def test_pages_require_login(client, path):
    resp = client.get(path)
    assert resp.status_code == 302
    assert "/login" in resp.headers["Location"]


def test_logout_ends_session(client):
    register(client)
    login(client)
    assert client.get("/dashboard").status_code == 200
    assert client.get("/logout").status_code == 302  # GET must not log out
    assert client.get("/dashboard").status_code == 200
    resp = client.post("/logout")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]
    for path in PROTECTED:
        assert client.get(path).status_code == 302


def test_login_page_redirects_when_signed_in(client):
    register(client)
    login(client)
    assert client.get("/login").status_code == 302


def test_open_redirect_is_blocked(client):
    register(client)
    resp = client.post("/login", data={"identifier": "alice", "password": STRONG_PASSWORD, "next": "https://evil.example"})
    assert resp.headers["Location"].endswith("/dashboard")
    c2 = client.application.test_client()
    resp = c2.post("/login", data={"identifier": "alice", "password": STRONG_PASSWORD, "next": "/history"})
    assert resp.headers["Location"].endswith("/history")


def test_session_cookie_flags(client):
    register(client)
    resp = login(client)
    cookie = resp.headers.get("Set-Cookie", "")
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie


def test_pages_are_not_cached(client):
    register(client)
    login(client)
    assert "no-store" in client.get("/dashboard").headers["Cache-Control"]


def test_password_change_signs_out_other_sessions(app, client):
    register(client)
    login(client)
    other = app.test_client()
    login(other)
    new_pw = "N3w!Secret#Pass"
    resp = client.post("/profile/password", data={"current_password": STRONG_PASSWORD, "new_password": new_pw, "confirm_password": new_pw})
    assert resp.status_code == 302
    assert client.get("/dashboard").status_code == 200       # this browser stays signed in
    assert other.get("/dashboard").status_code == 302        # the other one is signed out
    fresh = app.test_client()
    assert login(fresh, "alice", STRONG_PASSWORD).status_code == 401
    assert login(fresh, "alice", new_pw).status_code == 302


def test_password_change_requires_current_password(client):
    register(client)
    login(client)
    resp = client.post("/profile/password", data={"current_password": "Wrong!Pass123", "new_password": "N3w!Secret#Pass", "confirm_password": "N3w!Secret#Pass"})
    assert resp.status_code == 400 and "current password is incorrect" in resp.get_data(as_text=True)


def test_csrf_is_enforced_in_real_configuration(app):
    from app import create_app

    strict = create_app(test=True, overrides={"WTF_CSRF_ENABLED": True})
    c = strict.test_client()
    resp = c.post("/register", data={"full_name": "A B", "email": "a@b.co", "username": "abc", "password": STRONG_PASSWORD, "confirm_password": STRONG_PASSWORD})
    assert resp.status_code == 400
    page = c.get("/register").get_data(as_text=True)
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    ok = c.post("/register", data={"csrf_token": token, "full_name": "A B", "email": "a@b.co", "username": "abc", "password": STRONG_PASSWORD, "confirm_password": STRONG_PASSWORD})
    assert ok.status_code == 302
