"""Shared pytest fixtures.

The tests use a SEPARATE MySQL database (TEST_DB_NAME, default ``fake_news_db_test``)
that is created and wiped automatically, so your real data is never touched.
They need MySQL running and valid DB_* values in .env.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import create_app  # noqa: E402
from config import TestConfig  # noqa: E402
from database.db_connection import connect  # noqa: E402
from database.init_db import create_database  # noqa: E402

STRONG_PASSWORD = "Str0ng!Passw0rd"


@pytest.fixture(scope="session")
def app():
    create_database(TestConfig, drop_existing=True)
    application = create_app(test=True)
    yield application


@pytest.fixture(autouse=True)
def clean_database(app):
    conn = connect(app.config)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM analysis_history")
        cur.execute("DELETE FROM user_settings")
        cur.execute("DELETE FROM users")
    conn.commit()
    conn.close()
    yield


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def db(app):
    conn = connect(app.config)
    yield conn
    conn.close()


def register(client, username="alice", email=None, password=STRONG_PASSWORD, full_name="Alice Example", **extra):
    data = {
        "full_name": full_name,
        "email": email or f"{username}@example.com",
        "username": username,
        "password": password,
        "confirm_password": extra.pop("confirm_password", password),
    }
    data.update(extra)
    return client.post("/register", data=data)


def login(client, identifier="alice", password=STRONG_PASSWORD):
    return client.post("/login", data={"identifier": identifier, "password": password})


@pytest.fixture
def make_user(app):
    """Returns a function that registers + logs in a brand-new user on a fresh client."""

    def _make(username, **kw):
        c = app.test_client()
        assert register(c, username, **kw).status_code == 302
        assert login(c, username, kw.get("password", STRONG_PASSWORD)).status_code == 302
        return c

    return _make


def user_id(db, username):
    with db.cursor() as cur:
        cur.execute("SELECT id FROM users WHERE username = %s", (username,))
        db.commit()
        return cur.fetchone()["id"]


def insert_analysis(db, uid, headline="Headline", prediction="REAL", confidence=95.0, text="Body text of the article."):
    with db.cursor() as cur:
        cur.execute(
            "INSERT INTO analysis_history (user_id, headline, article_text, prediction, model_prediction, confidence, "
            "prob_real, prob_fake, model_used, word_count, explanation) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (uid, headline, text, prediction, "FAKE" if prediction == "FAKE" else "REAL", confidence,
             100 - confidence if prediction != "FAKE" else 100 - confidence, confidence, "Test model", 5, "{}"),
        )
        new_id = cur.lastrowid
    db.commit()
    return new_id
