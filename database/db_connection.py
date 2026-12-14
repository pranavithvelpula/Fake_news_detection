"""MySQL access layer.

* One connection per request, stored on ``flask.g`` and closed automatically.
* Every query helper takes a SQL string with ``%s`` placeholders plus a tuple
  of parameters - values are NEVER formatted into the SQL text, which is what
  prevents SQL injection.
"""
from __future__ import annotations

import pymysql
from flask import current_app, g
from pymysql.cursors import DictCursor


def connect(config, with_database: bool = True):
    """Open a new MySQL connection from a config mapping/object."""
    get = config.get if hasattr(config, "get") else (lambda k, d=None: getattr(config, k, d))
    kwargs = dict(
        host=get("DB_HOST"),
        port=int(get("DB_PORT")),
        user=get("DB_USER"),
        password=get("DB_PASSWORD"),
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=False,
        connect_timeout=5,
    )
    if with_database:
        kwargs["database"] = get("DB_NAME")
    return pymysql.connect(**kwargs)


def get_db():
    """Return this request's connection (opened on first use)."""
    if "db" not in g:
        g.db = connect(current_app.config)
    return g.db


def close_db(_exc=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        try:
            db.close()
        except pymysql.Error:
            pass


def query_one(sql: str, params: tuple = ()):
    with get_db().cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def query_all(sql: str, params: tuple = ()):
    with get_db().cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def execute(sql: str, params: tuple = ()):
    """Run an INSERT/UPDATE/DELETE and commit. Returns ``(last_insert_id, affected_rows)``."""
    db = get_db()
    try:
        with db.cursor() as cur:
            cur.execute(sql, params)
            result = (cur.lastrowid, cur.rowcount)
        db.commit()
        return result
    except Exception:
        db.rollback()
        raise


def init_app(app) -> None:
    app.teardown_appcontext(close_db)


def check_connection(config) -> tuple[bool, str]:
    """Used by the start-up check and the tests: can we reach MySQL and the database?"""
    try:
        conn = connect(config)
        with conn.cursor() as cur:
            cur.execute("SELECT VERSION() AS v")
            version = cur.fetchone()["v"]
        conn.close()
        return True, f"Connected to MySQL {version}"
    except pymysql.Error as exc:
        return False, f"{exc.__class__.__name__}: {exc}"
