"""Create the MySQL database and tables.

Usage (from the project folder, with the virtual environment active):

    python database/init_db.py

The script reads DB_HOST / DB_PORT / DB_USER / DB_PASSWORD / DB_NAME from .env,
creates the database if it does not exist, then runs database/schema.sql.
It is safe to run more than once (it only creates what is missing) and it never
creates any user accounts.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pymysql  # noqa: E402

from config import Config  # noqa: E402
from database.db_connection import connect  # noqa: E402

SCHEMA_FILE = Path(__file__).with_name("schema.sql")
_VALID_DB_NAME = re.compile(r"^[A-Za-z0-9_]{1,64}$")


def _statements(sql_text: str):
    """Split schema.sql into statements (comments removed)."""
    cleaned = "\n".join(line.split("-- ")[0] if "-- " in line else line for line in sql_text.splitlines()
                        if not line.strip().startswith("--"))
    for stmt in cleaned.split(";"):
        stmt = stmt.strip()
        if stmt:
            yield stmt


def create_database(config=Config, drop_existing: bool = False) -> None:
    """Create ``config.DB_NAME`` (if needed) and all tables."""
    name = config.DB_NAME
    if not _VALID_DB_NAME.match(name):
        raise ValueError("DB_NAME may only contain letters, digits and underscores.")

    server = connect(config, with_database=False)
    try:
        with server.cursor() as cur:
            if drop_existing:
                cur.execute(f"DROP DATABASE IF EXISTS `{name}`")  # name validated above
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS `{name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
        server.commit()
    finally:
        server.close()

    conn = connect(config)
    try:
        with conn.cursor() as cur:
            for stmt in _statements(SCHEMA_FILE.read_text(encoding="utf-8")):
                cur.execute(stmt)
        conn.commit()
    finally:
        conn.close()


def main() -> int:
    if not Config.DB_USER:
        print("ERROR: DB_USER is empty. Create your .env file first (python scripts/create_env.py).")
        return 1
    try:
        create_database(Config)
    except pymysql.err.OperationalError as exc:
        print(f"ERROR: could not connect to MySQL: {exc}")
        print("Check that MySQL is running and that DB_HOST, DB_PORT, DB_USER and DB_PASSWORD in .env are correct.")
        return 1
    except pymysql.Error as exc:
        print(f"ERROR: database setup failed: {exc}")
        return 1
    print(f"OK: database '{Config.DB_NAME}' is ready (tables: users, user_settings, analysis_history).")
    print("No accounts were created - open the app and use the Register page to create yours.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
