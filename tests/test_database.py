from database.db_connection import check_connection


def test_database_connection(app):
    ok, message = check_connection(app.config)
    assert ok, message
    assert "MySQL" in message


def test_expected_tables_and_columns_exist(db):
    with db.cursor() as cur:
        cur.execute("SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE()")
        tables = {r["TABLE_NAME"] for r in cur.fetchall()}
        assert {"users", "analysis_history", "user_settings"} <= tables
        cur.execute(
            "SELECT COLUMN_NAME FROM information_schema.COLUMNS "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'analysis_history'"
        )
        assert "user_id" in {r["COLUMN_NAME"] for r in cur.fetchall()}
    db.commit()


def test_unique_constraints_on_username_and_email(db):
    with db.cursor() as cur:
        cur.execute(
            "SELECT INDEX_NAME FROM information_schema.STATISTICS "
            "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'users' AND NON_UNIQUE = 0"
        )
        names = {r["INDEX_NAME"] for r in cur.fetchall()}
    db.commit()
    assert {"uq_users_email", "uq_users_username"} <= names


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200 and resp.json["database"] == "ok"
