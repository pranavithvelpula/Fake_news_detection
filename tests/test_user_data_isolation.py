"""User A must never be able to see or change User B's data."""
from tests.conftest import insert_analysis, user_id


def setup_two_users(make_user, db):
    a = make_user("alice")
    b = make_user("bob")
    ua, ub = user_id(db, "alice"), user_id(db, "bob")
    ids_a = [insert_analysis(db, ua, f"Alice story {i}", "REAL" if i % 2 else "FAKE") for i in range(3)]
    ids_b = [insert_analysis(db, ub, f"Bob secret {i}", "NEEDS_VERIFICATION") for i in range(5)]
    return a, b, ua, ub, ids_a, ids_b


def test_dashboards_show_only_own_statistics(make_user, db):
    a, b, *_ = setup_two_users(make_user, db)
    page_a = a.get("/dashboard").get_data(as_text=True)
    page_b = b.get("/dashboard").get_data(as_text=True)
    assert '<div class="value">3</div>' in page_a and '<div class="value">5</div>' not in page_a
    assert '<div class="value">5</div>' in page_b
    assert "Bob secret" not in page_a and "Alice story" not in page_b


def test_history_lists_only_own_records(make_user, db):
    a, b, *_ = setup_two_users(make_user, db)
    ha = a.get("/history").get_data(as_text=True)
    hb = b.get("/history").get_data(as_text=True)
    assert "Alice story" in ha and "Bob secret" not in ha
    assert "Bob secret" in hb and "Alice story" not in hb


def test_search_and_filters_never_cross_users(make_user, db):
    a, b, *_ = setup_two_users(make_user, db)
    assert "Bob secret" not in a.get("/history?q=Bob").get_data(as_text=True)
    assert "No records match" in a.get("/history?q=Bob").get_data(as_text=True)
    assert "Bob secret" not in a.get("/history?prediction=NEEDS_VERIFICATION").get_data(as_text=True)


def test_url_tampering_cannot_open_another_users_record(make_user, db):
    a, b, _, _, ids_a, ids_b = setup_two_users(make_user, db)
    assert a.get(f"/analyze/{ids_a[0]}").status_code == 200
    for other_id in ids_b:
        assert a.get(f"/analyze/{other_id}").status_code == 404
    assert b.get(f"/analyze/{ids_a[0]}").status_code == 404
    assert a.get("/analyze/999999").status_code == 404


def test_user_cannot_delete_another_users_record(make_user, db):
    a, b, _, ub, _, ids_b = setup_two_users(make_user, db)
    resp = a.post(f"/history/{ids_b[0]}/delete")
    assert resp.status_code == 404
    with db.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM analysis_history WHERE user_id = %s", (ub,))
        assert cur.fetchone()["n"] == 5
    db.commit()


def test_user_can_delete_own_record(make_user, db):
    a, _, ua, _, ids_a, _ = setup_two_users(make_user, db)
    resp = a.post(f"/history/{ids_a[0]}/delete")
    assert resp.status_code == 302
    assert a.get(f"/analyze/{ids_a[0]}").status_code == 404
    with db.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM analysis_history WHERE user_id = %s", (ua,))
        assert cur.fetchone()["n"] == 2
    db.commit()


def test_sql_injection_attempts_are_harmless(make_user, db):
    a, *_ = setup_two_users(make_user, db)
    for payload in ["' OR '1'='1", "x%' OR 1=1 --", "'; DROP TABLE users; --", "\\' OR 1=1 #"]:
        resp = a.get("/history", query_string={"q": payload, "prediction": payload, "date_from": payload})
        assert resp.status_code == 200
        assert "Bob secret" not in resp.get_data(as_text=True)
    with db.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM users")
        assert cur.fetchone()["n"] == 2
    db.commit()
    # injection through the login form
    c = a.application.test_client()
    r = c.post("/login", data={"identifier": "' OR '1'='1' -- ", "password": "x"})
    assert r.status_code == 401


def test_profile_updates_only_affect_own_account(make_user, db):
    a, b, *_ = setup_two_users(make_user, db)
    resp = a.post("/profile/details", data={"full_name": "Alice Renamed", "email": "alice.new@example.com"})
    assert resp.status_code == 302
    with db.cursor() as cur:
        cur.execute("SELECT full_name, email FROM users WHERE username = 'bob'")
        bob = cur.fetchone()
    db.commit()
    assert bob["full_name"] == "Alice Example"  # same default name used for both, so unchanged value proves isolation
    assert bob["email"] == "bob@example.com"
    # bob cannot take alice's new e-mail address
    resp = b.post("/profile/details", data={"full_name": "Bob", "email": "alice.new@example.com"})
    assert resp.status_code == 400


def test_analysis_via_web_form_is_saved_for_the_right_user(make_user, db):
    a = make_user("alice")
    b = make_user("bob")
    text = "The finance minister said on Tuesday that parliament approved the budget, according to officials. " * 6
    resp = a.post("/analyze", data={"headline": "Parliament approves budget", "article": text, "model": "logistic_regression"})
    assert resp.status_code == 302
    new_url = resp.headers["Location"]
    assert a.get(new_url).status_code == 200
    assert b.get(new_url).status_code == 404
    ua, ub = user_id(db, "alice"), user_id(db, "bob")
    with db.cursor() as cur:
        cur.execute("SELECT user_id FROM analysis_history")
        assert {r["user_id"] for r in cur.fetchall()} == {ua}
    db.commit()
    assert "Parliament approves budget" not in b.get("/history").get_data(as_text=True)
    assert ub != ua


def test_foreign_keys_and_cascade(make_user, db):
    a, _, ua, _, *_ = setup_two_users(make_user, db)
    with db.cursor() as cur:
        cur.execute(
            "SELECT TABLE_NAME, REFERENCED_TABLE_NAME FROM information_schema.KEY_COLUMN_USAGE "
            "WHERE TABLE_SCHEMA = DATABASE() AND REFERENCED_TABLE_NAME = 'users'"
        )
        fks = {r["TABLE_NAME"] for r in cur.fetchall()}
        assert fks == {"analysis_history", "user_settings"}
        cur.execute("DELETE FROM users WHERE id = %s", (ua,))
        cur.execute("SELECT COUNT(*) AS n FROM analysis_history WHERE user_id = %s", (ua,))
        assert cur.fetchone()["n"] == 0
    db.commit()
