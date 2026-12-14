import pytest

from tests.conftest import insert_analysis, user_id

PAGES = {
    "/dashboard": "Welcome",
    "/analyze": "News Analysis",
    "/model-performance": "Model Performance",
    "/history": "Analysis History",
    "/profile": "User Profile",
}


@pytest.mark.parametrize("path,marker", PAGES.items())
def test_each_page_loads_for_signed_in_user(make_user, path, marker):
    c = make_user("alice")
    resp = c.get(path)
    assert resp.status_code == 200
    assert marker in resp.get_data(as_text=True)


def test_sidebar_links_every_page(make_user):
    html = make_user("alice").get("/dashboard").get_data(as_text=True)
    for path in PAGES:
        assert f'href="{path}"' in html
    assert 'action="/logout"' in html


def test_public_pages_and_unknown_urls(client):
    assert client.get("/login").status_code == 200
    assert client.get("/register").status_code == 200
    assert client.get("/").status_code == 302
    assert client.get("/no-such-page").status_code == 404


def test_new_user_sees_empty_states(make_user):
    c = make_user("alice")
    assert "haven't analysed anything yet" in c.get("/dashboard").get_data(as_text=True)
    assert "No history yet" in c.get("/history").get_data(as_text=True)


def test_history_search_filter_and_pagination(make_user, db):
    c = make_user("alice")
    uid = user_id(db, "alice")
    for i in range(23):
        insert_analysis(db, uid, f"Story number {i}", "FAKE" if i % 2 else "REAL")
    page1 = c.get("/history").get_data(as_text=True)
    assert "Page 1 of 3" in page1
    assert "Story number 22" in page1 and "Story number 0<" not in page1
    assert "Story number 7" in c.get("/history?q=number 7").get_data(as_text=True)
    fake_only = c.get("/history?prediction=FAKE&page=1").get_data(as_text=True)
    assert "badge-real" not in fake_only
    assert c.get("/history?page=999").status_code == 200


def test_analyze_validation_errors(make_user):
    c = make_user("alice")
    assert c.post("/analyze", data={"headline": "", "article": ""}).status_code == 400
    assert c.post("/analyze", data={"headline": "x" * 400, "article": "text here"}).status_code == 400
    assert c.post("/analyze", data={"headline": "Fine headline", "article": "body " * 5, "model": "bogus"}).status_code == 400


def test_preferences_validation(make_user):
    c = make_user("alice")
    assert c.post("/profile/preferences", data={"preferred_model": "auto", "threshold": "10"}).status_code == 400
    assert c.post("/profile/preferences", data={"preferred_model": "auto", "threshold": "90"}).status_code == 302
    assert 'value="90"' in c.get("/profile").get_data(as_text=True)
