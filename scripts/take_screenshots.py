"""End-to-end browser test that also captures the screenshots in docs/screenshots.

Requires the optional Playwright package:
    pip install playwright && playwright install chromium
Start the app first (python app.py), then:
    python scripts/take_screenshots.py http://127.0.0.1:5000
It registers two throw-away users (e2e_alice / e2e_bob) through the normal Registration page.
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5000").rstrip("/")
OUT = Path(__file__).resolve().parent.parent / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
SAMPLES = json.loads((Path(__file__).resolve().parent.parent / "tests" / "data" / "sample_articles.json").read_text(encoding="utf-8"))
REAL = next(s for s in SAMPLES if s["label"] == "REAL")
FAKE = next(s for s in SAMPLES if s["label"] == "FAKE")
PW = "Str0ng!Passw0rd"
results = []


def check(name, condition):
    results.append((name, bool(condition)))
    print(("PASS  " if condition else "FAIL  ") + name)


def register(page, username, name):
    page.goto(f"{BASE}/register")
    page.fill("#full_name", name)
    page.fill("#email", f"{username}@example.com")
    page.fill("#username", username)
    page.fill("#password", PW)
    page.fill("#confirm_password", PW)
    page.click("button[type=submit]")


def sign_in(page, ident, pw=PW):
    page.goto(f"{BASE}/login")
    page.fill("#identifier", ident)
    page.fill("#password", pw)
    page.click("button[type=submit]")


def analyze(page, headline, article, model="auto"):
    page.goto(f"{BASE}/analyze")
    page.fill("#headline", headline)
    page.fill("#article", article)
    page.select_option("#model", model)
    page.click("main form button[type=submit]")
    try:
        page.wait_for_url("**/analyze/*", timeout=60000)
    except Exception:
        print("ANALYZE FAILED at", page.url, "->", page.inner_text("main")[:400])
        raise


with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx_a = browser.new_context(viewport={"width": 1366, "height": 860})
    ctx_b = browser.new_context(viewport={"width": 1366, "height": 860})
    a, b = ctx_a.new_page(), ctx_b.new_page()
    errors = []
    for pg in (a, b):
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)

    a.goto(f"{BASE}/register"); a.screenshot(path=OUT / "01_register.png")
    a.fill("#full_name", "Alice Example"); a.fill("#email", "alice@example"); a.fill("#username", "e2e_alice")
    a.fill("#password", "weak"); a.fill("#confirm_password", "weak"); a.click("button[type=submit]")
    check("weak registration is rejected with messages", "valid email" in a.content() and "Password must include" in a.content())
    a.screenshot(path=OUT / "02_register_errors.png")

    register(a, "e2e_alice", "Alice Example")
    check("registration redirects to login", a.url.endswith("/login"))
    register(b, "e2e_bob", "Bob Example")
    check("second user registers independently", b.url.endswith("/login"))
    register(b, "e2e_alice", "Someone Else")
    check("duplicate username rejected", "already taken" in b.content())

    sign_in(a, "e2e_alice", "Wrong!Pass123")
    check("invalid login shows error", "Invalid username/email or password." in a.content())
    a.screenshot(path=OUT / "03_login_error.png")
    sign_in(a, "e2e_alice")
    check("alice signs in (username)", a.url.endswith("/dashboard"))
    sign_in(b, "e2e_bob@example.com")
    check("bob signs in (email)", b.url.endswith("/dashboard"))
    a.goto(f"{BASE}/dashboard"); a.screenshot(path=OUT / "04_dashboard_empty.png")

    a.goto(f"{BASE}/analyze"); a.screenshot(path=OUT / "05_analysis_form.png")
    analyze(a, REAL["title"], REAL["text"], "logistic_regression")
    a.wait_for_timeout(900)
    real_url = a.url
    check("real-style article gets a result page", "Model prediction" in a.content())
    a.screenshot(path=OUT / "06_result_real.png", full_page=True)
    analyze(a, FAKE["title"], FAKE["text"], "auto")
    a.wait_for_timeout(900)
    check("fake-style article gets a result page", "Model prediction" in a.content())
    a.screenshot(path=OUT / "07_result_fake.png", full_page=True)
    analyze(a, "Mystery as aliens reportedly land in capital", "", "auto")
    a.wait_for_timeout(900)
    check("headline-only input needs verification", "Needs verification" in a.content())
    a.screenshot(path=OUT / "08_result_needs_verification.png", full_page=True)

    analyze(b, "Bob private article about taxes", REAL["text"], "logistic_regression")
    b_url = b.url

    a.goto(f"{BASE}/dashboard"); a.wait_for_timeout(900)
    check("alice dashboard counts only her 3 analyses", a.inner_text(".stat.s-total .value").strip() == "3")
    a.screenshot(path=OUT / "09_dashboard.png", full_page=True)
    b.goto(f"{BASE}/dashboard")
    check("bob dashboard counts only his 1 analysis", b.inner_text(".stat.s-total .value").strip() == "1")

    resp = b.goto(real_url)
    check("bob cannot open alice's record via URL (404)", resp.status == 404)
    b.screenshot(path=OUT / "10_cross_user_404.png")
    check("alice cannot open bob's record via URL (404)", a.goto(b_url).status == 404)
    a.goto(f"{BASE}/history")
    check("alice history hides bob's data", "Bob private" not in a.content())

    a.goto(f"{BASE}/history"); a.screenshot(path=OUT / "11_history.png", full_page=True)
    a.fill("#q", "aliens"); a.click(".filters button[type=submit]")
    check("history search filters rows", a.locator("tbody tr").count() == 1)
    a.screenshot(path=OUT / "12_history_search.png")
    a.goto(f"{BASE}/history")
    a.once("dialog", lambda d: d.accept())
    a.locator("tbody tr").first.locator("button:has-text('Delete')").click()
    a.wait_for_load_state()
    check("delete removes one history entry", a.locator("tbody tr").count() == 2)

    a.goto(f"{BASE}/model-performance"); a.wait_for_timeout(1200)
    check("performance page shows metrics", "Confusion matrices" in a.content())
    a.screenshot(path=OUT / "13_model_performance.png", full_page=True)
    a.goto(f"{BASE}/profile"); a.screenshot(path=OUT / "14_profile.png", full_page=True)

    a.fill("#full_name", "Alice Updated")
    a.click("#details button[type=submit]")
    check("profile name update works", "Alice Updated" in a.content())

    mobile = browser.new_context(viewport={"width": 390, "height": 844})
    m = mobile.new_page()
    sign_in(m, "e2e_alice")
    m.wait_for_timeout(500); m.screenshot(path=OUT / "15_mobile_dashboard.png")

    a.click("form[action='/logout'] button")
    check("logout returns to login", a.url.endswith("/login"))
    a.goto(f"{BASE}/dashboard")
    check("dashboard blocked after logout", "/login" in a.url)
    a.go_back()
    check("back button after logout does not reveal private page", "/login" in a.url or "Welcome" not in a.content())
    check("no browser console/JS errors", not errors)
    if errors:
        print(errors)
    browser.close()

failed = [n for n, ok in results if not ok]
print(f"\n{len(results) - len(failed)}/{len(results)} end-to-end checks passed")
sys.exit(1 if failed else 0)
