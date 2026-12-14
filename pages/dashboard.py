"""Home dashboard: statistics for the signed-in user only."""
from datetime import timedelta

from flask import Blueprint, g, render_template

from authentication.utils import login_required
from database.db_connection import query_all, query_one

from .common import to_int

bp = Blueprint("dashboard", __name__)


@bp.route("/dashboard")
@login_required
def index():
    uid = g.user["id"]  # every query below is restricted to this id

    stats = query_one(
        "SELECT COUNT(*) AS total, "
        "       COALESCE(SUM(prediction = 'REAL'), 0) AS real_count, "
        "       COALESCE(SUM(prediction = 'FAKE'), 0) AS fake_count, "
        "       COALESCE(SUM(prediction = 'NEEDS_VERIFICATION'), 0) AS verify_count, "
        "       AVG(confidence) AS avg_confidence "
        "FROM analysis_history WHERE user_id = %s",
        (uid,),
    )
    summary = {
        "total": to_int(stats["total"]),
        "real": to_int(stats["real_count"]),
        "fake": to_int(stats["fake_count"]),
        "verify": to_int(stats["verify_count"]),
        "avg_confidence": float(stats["avg_confidence"]) if stats["avg_confidence"] is not None else None,
    }

    today = query_one("SELECT CURDATE() AS today")["today"]
    days = [today - timedelta(days=n) for n in range(13, -1, -1)]
    rows = query_all(
        "SELECT DATE(created_at) AS d, prediction, COUNT(*) AS c FROM analysis_history "
        "WHERE user_id = %s AND created_at >= DATE_SUB(CURDATE(), INTERVAL 13 DAY) "
        "GROUP BY DATE(created_at), prediction",
        (uid,),
    )
    series = {"REAL": [0] * 14, "FAKE": [0] * 14, "NEEDS_VERIFICATION": [0] * 14}
    for r in rows:
        if r["d"] in days:
            series[r["prediction"]][days.index(r["d"])] = int(r["c"])

    recent = query_all(
        "SELECT id, headline, LEFT(article_text, 120) AS excerpt, prediction, confidence, model_used, created_at "
        "FROM analysis_history WHERE user_id = %s ORDER BY created_at DESC, id DESC LIMIT 6",
        (uid,),
    )

    chart_data = {
        "distribution": [summary["real"], summary["fake"], summary["verify"]],
        "labels": [d.strftime("%d %b") for d in days],
        "series": series,
    }
    return render_template("app/dashboard.html", summary=summary, recent=recent, chart_data=chart_data)
