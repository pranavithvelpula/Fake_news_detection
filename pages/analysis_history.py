"""Analysis history: search, filter and delete the signed-in user's own records."""
from __future__ import annotations

from datetime import datetime
from math import ceil

from flask import Blueprint, abort, current_app, flash, g, redirect, render_template, request, url_for

from authentication.utils import login_required, safe_next_url
from database.db_connection import execute, query_all, query_one

from .common import ALLOWED_PREDICTIONS, to_int

bp = Blueprint("analysis_history", __name__)


def _parse_date(value: str):
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def _like_pattern(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


@bp.route("/history")
@login_required
def index():
    uid = g.user["id"]
    q = (request.args.get("q") or "").strip()[:100]
    prediction = request.args.get("prediction", "")
    if prediction not in ALLOWED_PREDICTIONS:
        prediction = ""
    date_from = _parse_date(request.args.get("date_from", ""))
    date_to = _parse_date(request.args.get("date_to", ""))
    page = max(to_int(request.args.get("page"), 1), 1)
    per_page = current_app.config["HISTORY_PAGE_SIZE"]

    # The WHERE text is assembled only from fixed fragments; all values go in `params`.
    where, params = ["user_id = %s"], [uid]
    if q:
        where.append("(headline LIKE %s OR article_text LIKE %s)")
        params += [_like_pattern(q), _like_pattern(q)]
    if prediction:
        where.append("prediction = %s")
        params.append(prediction)
    if date_from:
        where.append("created_at >= %s")
        params.append(date_from.strftime("%Y-%m-%d 00:00:00"))
    if date_to:
        where.append("created_at < DATE_ADD(%s, INTERVAL 1 DAY)")
        params.append(date_to.strftime("%Y-%m-%d"))
    where_sql = " AND ".join(where)

    total = to_int(query_one(f"SELECT COUNT(*) AS n FROM analysis_history WHERE {where_sql}", tuple(params))["n"])
    pages = max(ceil(total / per_page), 1)
    page = min(page, pages)
    rows = query_all(
        "SELECT id, headline, LEFT(article_text, 140) AS excerpt, prediction, confidence, model_used, "
        f"word_count, created_at FROM analysis_history WHERE {where_sql} "
        "ORDER BY created_at DESC, id DESC LIMIT %s OFFSET %s",
        tuple(params + [per_page, (page - 1) * per_page]),
    )
    filters = {
        "q": q,
        "prediction": prediction,
        "date_from": date_from.isoformat() if date_from else "",
        "date_to": date_to.isoformat() if date_to else "",
    }
    has_filters = any(filters.values())
    overall = to_int(query_one("SELECT COUNT(*) AS n FROM analysis_history WHERE user_id = %s", (uid,))["n"])
    return render_template(
        "app/history.html",
        rows=rows,
        filters=filters,
        has_filters=has_filters,
        total=total,
        overall=overall,
        page=page,
        pages=pages,
        return_to=request.full_path.rstrip("?"),
    )


@bp.route("/history/<int:analysis_id>/delete", methods=["POST"])
@login_required
def delete(analysis_id: int):
    # Deleting requires BOTH the record id and the signed-in user's id to match.
    _, affected = execute(
        "DELETE FROM analysis_history WHERE id = %s AND user_id = %s", (analysis_id, g.user["id"])
    )
    if affected == 0:
        abort(404)
    flash("Analysis deleted.", "success")
    return redirect(safe_next_url(request.form.get("return_to")) or url_for("analysis_history.index"))
